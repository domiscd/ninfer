#pragma once

#include "ops/common/cuda/memory.cuh"
#include "ops/common/quant/nvfp4.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_a4_plan.h"
#include "ops/linear/kernels/nvfp4/nvfp4_a4_tma.cuh"
#include "ops/linear/swiglu/token_major_mma_epilogue.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {

// Configurable TMA schedule for Muse Glimmer NVFP4 A4 projections.
// Leaves shared Nvfp4A4TmaMmaSchedule (used by Qwen3.8-27B) completely unchanged.
//
// IMPORTANT (Windows / CUDA 13.3 sm_120a toolchain invariant):
// Any schedule with ProducerThreads == 128 relies on setmaxnreg.dec 40 / setmaxnreg.inc 232.
// Under -rdc=true (ninfer_ops), ptxas silently drops USETMAXREG, caps registers at 168, and
// spills 144 B stack / 156 B stores+loads inside the hot K-loop while cuobjdump still prints
// STACK:0 LOCAL:0. Compile TMA translation units with -rdc=false (ninfer_ops_non_rdc)!
template <int BlockTokens, int Stages, int ProducerThreads, int MinBlocksPerSm = 1,
          CUtensorMapL2promotion WeightCodePromotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
          Nvfp4ScaleLayout ScaleLayout =
              (BlockTokens == 128 ? Nvfp4ScaleLayout::Tiled128 : Nvfp4ScaleLayout::Tiled256)>
struct MuseNvfp4A4TmaSchedule {
    static constexpr int kStaticK     = 0;
    static constexpr int kScaleSlots  = (Stages + 2) / 2;
    static constexpr auto kScaleLayout = ScaleLayout;
    static_assert(BlockTokens == 128 || BlockTokens == 256);
    static_assert(Stages >= 2 && (BlockTokens == 128 ? Stages <= 5 : Stages <= 3),
                  "sm_120a dynamic shared memory limit is 99 KiB");
    static_assert(ProducerThreads == 32 || ProducerThreads == 128);
    static_assert(MinBlocksPerSm > 0);
    static_assert(ScaleLayout ==
                  (BlockTokens == 128 ? Nvfp4ScaleLayout::Tiled128 : Nvfp4ScaleLayout::Tiled256));

    static constexpr auto kWeightCodePromotion = WeightCodePromotion;

    static constexpr int kBlockTokens      = BlockTokens;
    static constexpr int kBlockRows        = 128;
    static constexpr int kBlockK           = 128;
    static constexpr int kStages           = Stages;
    static constexpr int kWarpsTokens      = 4;
    static constexpr int kWarpsRows        = 2;
    static constexpr int kConsumerWarps    = kWarpsTokens * kWarpsRows;
    static constexpr int kConsumerThreads  = kConsumerWarps * 32;
    static constexpr int kProducerThreads  = ProducerThreads;
    static constexpr int kThreads          = kConsumerThreads + kProducerThreads;
    static constexpr int kWarpTokens       = kBlockTokens / kWarpsTokens;
    static constexpr int kWarpRows         = kBlockRows / kWarpsRows;
    static constexpr int kMmaTokens        = kWarpTokens / 16;
    static constexpr int kMmaRows          = kWarpRows / 8;
    static constexpr int kK64PerStage      = 2;
    static constexpr int kScaleWordsPerRow = 4;
    static constexpr int kCodeRowBytes     = 64;
    static constexpr int kMinBlocksPerSm   = MinBlocksPerSm;

    static_assert(kScaleWordsPerRow * 4 == kNvfp4ScaleTileGroups);
    static_assert((kBlockK / 16) * 2 == kNvfp4ScaleTileGroups);
};

// Direct NVFP4 A4 quantized output target for down projection's activation workspace.
// Zero BF16 intermediate buffer is written or read.
struct Nvfp4A4QuantizedOutput {
    std::uint8_t* codes         = nullptr;
    std::uint8_t* scales        = nullptr;
    std::int32_t written_tokens = 0;
};

// Fused SwiGLU + BF16 semantic rounding + NVFP4 A4 multiplier quantization epilogue.
//
// Operates 100% in registers using 4-lane butterfly warp shuffles (zero SMEM staging,
// zero extra bar.sync inside finish_tile).
//
// Matches the exact rounding boundaries of:
//   gate_up (BF16 output) -> packed_swiglu() -> nvfp4_a4_quantize_kernel(Multiplier=true)
// giving 0-bit exact parity with the unfused path:
//   g_bf = RN_BF16(gate_fp32)
//   u_bf = RN_BF16(up_fp32)
//   gb   = RN_BF16(float(g_bf) / (1.0f + __expf(-float(g_bf))))
//   act  = RN_BF16(float(gb) * float(u_bf))
//   quantize_nvfp4_mul_k16(act[0..15], down_input_scale)
//
// Geometry requirements (checked by static_assert / host validation):
//   - Paired rows (SwiGluTokenMajorMmaRows): kBlockRows = 128 -> 64 gate + 64 up rows/CTA.
//   - DownK = output_rows / 2, divisible by 256 (16 * kNvfp4ScaleTileGroups).
//   - Each CTA owns 4 consecutive NVFP4 groups of 16 per token: block_x * 4 + {0, 1, 2, 3}.
//     All 4 scale bytes fall inside the same 16-group Tiled128/Tiled256 tile, aligned to 4 B.
//   - Each consumer warp owns 2 consecutive groups of 16 (16 B = 1 uint4 codes + 2 B = uint16_t scales).
//   - Schedule::kBlockTokens >= kNvfp4ScaleTileTokens<OutScaleLayout> so tail padding scales
//     are completely covered within gridDim.y.
template <int DownK, Nvfp4ScaleLayout OutScaleLayout>
struct SwiGluQuantizeA4Epilogue {
    static_assert(DownK > 0 && (DownK % 256) == 0);
    static_assert(OutScaleLayout == Nvfp4ScaleLayout::Tiled128 ||
                  OutScaleLayout == Nvfp4ScaleLayout::Tiled256);

    float down_input_scale = 0.0f;

    // No epilogue SMEM scratch needed; union stays bounded by tensor staging storage.
    template <class Schedule>
    static constexpr int kSharedBytes = 1;

    __device__ __forceinline__ static float swiglu_bf16(float gate, float up) {
        const __nv_bfloat16 g_bf = __float2bfloat16_rn(gate);
        const __nv_bfloat16 u_bf = __float2bfloat16_rn(up);
        const float x            = __bfloat162float(g_bf);
        const __nv_bfloat16 gb   = __float2bfloat16_rn(x / (1.0f + __expf(-x)));
        const __nv_bfloat16 act =
            __float2bfloat16_rn(__bfloat162float(gb) * __bfloat162float(u_bf));
        return __bfloat162float(act);
    }

    __device__ __forceinline__ static std::int64_t
    tiled_scale_offset(int token, int group_base) {
        constexpr int kGroupsPerRow  = DownK / 16;
        constexpr int kGroupsPerTile = kNvfp4ScaleTileGroups;
        constexpr int kTilesPerPlane = kGroupsPerRow / kGroupsPerTile;
        constexpr int kTileTokens    = kNvfp4ScaleTileTokens<OutScaleLayout>;
        const int token_tile         = token / kTileTokens;
        const int group_tile         = group_base / kGroupsPerTile;
        const int tile               = token_tile * kTilesPerPlane + group_tile;
        return static_cast<std::int64_t>(tile) * (kTileTokens * kGroupsPerTile) +
               static_cast<std::int64_t>(token - token_tile * kTileTokens) * kGroupsPerTile +
               (group_base & (kGroupsPerTile - 1));
    }

    __device__ __forceinline__ static void quantize_group16(float2 v_even, float2 v_odd,
                                                            float multiplier, unsigned group_mask,
                                                            int lg, std::uint32_t& codes_lo,
                                                            std::uint32_t& codes_hi,
                                                            std::uint8_t& scale_byte) {
        float max_abs = fmaxf(fmaxf(fabsf(v_even.x), fabsf(v_even.y)),
                              fmaxf(fabsf(v_odd.x), fabsf(v_odd.y)));
        max_abs       = fmaxf(max_abs, __shfl_xor_sync(group_mask, max_abs, 1));
        max_abs       = fmaxf(max_abs, __shfl_xor_sync(group_mask, max_abs, 2));
        scale_byte    = common::nvfp4_mul_activation_scale(max_abs, multiplier);
        const std::uint8_t b_even =
            common::quantize_nvfp4_mul_activation_pair(v_even, multiplier, scale_byte);
        const std::uint8_t b_odd =
            common::quantize_nvfp4_mul_activation_pair(v_odd, multiplier, scale_byte);
        const unsigned s_lo = static_cast<unsigned>(b_even) << (lg * 8);
        const unsigned s_hi = static_cast<unsigned>(b_odd) << (lg * 8);
        codes_lo            = s_lo | __shfl_xor_sync(group_mask, s_lo, 1);
        codes_lo           |= __shfl_xor_sync(group_mask, codes_lo, 2);
        codes_hi            = s_hi | __shfl_xor_sync(group_mask, s_hi, 1);
        codes_hi           |= __shfl_xor_sync(group_mask, codes_hi, 2);
    }

    template <class S, bool Full>
    __device__ __forceinline__ void
    finish_tile(Nvfp4A4QuantizedOutput output, unsigned char*,
                float (&acc)[S::kMmaTokens][S::kMmaRows][4], int row_begin, int token_begin, int,
                int token_end) const {
        static_assert(S::kMmaRows == 8, "expects 4 gate + 4 up MMA fragments per warp");
        static_assert(S::kBlockRows == 128);
        static_assert(S::kWarpsRows == 2);
        static_assert(S::kBlockTokens >= kNvfp4ScaleTileTokens<OutScaleLayout>,
                      "CTA token tile must cover output scale tile tail padding");

        constexpr int kCodeBytesPerToken = DownK / 2;
        const int consumer_thread        = static_cast<int>(threadIdx.x) - S::kProducerThreads;
        const int lane                   = consumer_thread & 31;
        const int warp                   = consumer_thread >> 5;
        const int wt                     = warp / S::kWarpsRows;
        const int wr                     = warp - wt * S::kWarpsRows;
        const int lg                     = lane & 3;
        const unsigned group_mask        = 0xfu << (lane & ~3);
        const int group_base             = (row_begin / 16) + wr * 2;
        const int code_col_byte          = group_base * 8;

#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int t_base = token_begin + wt * S::kWarpTokens + mt * 16 + (lane >> 2);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int tok = t_base + half * 8;
                const int v0  = half * 2;
                const int v1  = v0 + 1;
                if (Full || tok < token_end) {
                    const float2 g0_even = make_float2(swiglu_bf16(acc[mt][0][v0], acc[mt][4][v0]),
                                                       swiglu_bf16(acc[mt][0][v1], acc[mt][4][v1]));
                    const float2 g0_odd  = make_float2(swiglu_bf16(acc[mt][1][v0], acc[mt][5][v0]),
                                                       swiglu_bf16(acc[mt][1][v1], acc[mt][5][v1]));
                    const float2 g1_even = make_float2(swiglu_bf16(acc[mt][2][v0], acc[mt][6][v0]),
                                                       swiglu_bf16(acc[mt][2][v1], acc[mt][6][v1]));
                    const float2 g1_odd  = make_float2(swiglu_bf16(acc[mt][3][v0], acc[mt][7][v0]),
                                                       swiglu_bf16(acc[mt][3][v1], acc[mt][7][v1]));
                    std::uint32_t c0_lo, c0_hi, c1_lo, c1_hi;
                    std::uint8_t s0, s1;
                    quantize_group16(g0_even, g0_odd, down_input_scale, group_mask, lg, c0_lo,
                                     c0_hi, s0);
                    quantize_group16(g1_even, g1_odd, down_input_scale, group_mask, lg, c1_lo,
                                     c1_hi, s1);
                    if (lg == 0) {
                        common::store_vec(
                            output.codes + static_cast<std::int64_t>(tok) * kCodeBytesPerToken +
                                code_col_byte,
                            make_uint4(c0_lo, c0_hi, c1_lo, c1_hi));
                        const auto packed_scales =
                            static_cast<std::uint16_t>(s0 | (static_cast<unsigned>(s1) << 8));
                        *reinterpret_cast<std::uint16_t*>(
                            output.scales + tiled_scale_offset(tok, group_base)) = packed_scales;
                    }
                } else if (tok < output.written_tokens && lg == 0) {
                    *reinterpret_cast<std::uint16_t*>(
                        output.scales + tiled_scale_offset(tok, group_base)) = 0;
                }
            }
        }
    }
};

// Launches fused gate_up + SwiGLU + NVFP4 A4 quantize -> down_scratch.
// Zero BF16 intermediate is materialized.
template <class Schedule, int GateUpK, int DownK, Nvfp4ScaleLayout OutScaleLayout>
void launch_nvfp4_mul_gate_up_swiglu_quantize_tma(const Nvfp4A4Operands& gate_up_operands,
                                                  Nvfp4A4Workspace down_scratch,
                                                  float down_input_scale, cudaStream_t stream) {
    static_assert(GateUpK > 0 && (GateUpK % 256) == 0);
    static_assert(DownK > 0 && (DownK % 256) == 0);
    if (gate_up_operands.rows != 2 * DownK || gate_up_operands.k != GateUpK)
        throw std::invalid_argument("fused gate_up+SwiGLU TMA: unexpected geometry");
    const int written_tokens = nvfp4_a4_padded_tokens(gate_up_operands.tokens, OutScaleLayout);
    const auto needed_scales = static_cast<std::size_t>(written_tokens) * (DownK / 16);
    const auto aligned = [](const void* v) {
        return (reinterpret_cast<std::uintptr_t>(v) & 15U) == 0;
    };
    if (!down_scratch.codes || !down_scratch.scales || down_scratch.scale_bytes < needed_scales ||
        !aligned(down_scratch.codes) || !aligned(down_scratch.scales))
        throw std::invalid_argument("fused gate_up+SwiGLU TMA: invalid down A4 workspace");

    using S        = Nvfp4ScheduleInstance<Schedule, GateUpK>;
    using Epilogue = SwiGluQuantizeA4Epilogue<DownK, OutScaleLayout>;
    using Output   = Nvfp4A4QuantizedOutput;
    using Rows     = SwiGluTokenMajorMmaRows<S>;
    launch_nvfp4_a4_tma_mma<S>(gate_up_operands,
                               Output{down_scratch.codes, down_scratch.scales, written_tokens},
                               Epilogue{down_input_scale}, stream, Rows{});
}

// Named schedule candidates for Muse Glimmer sweep on RTX PRO 6000 Blackwell (sm_120a).
using MuseTma128_S4_P32_L128 =
    MuseNvfp4A4TmaSchedule<128, 4, 32, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;
using MuseTma128_S5_P32_L128 =
    MuseNvfp4A4TmaSchedule<128, 5, 32, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;
using MuseTma128_S4_P32_None =
    MuseNvfp4A4TmaSchedule<128, 4, 32, 1, CU_TENSOR_MAP_L2_PROMOTION_NONE>;
using MuseTma128_S4_P32_L256 =
    MuseNvfp4A4TmaSchedule<128, 4, 32, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_256B>;
using MuseTma256_S3_P128_L128 =
    MuseNvfp4A4TmaSchedule<256, 3, 128, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;
using MuseTma256_S2_P128_L128 =
    MuseNvfp4A4TmaSchedule<256, 2, 128, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;
using MuseTma256_S3_P128_None =
    MuseNvfp4A4TmaSchedule<256, 3, 128, 1, CU_TENSOR_MAP_L2_PROMOTION_NONE>;
using MuseTma256_S3_P128_L256 =
    MuseNvfp4A4TmaSchedule<256, 3, 128, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_256B>;

} // namespace ninfer::ops::detail
