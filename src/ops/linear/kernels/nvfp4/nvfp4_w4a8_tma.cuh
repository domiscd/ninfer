#pragma once

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.h"
#include "ops/common/quant/fp8.cuh"
#include "ops/common/quant/nvfp4.cuh"

#include "core/arena.h"
#include "core/layout.h"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_operands.h"
#include "ops/linear/kernels/nvfp4/nvfp4_schedule.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

// Dynamic W4A8 TMA kernel for Blackwell sm_120a (RTX PRO 6000 / RTX 5090):
//   - Activations: dynamically quantized BF16 -> MXFP8 (E4M3 codes + UE8M0 block-32 scales).
//   - Weights: NVFP4 (E2M1 codes + E4M3 block-16 scales in BlockScaleK16M128x4 layout) converted
//     on the fly inside consumer warps to E4M3 + UE8M0 block-32:
//       For each K32 block with nonnegative E4M3 scales (s0, s1):
//         e_eff  = max(max(s0 >> 3, s1 >> 3), 1)   in [1..15]
//         ue8m0  = e_eff + 115                      in [116..130], representing 2^(e_eff - 12)
//         s_i'   = s_i * 2^(12 - e_eff)             in [0, 60.0] (exact power-of-2 shift)
//         w_e4m3 = cvt.rn.satfinite.e4m3(e2m1 * s_i')
//       Max |e2m1 * s_i'| = 6.0 * 60.0 = 360.0 <= 448.0 (zero overflow / saturation, plus 5
//       extra octaves of subnormal-free E4M3 range when |e0 - e1| is large).
//   - MMA: mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col
//          .f32.e4m3.e4m3.f32.ue8m0 (~1,000 TFLOP/s peak on sm_120a).
//   - Accumulation runs in exact ascending K order; alpha (w.weight_scale) is applied once
//     after the full K reduction before the epilogue and BF16 store.
//   - Both activation quantization (per token, per K32) and weight conversion (per row, per K32)
//     are strictly independent of batch size T, preserving chunk invariance across T.

namespace ninfer::ops::detail {

struct Nvfp4W4A8Workspace {
    std::uint8_t* codes  = nullptr;
    std::uint8_t* scales = nullptr;
};

template <class Arena>
Nvfp4W4A8Workspace allocate_nvfp4_w4a8_workspace(Arena& arena, int tokens, int k) {
    if (tokens <= 0 || k <= 0 || k % 512 != 0)
        throw std::invalid_argument("NVFP4 W4A8 workspace requires positive T and K multiple of 512");
    const auto code_bytes  = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(k);
    const auto scale_bytes = code_bytes / 32;
    return {static_cast<std::uint8_t*>(arena.alloc_bytes(code_bytes, 256).data),
            static_cast<std::uint8_t*>(arena.alloc_bytes(scale_bytes, 256).data)};
}

inline std::size_t nvfp4_w4a8_workspace_capacity_bytes(int tokens, int k) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_nvfp4_w4a8_workspace(layout, tokens, k);
    return layout.peak_bytes(1);
}

struct Nvfp4W4A8Operands {
    const std::uint8_t* x_codes  = nullptr;
    const std::uint8_t* x_scales = nullptr;
    const std::uint8_t* codes    = nullptr;
    const std::uint8_t* scales   = nullptr;
    int rows                     = 0;
    int k                        = 0;
    int tokens                   = 0;
    float alpha                  = 1.0f;
};

inline Nvfp4W4A8Operands nvfp4_mul_w4a8_operands(const Weight& w, Nvfp4W4A8Workspace x, int tokens) {
    return {x.codes,
            x.scales,
            static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales),
            w.n,
            w.k,
            tokens,
            w.weight_scale};
}

// ---------------------------------------------------------------------------
// Dynamic BF16 -> MXFP8 (E4M3 + UE8M0, block 32) activation quantizer.
// Matches ninfer's existing mxfp8_a8_quantize_kernel math bit-for-bit, with
// zero external .cu link dependency.
// ---------------------------------------------------------------------------

__global__ void nvfp4_w4a8_quantize_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                                  std::uint8_t* __restrict__ codes,
                                                  std::uint8_t* __restrict__ scales, int groups) {
    const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 2;
    const int part  = threadIdx.x & 3;
    if (group >= groups) return;

    const auto* src    = x + static_cast<std::int64_t>(group) * 32 + part * 8;
    const uint4 packed = common::load_vec<uint4>(src);
    const unsigned w[4]{packed.x, packed.y, packed.z, packed.w};
    float values[8];
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const float2 v       = common::bf16x2_bits_to_float2(w[pair]);
        values[2 * pair]     = v.x;
        values[2 * pair + 1] = v.y;
    }
    float maximum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) maximum = fmaxf(maximum, fabsf(values[i]));
    const unsigned mask = __activemask();
    maximum             = fmaxf(maximum, __shfl_xor_sync(mask, maximum, 1, 4));
    maximum             = fmaxf(maximum, __shfl_xor_sync(mask, maximum, 2, 4));
    const auto scale    = common::fp8_ue8m0_scale(maximum);

    unsigned q[4];
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        q[pair] =
            common::fp8_quant_code2(values[2 * pair], values[2 * pair + 1], scale.inverse_scale);
    }
    common::store_vec(codes + static_cast<std::int64_t>(group) * 32 + part * 8,
                      make_uint2(q[0] | (q[1] << 16), q[2] | (q[3] << 16)));
    if (part == 0) scales[group] = scale.scale;
}

inline void launch_nvfp4_w4a8_quantize(const __nv_bfloat16* x, int k, int tokens,
                                       Nvfp4W4A8Workspace out, cudaStream_t stream) {
    if (!x || !out.codes || !out.scales || k <= 0 || k % 32 != 0 || tokens <= 0)
        throw std::invalid_argument("NVFP4 W4A8 quantize requires valid aligned buffers and K32");
    const int groups = (k / 32) * tokens;
    nvfp4_w4a8_quantize_bf16_kernel<<<common::div_up(groups, 64), 256, 0, stream>>>(
        x, out.codes, out.scales, groups);
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Schedule & descriptor types.
// ---------------------------------------------------------------------------

enum class Nvfp4W4A8TmaRaster : std::uint8_t {
    RowFast,     // blockIdx.x (row tile) fastest
    TokenFast,   // blockIdx.y (token tile) fastest — max L2 weight reuse
    GroupedRows, // RasterGroupRows row tiles sweep all token tiles together
};

enum class Nvfp4W4A8TmaFragmentPipeline : std::uint8_t {
    PingPong,  // Double-buffer A[2][MT][4] and B[2][NT][2] (best when MT*NT <= 16)
    PingPongA, // Double-buffer A[2][MT][4], single-buffer B[NT][2]
    StreamB,   // Double-buffer A[2][MT][4], stream B[2][kBChunk][2] (best when NT >= 16)
};

enum class Nvfp4W4A8Decode : std::uint8_t {
    NativeF16, // PTX 9.2 F2FP.F16.E2M1 -> HMUL2 -> F2FP.SATFINITE.E4M3.F16.MERGE_C (6 SASS ops)
    LutPrmt,   // 1 KiB SMEM LUT + SHF/LOP3/PRMT/PRMT/LOP3 (5 integer SASS ops, zero F2FP pipe)
};

template <int BlockRows, int BlockTokens, int BlockK, int WarpRows, int WarpTokens, int Stages,
          int MinBlocksPerSm,
          Nvfp4W4A8TmaRaster Raster                  = Nvfp4W4A8TmaRaster::GroupedRows,
          int RasterGroupRows                        = 8,
          int ProducerThreads                        = 32,
          Nvfp4W4A8TmaFragmentPipeline FragPipeline  = Nvfp4W4A8TmaFragmentPipeline::PingPong,
          Nvfp4W4A8Decode Decode                     = Nvfp4W4A8Decode::NativeF16,
          CUtensorMapL2promotion WeightCodePromotion = CU_TENSOR_MAP_L2_PROMOTION_NONE,
          int BChunkTokens                           = 4>
struct Nvfp4W4A8TmaSchedule {
    static constexpr int kStaticK                           = 0;
    static constexpr int kBlockRows                         = BlockRows;
    static constexpr int kBlockTokens                       = BlockTokens;
    static constexpr int kBlockK                            = BlockK;
    static constexpr int kWarpRows                          = WarpRows;
    static constexpr int kWarpTokens                        = WarpTokens;
    static constexpr int kStages                            = Stages;
    static constexpr int kMinBlocksPerSm                    = MinBlocksPerSm;
    static constexpr Nvfp4W4A8TmaRaster kRaster             = Raster;
    static constexpr int kRasterGroupRows                   = RasterGroupRows;
    static constexpr int kProducerThreads                   = ProducerThreads;
    static constexpr Nvfp4W4A8TmaFragmentPipeline kPipeline = FragPipeline;
    static constexpr Nvfp4W4A8Decode kDecode                = Decode;
    static constexpr auto kWeightCodePromotion              = WeightCodePromotion;

    static constexpr int kWarpsRows              = BlockRows / WarpRows;
    static constexpr int kWarpsTokens            = BlockTokens / WarpTokens;
    static constexpr int kConsumerWarps          = kWarpsRows * kWarpsTokens;
    static constexpr int kConsumerThreads        = kConsumerWarps * 32;
    static constexpr int kThreads                = kConsumerThreads + ProducerThreads;
    static constexpr int kMmaRows                = WarpRows / 16;
    static constexpr int kMmaTokens              = WarpTokens / 8;
    static constexpr int kMmaK                   = BlockK / 32; // m16n8k32 steps per stage
    static constexpr int kK64PerStage            = BlockK / 64;
    static constexpr int kSfSteps                = 512 / BlockK; // code tiles per K512 scale tile
    static constexpr int kCodeRowBytes           = BlockK / 2;
    static constexpr int kScaleSlabRows          = (BlockRows + 127) / 128;
    static constexpr int kActCodeStageBytes      = BlockTokens * BlockK;
    static constexpr int kWeightCodeStageBytes   = BlockRows * kCodeRowBytes;
    static constexpr int kWeightScaleStageBytes  = kScaleSlabRows * kK64PerStage * 512;
    static constexpr int kActScaleGroupBytes     = BlockTokens * 16; // K512 => 16 UE8M0 bytes/token
    static constexpr int kScaleStages            = 2;
    static constexpr int kBChunk = (kMmaTokens >= BChunkTokens && (kMmaTokens % BChunkTokens) == 0)
                                       ? BChunkTokens
                                       : ((kMmaTokens >= 2 && (kMmaTokens % 2) == 0) ? 2 : 1);
    static constexpr bool kSwizzleAct128    = (BlockK == 128);
    static constexpr bool kSwizzleCodes64   = (BlockK == 128);

    // Output staging stride padded by 8 BF16 (16B) eliminates sts.32 bank conflicts.
    static constexpr int kOutputStride = BlockRows + 8;
    static constexpr int kOutputBytes =
        BlockTokens * kOutputStride * static_cast<int>(sizeof(__nv_bfloat16));

    static_assert(BlockRows == 64 || BlockRows == 128 || BlockRows == 256);
    static_assert(BlockTokens > 0 && (BlockTokens % 16) == 0 && BlockTokens <= 256);
    static_assert(BlockK == 64 || BlockK == 128);
    static_assert(BlockRows % WarpRows == 0 && BlockTokens % WarpTokens == 0);
    static_assert(WarpRows % 16 == 0 && WarpTokens % 8 == 0);
    static_assert(Stages >= 2 && Stages <= 6);
    static_assert(ProducerThreads == 32 || ProducerThreads == 128);
    static_assert(kThreads <= 1024);
    static_assert(MinBlocksPerSm >= 1);
    static_assert(ProducerThreads != 128 || (kConsumerThreads * 232 + 128 * 40) <= 65536);
    static_assert(Raster != Nvfp4W4A8TmaRaster::GroupedRows || RasterGroupRows > 0);
    static_assert(BChunkTokens == 1 || BChunkTokens == 2 || BChunkTokens == 4 || BChunkTokens == 8);
};

// Passed by value as a __grid_constant__ kernel parameter. TMA requires 64-byte descriptor
// alignment; MSVC reports __cplusplus == 199711L and cannot pass a parameter aligned beyond
// 64 bytes by value (matches nvfp4_a16_tma.cuh / nvfp4_a4_tma.cuh).
struct alignas(64) Nvfp4W4A8TmaDescriptors {
    CUtensorMap x_codes;
    CUtensorMap x_scales;
    CUtensorMap b_codes;
    CUtensorMap b_scales;
};
static_assert(alignof(Nvfp4W4A8TmaDescriptors) % 64 == 0);

template <class Schedule>
struct Nvfp4W4A8TmaConsumerSchedule : Schedule {
    static constexpr int kThreads         = Schedule::kConsumerThreads;
    static constexpr int kProducerThreads = 0;
};

template <class Schedule>
struct Nvfp4W4A8TmaTensorStorage {
    alignas(1024) std::uint8_t x_codes[Schedule::kStages][Schedule::kActCodeStageBytes];
    alignas(1024) std::uint8_t b_codes[Schedule::kStages][Schedule::kWeightCodeStageBytes];
    alignas(128) std::uint8_t b_scales[Schedule::kStages][Schedule::kWeightScaleStageBytes];
    alignas(128) std::uint8_t x_scales[Schedule::kScaleStages][Schedule::kActScaleGroupBytes];
};

template <class Schedule, class Epilogue>
union alignas(1024) Nvfp4W4A8TmaScratch {
    Nvfp4W4A8TmaTensorStorage<Schedule> tensors;
    static constexpr int kEpilogueBytes = [] {
        if constexpr (requires {
                          Epilogue::template kSharedBytes<Nvfp4W4A8TmaConsumerSchedule<Schedule>>;
                      })
            return Epilogue::template kSharedBytes<Nvfp4W4A8TmaConsumerSchedule<Schedule>>;
        else
            return 1;
    }();
    unsigned char epilogue_scratch[kEpilogueBytes];
    __nv_bfloat16 output[Schedule::kBlockTokens * Schedule::kOutputStride];
};

template <class Schedule, class Epilogue, Nvfp4W4A8Decode Decode = Schedule::kDecode>
struct Nvfp4W4A8TmaSharedStorage {
    Nvfp4W4A8TmaScratch<Schedule, Epilogue> scratch;
    alignas(8) std::uint64_t full[Schedule::kStages];
    alignas(8) std::uint64_t empty[Schedule::kStages];
    alignas(8) std::uint64_t sf_full[Schedule::kScaleStages];
    alignas(8) std::uint64_t sf_empty[Schedule::kScaleStages];
};

template <class Schedule, class Epilogue>
struct Nvfp4W4A8TmaSharedStorage<Schedule, Epilogue, Nvfp4W4A8Decode::LutPrmt> {
    Nvfp4W4A8TmaScratch<Schedule, Epilogue> scratch;
    alignas(8) std::uint64_t full[Schedule::kStages];
    alignas(8) std::uint64_t empty[Schedule::kStages];
    alignas(8) std::uint64_t sf_full[Schedule::kScaleStages];
    alignas(8) std::uint64_t sf_empty[Schedule::kScaleStages];
    alignas(16) uint2 lut[128]; // 1 KiB persistent E2M1*|s_norm| -> E4M3 lookup table
};

inline void nvfp4_w4a8_tma_check_driver(CUresult status, const char* operation) {
    if (status == CUDA_SUCCESS) return;
    const char* name = nullptr;
    (void)cuGetErrorName(status, &name);
    throw std::runtime_error(std::string(operation) + ": " +
                             (name != nullptr ? name : "CUDA driver error"));
}

template <class Schedule>
inline Nvfp4W4A8TmaDescriptors make_nvfp4_w4a8_tma_descriptors(const Nvfp4W4A8Operands& p) {
    Nvfp4W4A8TmaDescriptors d{};

    // Activation codes: [tokens, K] uint8 (E4M3).
    {
        const std::uint64_t dims[]    = {static_cast<std::uint64_t>(p.k),
                                         static_cast<std::uint64_t>(p.tokens)};
        const std::uint64_t strides[] = {static_cast<std::uint64_t>(p.k)};
        const std::uint32_t box[]     = {static_cast<std::uint32_t>(Schedule::kBlockK),
                                         static_cast<std::uint32_t>(Schedule::kBlockTokens)};
        const std::uint32_t step[]    = {1, 1};
        const auto swizzle = Schedule::kSwizzleAct128 ? CU_TENSOR_MAP_SWIZZLE_128B
                                                      : CU_TENSOR_MAP_SWIZZLE_64B;
        nvfp4_w4a8_tma_check_driver(
            cuTensorMapEncodeTiled(&d.x_codes, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2,
                                   const_cast<std::uint8_t*>(p.x_codes), dims, strides, box, step,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                                   CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            "encode NVFP4 W4A8 activation codes TMA");
    }

    // Activation scales: [tokens, K/32] uint8 (UE8M0). Box covers K512 (16 bytes/token).
    {
        const std::uint64_t dims[]    = {static_cast<std::uint64_t>(p.k / 32),
                                         static_cast<std::uint64_t>(p.tokens)};
        const std::uint64_t strides[] = {static_cast<std::uint64_t>(p.k / 32)};
        const std::uint32_t box[]     = {16, static_cast<std::uint32_t>(Schedule::kBlockTokens)};
        const std::uint32_t step[]    = {1, 1};
        nvfp4_w4a8_tma_check_driver(
            cuTensorMapEncodeTiled(&d.x_scales, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2,
                                   const_cast<std::uint8_t*>(p.x_scales), dims, strides, box, step,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                   CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            "encode NVFP4 W4A8 activation scales TMA");
    }

    // Weight codes: [rows, K/2] uint8 (packed E2M1).
    {
        const std::uint64_t dims[]    = {static_cast<std::uint64_t>(p.k / 2),
                                         static_cast<std::uint64_t>(p.rows)};
        const std::uint64_t strides[] = {static_cast<std::uint64_t>(p.k / 2)};
        const std::uint32_t box[]     = {static_cast<std::uint32_t>(Schedule::kCodeRowBytes),
                                         static_cast<std::uint32_t>(Schedule::kBlockRows)};
        const std::uint32_t step[]    = {1, 1};
        const auto swizzle = Schedule::kSwizzleCodes64 ? CU_TENSOR_MAP_SWIZZLE_64B
                                                       : CU_TENSOR_MAP_SWIZZLE_NONE;
        nvfp4_w4a8_tma_check_driver(
            cuTensorMapEncodeTiled(&d.b_codes, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2,
                                   const_cast<std::uint8_t*>(p.codes), dims, strides, box, step,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                                   Schedule::kWeightCodePromotion,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            "encode NVFP4 W4A8 weight codes TMA");
    }

    // Weight scales: BlockScaleK16M128x4 layout (32 rows x 16 bytes per (128-row, 64-K) tile).
    {
        const std::uint64_t slab_rows =
            static_cast<std::uint64_t>(p.rows / 128) * static_cast<std::uint64_t>(p.k / 64) * 32;
        const std::uint64_t dims[]    = {16, slab_rows};
        const std::uint64_t strides[] = {16};
        const std::uint32_t box[]     = {16, static_cast<std::uint32_t>(Schedule::kK64PerStage * 32)};
        const std::uint32_t step[]    = {1, 1};
        nvfp4_w4a8_tma_check_driver(
            cuTensorMapEncodeTiled(&d.b_scales, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2,
                                   const_cast<std::uint8_t*>(p.scales), dims, strides, box, step,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                   Schedule::kWeightCodePromotion,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            "encode NVFP4 W4A8 weight scales TMA");
    }

    return d;
}

// ---------------------------------------------------------------------------
// SMEM swizzle helpers.
// ---------------------------------------------------------------------------

template <class Schedule>
__device__ __forceinline__ int nvfp4_w4a8_tma_act_offset(int row, int col) {
    if constexpr (Schedule::kSwizzleAct128) {
        // Matches CU_TENSOR_MAP_SWIZZLE_128B on 128B-wide rows (see mxfp8/a8_tma.cuh).
        return row * 128 + (col ^ ((row & 7) * 16));
    } else {
        // Matches CU_TENSOR_MAP_SWIZZLE_64B on 64B-wide rows.
        const int physical = ((col >> 4) ^ ((row >> 1) & 3)) * 16 + (col & 15);
        return row * 64 + physical;
    }
}

template <class Schedule>
__device__ __forceinline__ int nvfp4_w4a8_tma_code_offset(int row, int logical_byte) {
    if constexpr (Schedule::kSwizzleCodes64) {
        // Matches CU_TENSOR_MAP_SWIZZLE_64B on 64B-wide rows.
        const int physical_byte =
            ((logical_byte >> 4) ^ ((row >> 1) & 3)) * 16 + (logical_byte & 15);
        return row * Schedule::kCodeRowBytes + physical_byte;
    } else {
        return row * Schedule::kCodeRowBytes + logical_byte;
    }
}

// ---------------------------------------------------------------------------
// On-the-fly NVFP4 (E2M1 + E4M3 G16) -> MXFP8 (E4M3 + UE8M0 G32) helpers.
// ---------------------------------------------------------------------------

__device__ __forceinline__ unsigned nvfp4_w4a8_ue8m0_from_pair(unsigned pair16) {
    const unsigned e0    = (pair16 >> 3) & 0xFu;
    const unsigned e1    = (pair16 >> 11) & 0xFu;
    const unsigned e_eff = max(max(e0, e1), 1u);
    return e_eff + 115u; // in [116..130] => 2^(e_eff - 12)
}

// Convert two raw nonnegative E4M3 G16 scales (packed in low 16 bits of pair16)
// into their normalized FP16x2 pair {s1', s0'} = {s1, s0} * 2^(12 - e_eff), in [0, 60.0].
__device__ __forceinline__ unsigned nvfp4_w4a8_norm_scale_f16x2(unsigned pair16) {
    const unsigned e0    = (pair16 >> 3) & 0xFu;
    const unsigned e1    = (pair16 >> 11) & 0xFu;
    const unsigned e_eff = max(max(e0, e1), 1u); // [1..15]
    const unsigned mul_h = (27u - e_eff) << 10;  // fp16(2^(12 - e_eff)), biased exp [12..26]
    const unsigned mul2  = mul_h | (mul_h << 16);
    unsigned s01_f16x2, s01_norm;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;"
        : "=r"(s01_f16x2)
        : "h"(static_cast<unsigned short>(pair16)));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(s01_norm) : "r"(s01_f16x2), "r"(mul2));
    return s01_norm;
}

__device__ __forceinline__ unsigned nvfp4_w4a8_bcast_lo16(unsigned pair) {
    unsigned out;
    asm("prmt.b32 %0, %1, 0, 0x1010;" : "=r"(out) : "r"(pair));
    return out;
}

__device__ __forceinline__ unsigned nvfp4_w4a8_bcast_hi16(unsigned pair) {
    unsigned out;
    asm("prmt.b32 %0, %1, 0, 0x3232;" : "=r"(out) : "r"(pair));
    return out;
}

// 6 SASS instructions on sm_120a (CUDA 13.3 / PTX 9.2):
//   2x F2FP.F16.E2M1.UNPACK_B (uses .B0 and .B1 directly, zero shifts)
//   2x HMUL2 (exact in FP16 for all finite E2M1 x E4M3)
//   2x F2FP.SATFINITE.E4M3.F16.UNPACK_B_MERGE_C (fuses pack right into F2FP!)
__device__ __forceinline__ unsigned nvfp4_w4a8_decode_k16_f16(unsigned packed16,
                                                              unsigned scale_f16x2) {
    unsigned out;
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
    asm("{\n"
        ".reg .b8 p0, p1;\n"
        ".reg .b32 m0, m1;\n"
        ".reg .b16 q0, q1;\n"
        "mov.b32 {p0, p1, _, _}, %1;\n"
        "cvt.rn.f16x2.e2m1x2 m0, p0;\n"
        "cvt.rn.f16x2.e2m1x2 m1, p1;\n"
        "mul.rn.f16x2 m0, m0, %2;\n"
        "mul.rn.f16x2 m1, m1, %2;\n"
        "cvt.rn.satfinite.e4m3x2.f16x2 q0, m0;\n"
        "cvt.rn.satfinite.e4m3x2.f16x2 q1, m1;\n"
        "mov.b32 %0, {q0, q1};\n"
        "}"
        : "=r"(out)
        : "r"(packed16), "r"(scale_f16x2));
#else
    const float2 v0 = common::decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(packed16 & 0xFFu));
    const float2 v1 =
        common::decode_nvfp4_e2m1x2(static_cast<std::uint8_t>((packed16 >> 8) & 0xFFu));
    const __half2 sh = *reinterpret_cast<const __half2*>(&scale_f16x2);
    const float sf   = __half2float(__low2half(sh));
    const unsigned q0 =
        __nv_cvt_float2_to_fp8x2(make_float2(v0.x * sf, v0.y * sf), __NV_SATFINITE, __NV_E4M3);
    const unsigned q1 =
        __nv_cvt_float2_to_fp8x2(make_float2(v1.x * sf, v1.y * sf), __NV_SATFINITE, __NV_E4M3);
    out = (q0 & 0xFFFFu) | ((q1 & 0xFFFFu) << 16);
#endif
    return out;
}

// 5 integer SASS instructions on sm_120a (zero F2FP pipe pressure!):
//   SHF.L.U32, LOP3.LUT (0x7777), PRMT (0x1504), PRMT (lut), LOP3.LUT (sign merge)
__device__ __forceinline__ unsigned nvfp4_w4a8_decode_k16_lut(unsigned packed16, uint2 lut) {
    const unsigned sel   = packed16 & 0x7777u;
    const unsigned mag   = __byte_perm(lut.x, lut.y, sel);
    const unsigned b_shl = packed16 << 4;
    const unsigned sb    = __byte_perm(packed16, b_shl, 0x1504u);
    return mag | (sb & 0x80808080u);
}

__device__ __forceinline__ void nvfp4_w4a8_init_lut(uint2* lut, int tid, int stride) {
    constexpr float kE2M1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (int s_code = tid; s_code < 128; s_code += stride) {
        const float s = common::decode_e4m3(static_cast<std::uint8_t>(s_code));
        unsigned lo = 0, hi = 0;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const unsigned q =
                __nv_cvt_float_to_fp8(kE2M1Mag[m] * s, __NV_SATFINITE, __NV_E4M3);
            lo |= (q & 0xFFu) << (m * 8);
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const unsigned q =
                __nv_cvt_float_to_fp8(kE2M1Mag[m + 4] * s, __NV_SATFINITE, __NV_E4M3);
            hi |= (q & 0xFFu) << (m * 8);
        }
        lut[s_code] = make_uint2(lo, hi);
    }
}

template <class Schedule>
__device__ __forceinline__ void nvfp4_w4a8_tma_raster(int& row_tile, int& token_tile) {
    if constexpr (Schedule::kRaster == Nvfp4W4A8TmaRaster::RowFast) {
        row_tile   = static_cast<int>(blockIdx.x);
        token_tile = static_cast<int>(blockIdx.y);
    } else if constexpr (Schedule::kRaster == Nvfp4W4A8TmaRaster::TokenFast) {
        const int tiles_n = static_cast<int>(gridDim.y);
        const int linear  = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) +
                            static_cast<int>(blockIdx.x);
        row_tile   = linear / tiles_n;
        token_tile = linear - row_tile * tiles_n;
    } else {
        const int tiles_m    = static_cast<int>(gridDim.x);
        const int tiles_n    = static_cast<int>(gridDim.y);
        const int linear     = static_cast<int>(blockIdx.y) * tiles_m + static_cast<int>(blockIdx.x);
        const int group_span = Schedule::kRasterGroupRows * tiles_n;
        const int first_row  = (linear / group_span) * Schedule::kRasterGroupRows;
        const int group_rows = min(Schedule::kRasterGroupRows, tiles_m - first_row);
        const int within     = linear % group_span;
        row_tile             = first_row + within % group_rows;
        token_tile           = within / group_rows;
    }
}

// ---------------------------------------------------------------------------
// Main W4A8 TMA kernel.
// ---------------------------------------------------------------------------

template <class Schedule, bool FullTokens, class Output, class Epilogue,
          class Rows = Nvfp4IdentityRows>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void
nvfp4_w4a8_tma_kernel(const __grid_constant__ Nvfp4W4A8TmaDescriptors descriptors, float alpha,
                      Output output, Epilogue epilogue, int rows, int input_rows, int token_offset,
                      int count) {
    static_assert(!Rows::kPaired, "nvfp4_w4a8_tma_kernel supports contiguous row tiles only");
    const int K      = Schedule::kStaticK ? Schedule::kStaticK : input_rows;
    const int tokens = token_offset + count;
    constexpr int BM = Schedule::kBlockRows;
    constexpr int BN = Schedule::kBlockTokens;
    constexpr int BK = Schedule::kBlockK;
    constexpr int ST = Schedule::kStages;
    constexpr int WM = Schedule::kWarpRows;
    constexpr int WN = Schedule::kWarpTokens;
    constexpr int MT = Schedule::kMmaRows;
    constexpr int NT = Schedule::kMmaTokens;
    constexpr int KSUB    = Schedule::kMmaK;     // K32 steps per stage (2 or 4)
    constexpr int SFSTEPS = Schedule::kSfSteps;  // code stages per K512 scale tile (8 or 4)
    constexpr int SC      = Schedule::kScaleStages;
    constexpr bool kUseLut = (Schedule::kDecode == Nvfp4W4A8Decode::LutPrmt);

    extern __shared__ __align__(1024) unsigned char shared_bytes[];
    auto& shared = *reinterpret_cast<Nvfp4W4A8TmaSharedStorage<Schedule, Epilogue>*>(shared_bytes);

    int row_tile   = 0;
    int token_tile = 0;
    nvfp4_w4a8_tma_raster<Schedule>(row_tile, token_tile);
    const int row_begin   = row_tile * BM;
    const int token_begin = token_offset + token_tile * BN;

    if constexpr (kUseLut) {
        nvfp4_w4a8_init_lut(shared.lut, static_cast<int>(threadIdx.x), Schedule::kThreads);
    }
    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < ST; ++stage) {
            common::cta_mbarrier_init(&shared.full[stage], 1);
            common::cta_mbarrier_init(&shared.empty[stage], Schedule::kConsumerWarps);
        }
#pragma unroll
        for (int s = 0; s < SC; ++s) {
            common::cta_mbarrier_init(&shared.sf_full[s], 1);
            common::cta_mbarrier_init(&shared.sf_empty[s], Schedule::kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    const int kTiles = K / BK;

    // Producer warp(s)
    if (threadIdx.x < Schedule::kProducerThreads) {
        if constexpr (Schedule::kProducerThreads == 128) {
            asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" : : : "memory");
        }
        if (threadIdx.x == 0) {
            auto& tensors = shared.scratch.tensors;
            constexpr std::uint32_t kTxBytes = static_cast<std::uint32_t>(
                Schedule::kActCodeStageBytes + Schedule::kWeightCodeStageBytes +
                Schedule::kWeightScaleStageBytes);
            constexpr std::uint32_t kSfTxBytes =
                static_cast<std::uint32_t>(Schedule::kActScaleGroupBytes);

            const auto issue_x_scales = [&](int sf_group) {
                const int sf_slot = sf_group & 1;
                common::cta_mbarrier_wait(&shared.sf_empty[sf_slot],
                                          1U ^ ((sf_group / 2) & 1U));
                common::cta_mbarrier_arrive_expect_tx(&shared.sf_full[sf_slot], kSfTxBytes);
                common::tma_load_2d(tensors.x_scales[sf_slot], &descriptors.x_scales,
                                    sf_group * 16, token_begin, &shared.sf_full[sf_slot]);
            };

#pragma unroll
            for (int sf_group = 0; sf_group < SC && sf_group * SFSTEPS < kTiles; ++sf_group) {
                issue_x_scales(sf_group);
            }

#pragma unroll 1
            for (int k_tile = 0; k_tile < kTiles; ++k_tile) {
                const int stage                 = k_tile % ST;
                const std::uint32_t empty_phase = 1U ^ ((k_tile / ST) & 1U);
                common::cta_mbarrier_wait(&shared.empty[stage], empty_phase);

                if ((k_tile % SFSTEPS) == 0 && (k_tile / SFSTEPS) >= SC) {
                    issue_x_scales(k_tile / SFSTEPS);
                }

                common::cta_mbarrier_arrive_expect_tx(&shared.full[stage], kTxBytes);
                common::tma_load_2d(tensors.x_codes[stage], &descriptors.x_codes, k_tile * BK,
                                    token_begin, &shared.full[stage]);
                common::tma_load_2d(tensors.b_codes[stage], &descriptors.b_codes,
                                    k_tile * Schedule::kCodeRowBytes, row_begin,
                                    &shared.full[stage]);

#pragma unroll
                for (int slab = 0; slab < Schedule::kScaleSlabRows; ++slab) {
                    const int slab_row_begin = row_begin + slab * 128;
                    const int scale_row =
                        ((slab_row_begin / 128) * (K / 64) + k_tile * Schedule::kK64PerStage) * 32;
                    common::tma_load_2d(
                        tensors.b_scales[stage] + slab * Schedule::kK64PerStage * 512,
                        &descriptors.b_scales, 0, scale_row, &shared.full[stage]);
                }
            }
        }
        return;
    }

    // Consumer warps
    if constexpr (Schedule::kProducerThreads == 128) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" : : : "memory");
    }
    auto& tensors             = shared.scratch.tensors;
    const int consumer_thread = static_cast<int>(threadIdx.x) - Schedule::kProducerThreads;
    const int warp            = consumer_thread >> 5;
    const int lane            = consumer_thread & 31;
    const int wm              = warp / Schedule::kWarpsTokens;
    const int wn              = warp - wm * Schedule::kWarpsTokens;
    const int gid             = lane >> 2;
    const int lid             = lane & 3;
    const bool is_scale_hi    = (lid == 1);

    const int b_inner_token = lane & 7;
    const int b_col_offset  = ((lane >> 3) & 1) << 4; // 0 or 16 bytes (E4M3)
    const int row_base      = wm * WM + gid;
    const int scale_row_sub = row_begin & 127;

    float accumulators[MT][NT][4] = {};

#pragma unroll 1
    for (int k_tile = 0; k_tile < kTiles; ++k_tile) {
        const int stage                = k_tile % ST;
        const std::uint32_t full_phase = (k_tile / ST) & 1U;
        common::cta_mbarrier_wait(&shared.full[stage], full_phase);

        const int sf_group = k_tile / SFSTEPS;
        const int sf_slot  = sf_group & 1;
        if ((k_tile % SFSTEPS) == 0) {
            common::cta_mbarrier_wait(&shared.sf_full[sf_slot], (sf_group / 2) & 1U);
        }

        const auto* tile_x        = tensors.x_codes[stage];
        const auto* tile_codes    = tensors.b_codes[stage];
        const auto* tile_b_scales = tensors.b_scales[stage];
        const auto* tile_x_scales = tensors.x_scales[sf_slot] + (k_tile % SFSTEPS) * KSUB;

        // Load packed activation UE8M0 scales for this K-stage (4 bytes for BK=128, 2 for BK=64).
        unsigned sx[NT];
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            const int token = wn * WN + ni * 8 + gid;
            if constexpr (BK == 128) {
                sx[ni] = common::load_vec<unsigned>(tile_x_scales + token * 16);
            } else {
                sx[ni] = static_cast<unsigned>(
                    common::load_vec<std::uint16_t>(tile_x_scales + token * 16));
            }
        }

        // Load raw packed NVFP4 E4M3 weight scales (4 scales per K64 word) and pre-pack
        // the per-K32 UE8M0 scale words matching mma_fp8_e4m3_scaled byte lanes.
        unsigned sw_raw[MT][2][Schedule::kK64PerStage];
        unsigned sw_ue8m0[MT];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            unsigned packed_ue = 0;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int r_in_tile = row_base + mi * 16 + half * 8;
                const int r_abs     = (BM == 128) ? r_in_tile : (scale_row_sub + r_in_tile);
                const int slab      = (BM <= 128) ? 0 : (r_in_tile >> 7);
                const int r         = (BM <= 128) ? r_abs : (r_in_tile & 127);
#pragma unroll
                for (int k64 = 0; k64 < Schedule::kK64PerStage; ++k64) {
                    sw_raw[mi][half][k64] = common::load_vec<unsigned>(
                        tile_b_scales + (slab * Schedule::kK64PerStage + k64) * 512 +
                        (r & 31) * 16 + (r >> 5) * 4);
                }
            }
#pragma unroll
            for (int k_step = 0; k_step < KSUB; ++k_step) {
                const int k64       = k_step >> 1;
                const int shift16   = (k_step & 1) * 16;
                const unsigned pair = ((is_scale_hi ? sw_raw[mi][1][k64] : sw_raw[mi][0][k64]) >>
                                       shift16) &
                                      0xFFFFu;
                packed_ue |= nvfp4_w4a8_ue8m0_from_pair(pair) << (k_step * 8);
            }
            sw_ue8m0[mi] = packed_ue;
        }

        // Decode A-fragment for one K32 step across all MT row atoms.
        const auto decode_a = [&](unsigned (&a_dst)[MT][4], int k_step) {
            const int k64      = k_step >> 1;
            const int shift16  = (k_step & 1) * 16;
            const int log_byte = k_step * 16 + lid * 2;
            unsigned p0_lo[MT], p0_hi[MT], p1_lo[MT], p1_hi[MT];
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int r0 = row_base + mi * 16;
                const int r1 = r0 + 8;
                p0_lo[mi]    = static_cast<unsigned>(common::load_vec<std::uint16_t>(
                    tile_codes + nvfp4_w4a8_tma_code_offset<Schedule>(r0, log_byte)));
                p0_hi[mi]    = static_cast<unsigned>(common::load_vec<std::uint16_t>(
                    tile_codes + nvfp4_w4a8_tma_code_offset<Schedule>(r0, log_byte + 8)));
                p1_lo[mi]    = static_cast<unsigned>(common::load_vec<std::uint16_t>(
                    tile_codes + nvfp4_w4a8_tma_code_offset<Schedule>(r1, log_byte)));
                p1_hi[mi]    = static_cast<unsigned>(common::load_vec<std::uint16_t>(
                    tile_codes + nvfp4_w4a8_tma_code_offset<Schedule>(r1, log_byte + 8)));
            }
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const unsigned s0_pair = (sw_raw[mi][0][k64] >> shift16) & 0xFFFFu;
                const unsigned s1_pair = (sw_raw[mi][1][k64] >> shift16) & 0xFFFFu;
                const unsigned s0_norm = nvfp4_w4a8_norm_scale_f16x2(s0_pair);
                const unsigned s1_norm = nvfp4_w4a8_norm_scale_f16x2(s1_pair);
                if constexpr (kUseLut) {
                    unsigned short q0, q1;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(q0) : "r"(s0_norm));
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(q1) : "r"(s1_norm));
                    const uint2 lut0_lo = shared.lut[q0 & 0x7Fu];
                    const uint2 lut0_hi = shared.lut[(q0 >> 8) & 0x7Fu];
                    const uint2 lut1_lo = shared.lut[q1 & 0x7Fu];
                    const uint2 lut1_hi = shared.lut[(q1 >> 8) & 0x7Fu];
                    a_dst[mi][0]        = nvfp4_w4a8_decode_k16_lut(p0_lo[mi], lut0_lo);
                    a_dst[mi][2]        = nvfp4_w4a8_decode_k16_lut(p0_hi[mi], lut0_hi);
                    a_dst[mi][1]        = nvfp4_w4a8_decode_k16_lut(p1_lo[mi], lut1_lo);
                    a_dst[mi][3]        = nvfp4_w4a8_decode_k16_lut(p1_hi[mi], lut1_hi);
                } else {
                    const unsigned sf0_lo = nvfp4_w4a8_bcast_lo16(s0_norm);
                    const unsigned sf0_hi = nvfp4_w4a8_bcast_hi16(s0_norm);
                    const unsigned sf1_lo = nvfp4_w4a8_bcast_lo16(s1_norm);
                    const unsigned sf1_hi = nvfp4_w4a8_bcast_hi16(s1_norm);
                    a_dst[mi][0]          = nvfp4_w4a8_decode_k16_f16(p0_lo[mi], sf0_lo);
                    a_dst[mi][2]          = nvfp4_w4a8_decode_k16_f16(p0_hi[mi], sf0_hi);
                    a_dst[mi][1]          = nvfp4_w4a8_decode_k16_f16(p1_lo[mi], sf1_lo);
                    a_dst[mi][3]          = nvfp4_w4a8_decode_k16_f16(p1_hi[mi], sf1_hi);
                }
            }
        };

        const auto load_b_all = [&](unsigned (&b_dst)[NT][2], int k_step) {
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int token = wn * WN + ni * 8 + b_inner_token;
                const int col   = k_step * 32 + b_col_offset;
                common::ldmatrix_x2(
                    b_dst[ni][0], b_dst[ni][1],
                    common::smem_addr(tile_x + nvfp4_w4a8_tma_act_offset<Schedule>(token, col)));
            }
        };

        if constexpr (Schedule::kPipeline == Nvfp4W4A8TmaFragmentPipeline::PingPong) {
            unsigned a_frag[2][MT][4];
            unsigned b_frag[2][NT][2];
            decode_a(a_frag[0], 0);
            load_b_all(b_frag[0], 0);
#pragma unroll
            for (int k_step = 0; k_step < KSUB; ++k_step) {
                const int slot = k_step & 1;
                if (k_step + 1 < KSUB) {
                    decode_a(a_frag[slot ^ 1], k_step + 1);
                    load_b_all(b_frag[slot ^ 1], k_step + 1);
                }
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    const unsigned sa = sw_ue8m0[mi];
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        auto& a = accumulators[mi][ni];
                        common::mma_fp8_e4m3_scaled(a[0], a[1], a[2], a[3], a_frag[slot][mi][0],
                                                    a_frag[slot][mi][1], a_frag[slot][mi][2],
                                                    a_frag[slot][mi][3], b_frag[slot][ni][0],
                                                    b_frag[slot][ni][1], sa, sx[ni],
                                                    static_cast<unsigned short>(k_step));
                    }
                }
            }
        } else if constexpr (Schedule::kPipeline == Nvfp4W4A8TmaFragmentPipeline::PingPongA) {
            unsigned a_frag[2][MT][4];
            unsigned b_frag[NT][2];
            decode_a(a_frag[0], 0);
#pragma unroll
            for (int k_step = 0; k_step < KSUB; ++k_step) {
                const int slot = k_step & 1;
                load_b_all(b_frag, k_step);
                if (k_step + 1 < KSUB) {
                    decode_a(a_frag[slot ^ 1], k_step + 1);
                }
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    const unsigned sa = sw_ue8m0[mi];
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        auto& a = accumulators[mi][ni];
                        common::mma_fp8_e4m3_scaled(a[0], a[1], a[2], a[3], a_frag[slot][mi][0],
                                                    a_frag[slot][mi][1], a_frag[slot][mi][2],
                                                    a_frag[slot][mi][3], b_frag[ni][0],
                                                    b_frag[ni][1], sa, sx[ni],
                                                    static_cast<unsigned short>(k_step));
                    }
                }
            }
        } else {
            // StreamB: double-buffer A across k_step and stream B in chunks of kBChunk.
            constexpr int kBC      = Schedule::kBChunk;
            constexpr int kBChunks = NT / kBC;
            unsigned a_frag[2][MT][4];
            unsigned b_frag[2][kBC][2];
            const auto load_b_chunk = [&](int b_slot, int k_step, int chunk) {
#pragma unroll
                for (int j = 0; j < kBC; ++j) {
                    const int ni    = chunk * kBC + j;
                    const int token = wn * WN + ni * 8 + b_inner_token;
                    const int col   = k_step * 32 + b_col_offset;
                    common::ldmatrix_x2(
                        b_frag[b_slot][j][0], b_frag[b_slot][j][1],
                        common::smem_addr(
                            tile_x + nvfp4_w4a8_tma_act_offset<Schedule>(token, col)));
                }
            };
            decode_a(a_frag[0], 0);
            load_b_chunk(0, 0, 0);
#pragma unroll
            for (int k_step = 0; k_step < KSUB; ++k_step) {
                const int a_slot = k_step & 1;
#pragma unroll
                for (int chunk = 0; chunk < kBChunks; ++chunk) {
                    const int step_idx = k_step * kBChunks + chunk;
                    const int b_slot   = step_idx & 1;
                    if (chunk + 1 < kBChunks) {
                        load_b_chunk(b_slot ^ 1, k_step, chunk + 1);
                    } else if (k_step + 1 < KSUB) {
                        load_b_chunk(b_slot ^ 1, k_step + 1, 0);
                    }
                    constexpr int kDecodeChunk = (kBChunks >= 2) ? 1 : 0;
                    if (chunk == kDecodeChunk && k_step + 1 < KSUB) {
                        decode_a(a_frag[a_slot ^ 1], k_step + 1);
                    }
#pragma unroll
                    for (int j = 0; j < kBC; ++j) {
                        const int ni = chunk * kBC + j;
#pragma unroll
                        for (int mi = 0; mi < MT; ++mi) {
                            auto& a = accumulators[mi][ni];
                            common::mma_fp8_e4m3_scaled(a[0], a[1], a[2], a[3],
                                                        a_frag[a_slot][mi][0],
                                                        a_frag[a_slot][mi][1],
                                                        a_frag[a_slot][mi][2],
                                                        a_frag[a_slot][mi][3],
                                                        b_frag[b_slot][j][0], b_frag[b_slot][j][1],
                                                        sw_ue8m0[mi], sx[ni],
                                                        static_cast<unsigned short>(k_step));
                        }
                    }
                }
            }
        }

        // Order generic SMEM reads before producer's next async TMA write.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) {
            common::cta_mbarrier_arrive(&shared.empty[stage]);
            if ((k_tile % SFSTEPS) == (SFSTEPS - 1)) {
                common::cta_mbarrier_arrive(&shared.sf_empty[sf_slot]);
            }
        }
    }

    asm volatile("bar.sync 1, %0;" : : "r"(Schedule::kConsumerThreads) : "memory");

    const auto destination = linear_output_tile<BM>(output, row_begin);
    if constexpr (requires {
                      epilogue.template finish_tile<Nvfp4W4A8TmaConsumerSchedule<Schedule>,
                                                    FullTokens>(destination, shared_bytes,
                                                                accumulators, row_begin,
                                                                token_begin, rows, tokens);
                  }) {
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                accumulators[mi][ni][0] *= alpha;
                accumulators[mi][ni][1] *= alpha;
                accumulators[mi][ni][2] *= alpha;
                accumulators[mi][ni][3] *= alpha;
            }
        }
        epilogue.template finish_tile<Nvfp4W4A8TmaConsumerSchedule<Schedule>, FullTokens>(
            destination, shared_bytes, accumulators, row_begin, token_begin, rows, tokens);
    } else {
        // Stage BF16 outputs through SMEM and drain with coalesced 16-byte uint4 stores along row.
        constexpr int stride = Schedule::kOutputStride;
        auto* tile           = shared.scratch.output;
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int r0 = wm * WM + mi * 16 + gid;
            const int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int t0  = wn * WN + ni * 8 + 2 * lid;
                const int t1  = t0 + 1;
                const auto& v = accumulators[mi][ni];
                float v0      = v[0] * alpha;
                float v1      = v[1] * alpha;
                float v2      = v[2] * alpha;
                float v3      = v[3] * alpha;
                if (FullTokens || token_begin + t0 < tokens) {
                    v0 = epilogue.apply(row_begin + r0, token_begin + t0, v0);
                    v2 = epilogue.apply(row_begin + r1, token_begin + t0, v2);
                }
                if (FullTokens || token_begin + t1 < tokens) {
                    v1 = epilogue.apply(row_begin + r0, token_begin + t1, v1);
                    v3 = epilogue.apply(row_begin + r1, token_begin + t1, v3);
                }
                tile[t0 * stride + r0] = __float2bfloat16_rn(v0);
                tile[t0 * stride + r1] = __float2bfloat16_rn(v2);
                tile[t1 * stride + r0] = __float2bfloat16_rn(v1);
                tile[t1 * stride + r1] = __float2bfloat16_rn(v3);
            }
        }
        asm volatile("bar.sync 1, %0;" : : "r"(Schedule::kConsumerThreads) : "memory");
        constexpr int kVecsPerToken = BM / 8;
        for (int item = consumer_thread; item < BN * kVecsPerToken;
             item += Schedule::kConsumerThreads) {
            const int t = item / kVecsPerToken;
            const int r = (item - t * kVecsPerToken) * 8;
            if (FullTokens || token_begin + t < tokens) {
                linear_store_bf16_vector(destination, row_begin + r, token_begin + t,
                                         common::load_vec<uint4>(tile + t * stride + r));
            }
        }
    }
}

template <class Schedule>
void validate_nvfp4_w4a8_operands(const Nvfp4W4A8Operands& p) {
    const auto aligned16 = [](const void* v) {
        return v != nullptr && (reinterpret_cast<std::uintptr_t>(v) % 16) == 0;
    };
    if (p.rows <= 0 || (p.rows % 128) != 0 || (p.rows % Schedule::kBlockRows) != 0)
        throw std::invalid_argument("NVFP4 W4A8 TMA requires rows aligned to 128 and BlockRows");
    if (p.k <= 0 || (p.k % 512) != 0 || (p.k % Schedule::kBlockK) != 0)
        throw std::invalid_argument("NVFP4 W4A8 TMA requires K aligned to 512 and BlockK");
    if (p.tokens <= 0 || !std::isfinite(p.alpha) || p.alpha <= 0.0f)
        throw std::invalid_argument("NVFP4 W4A8 TMA requires positive tokens and finite alpha");
    if (!aligned16(p.x_codes) || !aligned16(p.x_scales) || !aligned16(p.codes) ||
        !aligned16(p.scales))
        throw std::invalid_argument("NVFP4 W4A8 TMA requires 16-byte aligned pointers");
    if constexpr (Schedule::kStaticK > 0) {
        if (p.k != Schedule::kStaticK)
            throw std::invalid_argument("NVFP4 W4A8 static K does not match operands");
    }
}

template <class Schedule, class Output, class Epilogue, class Rows = Nvfp4IdentityRows>
void launch_nvfp4_w4a8_tma(const Nvfp4W4A8Operands& p, Output output, Epilogue epilogue,
                           cudaStream_t stream, Rows = {}) {
    static_assert(!Rows::kPaired, "NVFP4 W4A8 TMA requires contiguous row tiles");
    validate_nvfp4_w4a8_operands<Schedule>(p);
    constexpr int bytes = static_cast<int>(sizeof(Nvfp4W4A8TmaSharedStorage<Schedule, Epilogue>));
    static_assert(bytes <= 99 * 1024, "NVFP4 W4A8 TMA shared storage exceeds 99 KiB limit");
    static_assert(Schedule::kMinBlocksPerSm < 2 || bytes <= 49 * 1024,
                  "NVFP4 W4A8 TMA M2 schedule exceeds 49 KiB/CTA");

    const auto descriptors = make_nvfp4_w4a8_tma_descriptors<Schedule>(p);

    common::for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(p.rows / Schedule::kBlockRows,
                        common::div_up(count, Schedule::kBlockTokens));
        const auto launch = [&]<bool FullTokens>() {
            constexpr auto kernel =
                nvfp4_w4a8_tma_kernel<Schedule, FullTokens, Output, Epilogue, Rows>;
            (void)common::prepare_shared<bytes, kernel, true>();
            // Named again here: MSVC cannot reach a constexpr local inside this lambda (C2326).
            nvfp4_w4a8_tma_kernel<Schedule, FullTokens, Output, Epilogue, Rows>
                <<<grid, Schedule::kThreads, bytes, stream>>>(descriptors, p.alpha, output,
                                                              epilogue, p.rows, p.k, offset, count);
            CUDA_CHECK(cudaGetLastError());
        };
        if (count % Schedule::kBlockTokens == 0)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    });
}

} // namespace ninfer::ops::detail
