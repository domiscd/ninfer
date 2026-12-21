#include "ops/linear/kernels/nvfp4/nvfp4_a4_plan.h"
#include "ops/linear/kernels/nvfp4/nvfp4_a4_quantize.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_a4_tma.cuh"
#include "ops/linear/projection/nvfp4_mul/dispatch.h"
#include "ops/linear/projection/nvfp4_mul/a16_tma_launch.cuh"
#include "ops/linear/projection/nvfp4_mul/gate_up_swiglu_tma.cuh"
#include "ops/linear/projection/nvfp4_mul/launch.cuh"
#include "ops/linear/projection/nvfp4_mul/mid_t_schedules.cuh"
#include "ops/linear/projection/nvfp4_mul/w4a8_tma_launch.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_a16_warp.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_a4_mma.cuh"

namespace ninfer::ops::detail {
namespace {

template <int K, int Columns>
void narrow(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const auto p   = nvfp4_mul_a16_operands(x, w);
    using Geometry = Nvfp4ScheduleInstance<Nvfp4ActivationGeometry<K>, K, Columns>;
    validate_nvfp4_operands<Geometry>(p);
    auto* dst = static_cast<__nv_bfloat16*>(out.data);
    // Cold-HBM3e benchmarked winners on RTX PRO 6000 Blackwell:
    // - S8 W1 M2 (25.6 KiB SMEM, 512 B/row in flight) hits 1393 GB/s (+23-24%) on
    //   out_head (202112x6656) and dfl_gu (39936x6656), +15.6% on attn_out, +2.6% on qkvg.
    // - dfl_down / dfl_feat (6656x19968/33280) prefer S5 W4 M2 (104 CTAs -> 1238 GB/s).
    // - dfl_qkv (6144x6656) prefers S5 W1 M4 (384 CTAs -> 1204 GB/s).
    if constexpr (Columns == 8) {
        if (p.rows >= 16384) {
            nvfp4_a16_warp_kernel<K, Columns, 8, 1, 2><<<p.rows / 16, 32, 0, stream>>>(p, dst);
        } else if (p.rows == 8704 && (p.rows % 64) == 0) {
            // qkvg (8704x6656): 4-warp fits 1 wave (136 CTAs) with 4x less activation traffic.
            nvfp4_a16_warp_kernel<K, Columns, 4, 4, 2><<<p.rows / 64, 128, 0, stream>>>(p, dst);
        } else if (p.rows == 6656 && K == 4096) {
            nvfp4_a16_warp_kernel<K, Columns, 8, 1, 2><<<p.rows / 16, 32, 0, stream>>>(p, dst);
        } else if (p.rows == 6656 && K >= 19968 && (p.rows % 32) == 0) {
            // dfl_down / dfl_feat: 2-warp keeps 208 CTAs active across 188 SMs.
            nvfp4_a16_warp_kernel<K, Columns, 5, 2, 3><<<p.rows / 32, 64, 0, stream>>>(p, dst);
        } else if (p.rows == 6144) {
            nvfp4_a16_warp_kernel<K, Columns, 5, 1, 4><<<p.rows / 16, 32, 0, stream>>>(p, dst);
        } else {
            nvfp4_a16_warp_kernel<K, Columns, 8, 1, 2><<<p.rows / 16, 32, 0, stream>>>(p, dst);
        }
    } else {
        if (p.rows >= 100000 && (p.rows % 64) == 0) {
            nvfp4_a16_warp_kernel<K, Columns, 4, 4, 2><<<p.rows / 64, 128, 0, stream>>>(p, dst);
        } else if (p.rows >= 16384) {
            nvfp4_a16_warp_kernel<K, Columns, 5, 1, 3><<<p.rows / 16, 32, 0, stream>>>(p, dst);
        } else if (p.rows == 8704 && (p.rows % 64) == 0) {
            nvfp4_a16_warp_kernel<K, Columns, 4, 4, 2><<<p.rows / 64, 128, 0, stream>>>(p, dst);
        } else if (p.rows == 6656 && K >= 19968 && (p.rows % 32) == 0) {
            nvfp4_a16_warp_kernel<K, Columns, 4, 2, 3><<<p.rows / 32, 64, 0, stream>>>(p, dst);
        } else {
            nvfp4_a16_warp_kernel<K, Columns, 5, 1, 3><<<p.rows / 16, 32, 0, stream>>>(p, dst);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int K>
Nvfp4MulRoute a16(int tokens) {
    // Preserve the MMA K order across compact rows, verification and packed prefill.
    if constexpr (K == 6656) {
        if (tokens > 128) {
            if (tokens <= 384)
                return {nvfp4_mul_linear_a16_tma<
                            Nvfp4ScheduleInstance<Nvfp4A16Tma_128x128_K64_S4_L2_G8, K>>,
                        true};
            if (tokens <= 768)
                return {nvfp4_mul_linear_a16_tma<
                            Nvfp4ScheduleInstance<Nvfp4A16Tma_128x256_K64_S2_P128_SB_L2_G8, K>>,
                        true};
            if (tokens <= 1536)
                return {nvfp4_mul_linear_a16_tma<
                            Nvfp4ScheduleInstance<Nvfp4A16Tma_128x128_K64_S4_P128_L2_G8, K>>,
                        true};
            if (tokens <= 3072)
                return {nvfp4_mul_linear_a16_tma<
                            Nvfp4ScheduleInstance<Nvfp4A16Tma_128x256_K64_S2_P128_SB_G8, K>>,
                        true};
            return {nvfp4_mul_linear_a16_tma<
                        Nvfp4ScheduleInstance<Nvfp4A16Tma_128x256_K64_S2_P128_PP_L2_G8, K>>,
                    true};
        }
    } else if constexpr (K == 4096) {
        if (tokens > 128) {
            if (tokens <= 384)
                return {nvfp4_mul_linear_a16_tma<
                            Nvfp4ScheduleInstance<Nvfp4A16Tma_128x128_K128_S2_G8, K>>,
                        true};
            if (tokens <= 768)
                return {nvfp4_mul_linear_a16_tma<
                            Nvfp4ScheduleInstance<Nvfp4A16Tma_128x256_K64_S2_P128_SB_L2_TF, K>>,
                        true};
            if (tokens <= 1536)
                return {nvfp4_mul_linear_a16_tma<
                            Nvfp4ScheduleInstance<Nvfp4A16Tma_64x128_K64_S2_M2_L2_G8, K>>,
                        true};
            if (tokens <= 3072)
                return {nvfp4_mul_linear_a16_tma<
                            Nvfp4ScheduleInstance<Nvfp4A16Tma_128x128_K64_S4_P128_L2_G8, K>>,
                        true};
            return {nvfp4_mul_linear_a16_tma<
                        Nvfp4ScheduleInstance<Nvfp4A16Tma_128x256_K64_S2_P128_SB_L2_TF, K>>,
                    true};
        }
    } else if constexpr (K == 1536 || K == 19968 || K == 33280) {
        if (tokens > 128) return select_nvfp4_mul_a16_tma<K>(tokens);
    }
    if (tokens <= 8) return {narrow<K, 8>, true};
    if (tokens <= 16) return {narrow<K, 16>, true};
    if (tokens <= 32) return mid_t_a16_17_32<K>();
    if (tokens <= 64) return mid_t_a16_33_64<K>();
    return mid_t_a16_65_128<K>();
}

template <int K, class Schedule, bool Programmatic = false, bool FusedSwiglu = false>
void a4(const Tensor& x, const Weight& w, Tensor& out, Nvfp4A4Workspace scratch,
        cudaStream_t stream) {
    // Retain both FP32 division boundaries of the ModelOpt multiplier codec.
    constexpr auto layout = Nvfp4ScaleLayout::RowMajor;
    constexpr int threads = 256;
    const int groups      = (K / 16) * x.ne[1];
    if constexpr (FusedSwiglu) {
        nvfp4_a4_packed_swiglu_quantize_kernel<Nvfp4ActivationGeometry<K>, threads, layout,
                                               Programmatic, true>
            <<<(groups + threads - 1) / threads, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), scratch.codes, scratch.scales, x.ne[1],
                x.ne[1], w.input_scale);
    } else {
        nvfp4_a4_quantize_kernel<Nvfp4ActivationGeometry<K>, threads, layout, __nv_bfloat16,
                                 Programmatic, true>
            <<<(groups + threads - 1) / threads, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), scratch.codes, scratch.scales, x.ne[1],
                x.ne[1], w.input_scale);
    }
    CUDA_CHECK(cudaGetLastError());
    Nvfp4A4Operands operands{scratch.codes,
                             scratch.scales,
                             static_cast<const uint8_t*>(w.qdata),
                             static_cast<const uint8_t*>(w.scales),
                             w.n,
                             w.k,
                             x.ne[1],
                             w.input_scale * w.weight_scale,
                             layout};
    launch_nvfp4_a4_mma<Nvfp4ScheduleInstance<Schedule, K>, Programmatic>(
        operands, LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
        LinearIdentityEpilogue{}, stream);
}

template <int K, Nvfp4ScaleLayout Layout, class TmaSchedule, bool FusedSwiglu = false>
void a4_tma(const Tensor& x, const Weight& w, Tensor& out, Nvfp4A4Workspace scratch,
            cudaStream_t stream) {
    constexpr int threads    = 256;
    const int written_tokens = nvfp4_a4_padded_tokens(x.ne[1], Layout);
    const auto needed        = static_cast<std::size_t>(written_tokens) * (K / 16);
    if (scratch.scale_bytes < needed)
        throw std::invalid_argument("NVFP4_MUL A4 TMA: scale workspace too small");
    const int tasks = written_tokens * (K / 16);
    if constexpr (FusedSwiglu) {
        nvfp4_a4_packed_swiglu_quantize_kernel<Nvfp4ActivationGeometry<K>, threads, Layout, false,
                                               true>
            <<<(tasks + threads - 1) / threads, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), scratch.codes, scratch.scales, x.ne[1],
                written_tokens, w.input_scale);
    } else {
        nvfp4_a4_quantize_kernel<Nvfp4ActivationGeometry<K>, threads, Layout, __nv_bfloat16, false,
                                 true><<<(tasks + threads - 1) / threads, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), scratch.codes, scratch.scales, x.ne[1],
            written_tokens, w.input_scale);
    }
    CUDA_CHECK(cudaGetLastError());
    Nvfp4A4Operands operands{scratch.codes,
                             scratch.scales,
                             static_cast<const uint8_t*>(w.qdata),
                             static_cast<const uint8_t*>(w.scales),
                             w.n,
                             w.k,
                             x.ne[1],
                             w.input_scale * w.weight_scale,
                             Layout};
    launch_nvfp4_a4_tma_mma<Nvfp4ScheduleInstance<TmaSchedule, K>>(
        operands, LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
        LinearIdentityEpilogue{}, stream);
}

template <bool FusedSwiglu>
void dispatch_k19968_a4(const Tensor& x, const Weight& w, Tensor& out, Nvfp4A4Workspace scratch,
                        cudaStream_t stream) {
    using Tma128 = Nvfp4A4TmaMmaSchedule<128, 4, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;
    // N=6656: BlockRows=32 produces 208 CTAs across 188 SMs for T<=128 (vs 52 CTAs before).
    if (x.ne[1] <= 16) {
#if NINFER_DECODE_A4_16_CFG == 1
        return a4<19968, Nvfp4A4_16x16x512_1x2_S4_M2, true, FusedSwiglu>(x, w, out, scratch, stream);
#elif NINFER_DECODE_A4_16_CFG == 2
        return a4<19968, Nvfp4A4_16x32x512_1x4_S4_M1, true, FusedSwiglu>(x, w, out, scratch, stream);
#elif NINFER_DECODE_A4_16_CFG == 3
        return a4<19968, Nvfp4A4_16x32x512_1x4_S3_M2_CA, true, FusedSwiglu>(x, w, out, scratch, stream);
#elif NINFER_DECODE_A4_16_CFG == 4
        if (x.ne[1] <= 8)
            return a4_t8<19968, Nvfp4A4T8_32x8x512_W2_S4_M2, true, FusedSwiglu>(x, w, out, scratch, stream);
        return a4<19968, Nvfp4A4_16x32x512_1x4_S3_M2, true, FusedSwiglu>(x, w, out, scratch, stream);
#elif NINFER_DECODE_A4_16_CFG == 5
        if (x.ne[1] <= 8)
            return a4_t8<19968, Nvfp4A4T8_64x8x512_W4_S4_M1, true, FusedSwiglu>(x, w, out, scratch, stream);
        return a4<19968, Nvfp4A4_16x32x512_1x4_S3_M2, true, FusedSwiglu>(x, w, out, scratch, stream);
#else
        return a4<19968, Nvfp4A4_16x32x512_1x4_S3_M2, true, FusedSwiglu>(x, w, out, scratch, stream);
#endif
    }
    if (x.ne[1] <= 32) {
#if NINFER_MID_T_A4_32_CFG == 1
        return a4<19968, Nvfp4A4_32x32x256_2x2_S3_M2, true, FusedSwiglu>(x, w, out, scratch, stream);
#else
        return a4<19968, Nvfp4A4_32x64x512_2x4_S3_M1, true, FusedSwiglu>(x, w, out, scratch, stream);
#endif
    }
    if (x.ne[1] <= 64) {
#if NINFER_MID_T_A4_64_CFG == 1
        return a4<19968, Nvfp4A4_64x32x512_4x2_S3_M1, true, FusedSwiglu>(x, w, out, scratch, stream);
#elif NINFER_MID_T_A4_64_CFG == 2
        return a4<19968, Nvfp4A4_64x32x512_2x2_S3_M1, true, FusedSwiglu>(x, w, out, scratch, stream);
#elif NINFER_MID_T_A4_64_CFG == 3
        return a4<19968, Nvfp4A4_64x32x256_2x2_S3_M2, true, FusedSwiglu>(x, w, out, scratch, stream);
#elif NINFER_MID_T_A4_64_CFG == 5
        return a4<19968, Nvfp4A4_64x64x256_2x4_S4_M1, true, FusedSwiglu>(x, w, out, scratch, stream);
#else
        return a4<19968, Nvfp4A4_64x64x512_2x4_S2_M1, true, FusedSwiglu>(x, w, out, scratch, stream);
#endif
    }
    if (x.ne[1] <= 128) {
#if NINFER_MID_T_A4_128_CFG == 1
        return a4<19968, Nvfp4A4_128x32x256_4x2_S4_M1, true, FusedSwiglu>(x, w, out, scratch, stream);
#elif NINFER_MID_T_A4_128_CFG == 2
        return a4<19968, Nvfp4A4_64x32x512_2x4_S3_M1, true, FusedSwiglu>(x, w, out, scratch, stream);
#elif NINFER_MID_T_A4_128_CFG == 4
        return a4<19968, Nvfp4A4_128x128x256_4x2_S2_M1, true, FusedSwiglu>(x, w, out, scratch, stream);
#else
        return a4<19968, Nvfp4A4_128x64x256_4x2_S3_M1, true, FusedSwiglu>(x, w, out, scratch, stream);
#endif
    }
    return a4_tma<19968, Nvfp4ScaleLayout::Tiled128, Tma128, FusedSwiglu>(x, w, out, scratch,
                                                                          stream);
}
} // namespace

Nvfp4MulRoute select_nvfp4_mul_blackwell(int k, int tokens) {
    switch (k) {
    case 1536:
        return a16<1536>(tokens);
    case 4096:
        return a16<4096>(tokens);
    case 6656:
        return a16<6656>(tokens);
    case 19968:
        return a16<19968>(tokens);
    case 33280:
        return a16<33280>(tokens);
    default:
        throw std::invalid_argument("NVFP4_MUL linear: unsupported input width");
    }
}

std::size_t nvfp4_w4a8_workspace_capacity_bytes_host(int tokens, int k) {
    return nvfp4_w4a8_workspace_capacity_bytes(tokens, k);
}

void nvfp4_mul_w4a8(const Tensor& x, const Weight& w, Tensor& out, MemoryArena& workspace,
                    cudaStream_t stream) {
    auto scope         = workspace.scope();
    const auto backing = workspace.alloc_bytes(nvfp4_w4a8_workspace_capacity_bytes(x.ne[1], w.k), 256);
    MemoryArena local(backing);
    auto scratch = allocate_nvfp4_w4a8_workspace(local, x.ne[1], w.k);
    if (w.k == 6656)
        return launch_nvfp4_mul_w4a8_tma_default<6656>(x, w, out, scratch, stream);
    if (w.k == 4096)
        return launch_nvfp4_mul_w4a8_tma_default<4096>(x, w, out, scratch, stream);
    throw std::invalid_argument("NVFP4_MUL W4A8: unsupported input width");
}

void nvfp4_mul_a4(const Tensor& x, const Weight& w, Tensor& out, Nvfp4A4Workspace scratch,
                  cudaStream_t stream) {
    using Tma128 = Nvfp4A4TmaMmaSchedule<128, 4, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;
    using Tma256 = Nvfp4A4TmaMmaSchedule<256, 3, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;
    if (w.k == 6656) {
        if (x.ne[1] <= 16) {
#if NINFER_DECODE_A4_16_CFG == 1
            return a4<6656, Nvfp4A4_16x32x512_1x4_S3_M2, true>(x, w, out, scratch, stream);
#elif NINFER_DECODE_A4_16_CFG == 2
            return a4<6656, Nvfp4A4_16x64x512_1x8_S4_M1, true>(x, w, out, scratch, stream);
#elif NINFER_DECODE_A4_16_CFG == 3
            return a4<6656, Nvfp4A4_16x64x512_1x8_S3_M1_CA, true>(x, w, out, scratch, stream);
#elif NINFER_DECODE_A4_16_CFG == 4
            if (x.ne[1] <= 8)
                return a4_t8<6656, Nvfp4A4T8_32x8x512_W2_S4_M2, true>(x, w, out, scratch, stream);
            return a4<6656, Nvfp4A4_16x64x512_1x8_S3_M1, true>(x, w, out, scratch, stream);
#elif NINFER_DECODE_A4_16_CFG == 5
            if (x.ne[1] <= 8)
                return a4_t8<6656, Nvfp4A4T8_64x8x512_W4_S4_M1, true>(x, w, out, scratch, stream);
            return a4<6656, Nvfp4A4_16x64x512_1x8_S3_M1, true>(x, w, out, scratch, stream);
#else
            return a4<6656, Nvfp4A4_16x64x512_1x8_S3_M1, true>(x, w, out, scratch, stream);
#endif
        }
        if (x.ne[1] <= 32) {
#if NINFER_MID_T_A4_32_CFG == 1
            return a4<6656, Nvfp4A4_32x32x256_2x2_S3_M2, true>(x, w, out, scratch, stream);
#else
            return a4<6656, Nvfp4A4_32x64x512_2x4_S3_M1, true>(x, w, out, scratch, stream);
#endif
        }
        if (x.ne[1] <= 64) {
#if NINFER_MID_T_A4_64_CFG == 1
            return a4<6656, Nvfp4A4_64x32x512_4x2_S3_M1, true>(x, w, out, scratch, stream);
#elif NINFER_MID_T_A4_64_CFG == 2
            return a4<6656, Nvfp4A4_64x32x512_2x2_S3_M1, true>(x, w, out, scratch, stream);
#elif NINFER_MID_T_A4_64_CFG == 3
            return a4<6656, Nvfp4A4_64x32x256_2x2_S3_M2, true>(x, w, out, scratch, stream);
#elif NINFER_MID_T_A4_64_CFG == 4
            return a4<6656, Nvfp4A4_64x64x512_2x4_S2_M1, true>(x, w, out, scratch, stream);
#elif NINFER_MID_T_A4_64_CFG == 5
            return a4<6656, Nvfp4A4_64x64x256_2x4_S4_M1, true>(x, w, out, scratch, stream);
#else
            return a4<6656, Nvfp4A4_64x32x512_2x4_S3_M1, true>(x, w, out, scratch, stream);
#endif
        }
        if (x.ne[1] <= 128) {
#if NINFER_MID_T_A4_128_CFG == 1
            return a4<6656, Nvfp4A4_128x32x256_4x2_S4_M1, true>(x, w, out, scratch, stream);
#elif NINFER_MID_T_A4_128_CFG == 2
            return a4<6656, Nvfp4A4_64x32x512_2x4_S3_M1, true>(x, w, out, scratch, stream);
#elif NINFER_MID_T_A4_128_CFG == 3
            return a4<6656, Nvfp4A4_128x64x256_4x2_S3_M1, true>(x, w, out, scratch, stream);
#else
            return a4<6656, Nvfp4A4_128x128x256_4x2_S2_M1, true>(x, w, out, scratch, stream);
#endif
        }
        if (x.ne[1] <= 512)
            return a4_tma<6656, Nvfp4ScaleLayout::Tiled128, Tma128>(x, w, out, scratch, stream);
        return a4_tma<6656, Nvfp4ScaleLayout::Tiled256, Tma256>(x, w, out, scratch, stream);
    }
    if (w.k == 19968) return dispatch_k19968_a4<false>(x, w, out, scratch, stream);
    throw std::invalid_argument("NVFP4_MUL A4: unsupported input width");
}

void nvfp4_mul_packed_swiglu_a4(const Tensor& gate_up, const Weight& w, Tensor& out,
                                Nvfp4A4Workspace scratch, cudaStream_t stream) {
    if (w.k == 19968 && w.n == 6656)
        return dispatch_k19968_a4<true>(gate_up, w, out, scratch, stream);
    throw std::invalid_argument("NVFP4_MUL packed_swiglu A4: unsupported geometry");
}

// Fused gate_up + SwiGLU + NVFP4 A4 quantize -> down (zero BF16 intermediate!).
// Requires:
//   - x: BF16 [6656, T], T > 128, contiguous, 16-byte aligned
//   - w_gate_up: NVFP4_MUL [39936, 6656], w_down: NVFP4_MUL [6656, 19968]
//   - gate_up_scratch: sized for (T, 6656), down_scratch: sized for (T, 19968), DISJOINT
//   - Build TU in ninfer_ops_non_rdc (-rdc=false) so Tma256 P128 emits USETMAXREG (0 spills).
void nvfp4_mul_gate_up_swiglu_down_a4(const Tensor& x, const Weight& w_gate_up,
                                      const Weight& w_down, Tensor& out,
                                      Nvfp4A4Workspace gate_up_scratch,
                                      Nvfp4A4Workspace down_scratch, cudaStream_t stream) {
    constexpr int kGateUpK = 6656;
    constexpr int kDownK   = 19968;
    constexpr int kDownN   = 6656;
    constexpr int kThreads = 256;
    if (w_gate_up.k != kGateUpK || w_gate_up.n != 2 * kDownK || w_down.k != kDownK ||
        w_down.n != kDownN || x.ne[1] <= 128)
        throw std::invalid_argument("NVFP4_MUL gate_up_swiglu_down A4: unsupported geometry");

    auto run_pair = [&]<class GateUpTma, class DownTma>() {
        constexpr auto kGateUpLayout = GateUpTma::kScaleLayout;
        constexpr auto kDownLayout   = DownTma::kScaleLayout;

        const int gu_written = nvfp4_a4_padded_tokens(x.ne[1], kGateUpLayout);
        if (gate_up_scratch.scale_bytes < static_cast<std::size_t>(gu_written) * (kGateUpK / 16))
            throw std::invalid_argument(
                "NVFP4_MUL gate_up_swiglu_down A4: gate_up scale workspace too small");

        const int gu_tasks = gu_written * (kGateUpK / 16);
        nvfp4_a4_quantize_kernel<Nvfp4ActivationGeometry<kGateUpK>, kThreads, kGateUpLayout,
                                 __nv_bfloat16, false, true>
            <<<(gu_tasks + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), gate_up_scratch.codes,
                gate_up_scratch.scales, x.ne[1], gu_written, w_gate_up.input_scale);
        CUDA_CHECK(cudaGetLastError());

        const Nvfp4A4Operands gu_ops{gate_up_scratch.codes,
                                     gate_up_scratch.scales,
                                     static_cast<const uint8_t*>(w_gate_up.qdata),
                                     static_cast<const uint8_t*>(w_gate_up.scales),
                                     w_gate_up.n,
                                     w_gate_up.k,
                                     x.ne[1],
                                     w_gate_up.input_scale * w_gate_up.weight_scale,
                                     kGateUpLayout};
        launch_nvfp4_mul_gate_up_swiglu_quantize_tma<GateUpTma, kGateUpK, kDownK, kDownLayout>(
            gu_ops, down_scratch, w_down.input_scale, stream);

        const Nvfp4A4Operands down_ops{down_scratch.codes,
                                       down_scratch.scales,
                                       static_cast<const uint8_t*>(w_down.qdata),
                                       static_cast<const uint8_t*>(w_down.scales),
                                       w_down.n,
                                       w_down.k,
                                       x.ne[1],
                                       w_down.input_scale * w_down.weight_scale,
                                       kDownLayout};
        launch_nvfp4_a4_tma_mma<Nvfp4ScheduleInstance<DownTma, kDownK>>(
            down_ops, LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w_down.n},
            LinearIdentityEpilogue{}, stream);
    };
    const int tokens = x.ne[1];
    if (tokens <= 384) {
        run_pair.template operator()<MuseTma256_S3_P128_L256, MuseTma128_S5_P32_L128>();
    } else if (tokens <= 768) {
        run_pair.template operator()<MuseTma256_S3_P128_L128, MuseTma256_S3_P128_L128>();
    } else if (tokens <= 1536) {
        run_pair.template operator()<MuseTma256_S2_P128_L128, MuseTma128_S4_P32_L128>();
    } else if (tokens <= 3072) {
        run_pair.template operator()<MuseTma256_S3_P128_L128, MuseTma128_S4_P32_L256>();
    } else {
        run_pair.template operator()<MuseTma256_S3_P128_L256, MuseTma256_S3_P128_L256>();
    }
}
} // namespace ninfer::ops::detail
