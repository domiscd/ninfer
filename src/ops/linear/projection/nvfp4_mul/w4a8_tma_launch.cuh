#pragma once

#include "ops/linear/kernels/nvfp4/nvfp4_w4a8_tma.cuh"
#include "ops/linear/projection/nvfp4_mul/dispatch.h"

namespace ninfer::ops::detail {

// Full dynamic W4A8 path: quantize BF16 activations -> MXFP8, then run TMA FP8 MMA GEMM.
template <class Schedule>
void nvfp4_mul_linear_w4a8_tma(const Tensor& x, const Weight& weight, Tensor& out,
                               Nvfp4W4A8Workspace scratch, cudaStream_t stream) {
    launch_nvfp4_w4a8_quantize(static_cast<const __nv_bfloat16*>(x.data), weight.k, x.ne[1],
                               scratch, stream);
    launch_nvfp4_w4a8_tma<Schedule>(
        nvfp4_mul_w4a8_operands(weight, scratch, x.ne[1]),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, LinearIdentityEpilogue{},
        stream);
}

// GEMM-only entry point for pre-quantized MXFP8 activations (useful for isolating quantize vs
// Tensor Core GEMM throughput, or reusing one quantized activation across projections).
template <class Schedule>
void nvfp4_mul_linear_w4a8_tma_prequant(Nvfp4W4A8Workspace x_mxfp8, const Weight& weight,
                                        Tensor& out, int tokens, cudaStream_t stream) {
    launch_nvfp4_w4a8_tma<Schedule>(
        nvfp4_mul_w4a8_operands(weight, x_mxfp8, tokens),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, LinearIdentityEpilogue{},
        stream);
}

// ---------------------------------------------------------------------------
// Candidate Blackwell sm_120a W4A8 TMA schedules for qkvg (8704x6656) and
// attn_out (6656x4096) at T in {512, 1024, 2048, 4096}.
// Compile in a -rdc=false TU (ninfer_ops_non_rdc) so P128 emits USETMAXREG.
// ---------------------------------------------------------------------------

// 128x128x128, 8+4 warps (P128), 3 stages (~79 KiB), PingPong, NativeF16 / LutPrmt
using Nvfp4W4A8Tma_128x128_K128_S3_P128_F16_G8 =
    Nvfp4W4A8TmaSchedule<128, 128, 128, 32, 64, 3, 1, Nvfp4W4A8TmaRaster::GroupedRows, 8, 128,
                         Nvfp4W4A8TmaFragmentPipeline::PingPong, Nvfp4W4A8Decode::NativeF16,
                         CU_TENSOR_MAP_L2_PROMOTION_NONE>;

using Nvfp4W4A8Tma_128x128_K128_S3_P128_F16_L2_G8 =
    Nvfp4W4A8TmaSchedule<128, 128, 128, 32, 64, 3, 1, Nvfp4W4A8TmaRaster::GroupedRows, 8, 128,
                         Nvfp4W4A8TmaFragmentPipeline::PingPong, Nvfp4W4A8Decode::NativeF16,
                         CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

using Nvfp4W4A8Tma_128x128_K128_S3_P128_F16_L2_TF =
    Nvfp4W4A8TmaSchedule<128, 128, 128, 32, 64, 3, 1, Nvfp4W4A8TmaRaster::TokenFast, 0, 128,
                         Nvfp4W4A8TmaFragmentPipeline::PingPong, Nvfp4W4A8Decode::NativeF16,
                         CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

using Nvfp4W4A8Tma_128x128_K128_S3_P128_LUT_L2_G8 =
    Nvfp4W4A8TmaSchedule<128, 128, 128, 32, 64, 3, 1, Nvfp4W4A8TmaRaster::GroupedRows, 8, 128,
                         Nvfp4W4A8TmaFragmentPipeline::PingPong, Nvfp4W4A8Decode::LutPrmt,
                         CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

// 128x128x128, 8+1 warps (P32), 3 stages (~79 KiB), PingPong
using Nvfp4W4A8Tma_128x128_K128_S3_P32_F16_L2_G8 =
    Nvfp4W4A8TmaSchedule<128, 128, 128, 32, 64, 3, 1, Nvfp4W4A8TmaRaster::GroupedRows, 8, 32,
                         Nvfp4W4A8TmaFragmentPipeline::PingPong, Nvfp4W4A8Decode::NativeF16,
                         CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

// 128x256x128, 8+4 warps (P128), 2 stages (~90 KiB), StreamB / PingPongA, NativeF16 / LutPrmt
using Nvfp4W4A8Tma_128x256_K128_S2_P128_SB_F16_G8 =
    Nvfp4W4A8TmaSchedule<128, 256, 128, 32, 128, 2, 1, Nvfp4W4A8TmaRaster::GroupedRows, 8, 128,
                         Nvfp4W4A8TmaFragmentPipeline::StreamB, Nvfp4W4A8Decode::NativeF16,
                         CU_TENSOR_MAP_L2_PROMOTION_NONE>;

using Nvfp4W4A8Tma_128x256_K128_S2_P128_SB_F16_L2_G8 =
    Nvfp4W4A8TmaSchedule<128, 256, 128, 32, 128, 2, 1, Nvfp4W4A8TmaRaster::GroupedRows, 8, 128,
                         Nvfp4W4A8TmaFragmentPipeline::StreamB, Nvfp4W4A8Decode::NativeF16,
                         CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

using Nvfp4W4A8Tma_128x256_K128_S2_P128_SB_F16_L2_TF =
    Nvfp4W4A8TmaSchedule<128, 256, 128, 32, 128, 2, 1, Nvfp4W4A8TmaRaster::TokenFast, 0, 128,
                         Nvfp4W4A8TmaFragmentPipeline::StreamB, Nvfp4W4A8Decode::NativeF16,
                         CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

using Nvfp4W4A8Tma_128x256_K128_S2_P128_SB_LUT_L2_G8 =
    Nvfp4W4A8TmaSchedule<128, 256, 128, 32, 128, 2, 1, Nvfp4W4A8TmaRaster::GroupedRows, 8, 128,
                         Nvfp4W4A8TmaFragmentPipeline::StreamB, Nvfp4W4A8Decode::LutPrmt,
                         CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

using Nvfp4W4A8Tma_128x256_K128_S2_P128_PA_F16_L2_G8 =
    Nvfp4W4A8TmaSchedule<128, 256, 128, 32, 128, 2, 1, Nvfp4W4A8TmaRaster::GroupedRows, 8, 128,
                         Nvfp4W4A8TmaFragmentPipeline::PingPongA, Nvfp4W4A8Decode::NativeF16,
                         CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

using Nvfp4W4A8Tma_128x256_K128_S2_P128_B8_F16_L2_G8 =
    Nvfp4W4A8TmaSchedule<128, 256, 128, 32, 128, 2, 1, Nvfp4W4A8TmaRaster::GroupedRows, 8, 128,
                         Nvfp4W4A8TmaFragmentPipeline::StreamB, Nvfp4W4A8Decode::NativeF16,
                         CU_TENSOR_MAP_L2_PROMOTION_L2_128B, 8>;

// 128x256x64, 8+4 warps (P128), 4 stages (~90 KiB), StreamB, NativeF16
using Nvfp4W4A8Tma_128x256_K64_S4_P128_SB_F16_L2_G8 =
    Nvfp4W4A8TmaSchedule<128, 256, 64, 32, 128, 4, 1, Nvfp4W4A8TmaRaster::GroupedRows, 8, 128,
                         Nvfp4W4A8TmaFragmentPipeline::StreamB, Nvfp4W4A8Decode::NativeF16,
                         CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

// 128x128x64, 8+4 warps (P128), 4 stages (~55 KiB) and 6 stages (~81 KiB), PingPong
using Nvfp4W4A8Tma_128x128_K64_S4_P128_F16_L2_G8 =
    Nvfp4W4A8TmaSchedule<128, 128, 64, 32, 64, 4, 1, Nvfp4W4A8TmaRaster::GroupedRows, 8, 128,
                         Nvfp4W4A8TmaFragmentPipeline::PingPong, Nvfp4W4A8Decode::NativeF16,
                         CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

using Nvfp4W4A8Tma_128x128_K64_S6_P128_F16_L2_G8 =
    Nvfp4W4A8TmaSchedule<128, 128, 64, 32, 64, 6, 1, Nvfp4W4A8TmaRaster::GroupedRows, 8, 128,
                         Nvfp4W4A8TmaFragmentPipeline::PingPong, Nvfp4W4A8Decode::NativeF16,
                         CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

// 64x256x128, 8+4 warps (P128), 2 stages (~82 KiB), PingPong (good wave fill at T=512!)
using Nvfp4W4A8Tma_64x256_K128_S2_P128_F16_L2_G8 =
    Nvfp4W4A8TmaSchedule<64, 256, 128, 32, 64, 2, 1, Nvfp4W4A8TmaRaster::GroupedRows, 8, 128,
                         Nvfp4W4A8TmaFragmentPipeline::PingPong, Nvfp4W4A8Decode::NativeF16,
                         CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

// 64x128x128, 4+1 warps (P32), 2 stages (~46 KiB -> 2 CTAs/SM!), PingPong
using Nvfp4W4A8Tma_64x128_K128_S2_M2_F16_L2_G8 =
    Nvfp4W4A8TmaSchedule<64, 128, 128, 32, 64, 2, 2, Nvfp4W4A8TmaRaster::GroupedRows, 8, 32,
                         Nvfp4W4A8TmaFragmentPipeline::PingPong, Nvfp4W4A8Decode::NativeF16,
                         CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

// Measured cold-L2 winners on RTX PRO 6000 Blackwell (full quantize + GEMM vs A16_TMA_default):
//   qkvg (8704x6656):
//     T=512:  128x256_K128_S2_P128_PA_F16_L2_G8  = 100.3 us (591.4 TF/s, +67.4%, pq=615.7)
//     T=1024: 128x128_K128_S3_P128_F16_L2_G8     = 186.6 us (635.9 TF/s, +39.3%, pq=647.9)
//     T=2048: 128x256_K128_S2_P128_PA_F16_L2_G8  = 316.1 us (750.6 TF/s, +54.2%, pq=765.4)
//     T=4096: 128x256_K128_S2_P128_SB_F16_G8     = 651.2 us (728.8 TF/s, +52.6%, pq=778.8)
//   attn_out (6656x4096):
//     T=512:  128x256_K128_S2_P128_PA_F16_L2_G8  =  65.5 us (426.2 TF/s, +56.4%, pq=453.7)
//     T=1024:  64x128_K128_S2_M2_F16_L2_G8       = 116.2 us (480.6 TF/s, +67.5%, pq=507.4)
//     T=2048:  64x128_K128_S2_M2_F16_L2_G8       = 195.4 us (571.6 TF/s, +43.2%, pq=587.6)
//     T=4096: 128x256_K128_S2_P128_PA_F16_L2_G8  = 330.3 us (676.2 TF/s, +49.5%, pq=689.2)
// Only enable by default after 4-record KL qualification passes.
template <int K>
void launch_nvfp4_mul_w4a8_tma_default(const Tensor& x, const Weight& w, Tensor& out,
                                       Nvfp4W4A8Workspace scratch, cudaStream_t stream) {
    static_assert(K == 4096 || K == 6656,
                  "launch_nvfp4_mul_w4a8_tma_default is specialized for K in {4096, 6656}");
    const int tokens = x.ne[1];
    if constexpr (K == 6656) {
        if (tokens <= 768) {
            nvfp4_mul_linear_w4a8_tma<
                Nvfp4ScheduleInstance<Nvfp4W4A8Tma_128x256_K128_S2_P128_PA_F16_L2_G8, K>>(
                x, w, out, scratch, stream);
        } else if (tokens <= 1536) {
            nvfp4_mul_linear_w4a8_tma<
                Nvfp4ScheduleInstance<Nvfp4W4A8Tma_128x128_K128_S3_P128_F16_L2_G8, K>>(
                x, w, out, scratch, stream);
        } else if (tokens <= 3072) {
            nvfp4_mul_linear_w4a8_tma<
                Nvfp4ScheduleInstance<Nvfp4W4A8Tma_128x256_K128_S2_P128_PA_F16_L2_G8, K>>(
                x, w, out, scratch, stream);
        } else {
            nvfp4_mul_linear_w4a8_tma<
                Nvfp4ScheduleInstance<Nvfp4W4A8Tma_128x256_K128_S2_P128_SB_F16_G8, K>>(
                x, w, out, scratch, stream);
        }
    } else {
        if (tokens <= 768) {
            nvfp4_mul_linear_w4a8_tma<
                Nvfp4ScheduleInstance<Nvfp4W4A8Tma_128x256_K128_S2_P128_PA_F16_L2_G8, K>>(
                x, w, out, scratch, stream);
        } else if (tokens <= 3072) {
            nvfp4_mul_linear_w4a8_tma<
                Nvfp4ScheduleInstance<Nvfp4W4A8Tma_64x128_K128_S2_M2_F16_L2_G8, K>>(
                x, w, out, scratch, stream);
        } else {
            nvfp4_mul_linear_w4a8_tma<
                Nvfp4ScheduleInstance<Nvfp4W4A8Tma_128x256_K128_S2_P128_PA_F16_L2_G8, K>>(
                x, w, out, scratch, stream);
        }
    }
}

} // namespace ninfer::ops::detail
