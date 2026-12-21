#pragma once

#include "ops/linear/kernels/nvfp4/nvfp4_a16_tma.cuh"
#include "ops/linear/projection/nvfp4_mul/dispatch.h"

namespace ninfer::ops::detail {

template <class Schedule>
void nvfp4_mul_linear_a16_tma(const Tensor& x, const Weight& weight, Tensor& out,
                              cudaStream_t stream) {
    launch_nvfp4_a16_tma<Schedule>(
        nvfp4_mul_a16_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, LinearIdentityEpilogue{},
        stream);
}

// ---------------------------------------------------------------------------
// Candidate Blackwell sm_120a A16 TMA schedules for qkvg (8704x6656) &
// attn_out (6656x4096) benchmarking. Every schedule preserves exact K-order
// accumulation and bit-exact BF16 parity with nvfp4_a16_mma_kernel.
// ---------------------------------------------------------------------------

// 128x128, BK=64, 8+1 warps (4x2 -> MT=2, NT=8, 64 accs), 4 stages (84 KB), PingPong
using Nvfp4A16Tma_128x128_K64_S4_G8 =
    Nvfp4A16TmaSchedule<128, 128, 64, 32, 64, 4, 1, Nvfp4A16TmaRaster::GroupedRows, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt>;

using Nvfp4A16Tma_128x128_K64_S4_TF =
    Nvfp4A16TmaSchedule<128, 128, 64, 32, 64, 4, 1, Nvfp4A16TmaRaster::TokenFast, 0, 32,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt>;

using Nvfp4A16Tma_128x128_K64_S4_L2_G8 =
    Nvfp4A16TmaSchedule<128, 128, 64, 32, 64, 4, 1, Nvfp4A16TmaRaster::GroupedRows, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

// 128x128, BK=128 (SWIZZLE_64B zero bank conflict on codes!), 8+1 warps, 2 stages (84 KB)
using Nvfp4A16Tma_128x128_K128_S2_G8 =
    Nvfp4A16TmaSchedule<128, 128, 128, 32, 64, 2, 1, Nvfp4A16TmaRaster::GroupedRows, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt>;

// 128x256, BK=64, 8+1 warps (4x2 -> MT=2, NT=16, 128 accs, 1/16 A-decode/MMA), 2 stages (75 KB), StreamB
using Nvfp4A16Tma_128x256_K64_S2_SB_G8 =
    Nvfp4A16TmaSchedule<128, 256, 64, 32, 128, 2, 1, Nvfp4A16TmaRaster::GroupedRows, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::StreamB, Nvfp4A16TmaDecode::NativeCvt>;

using Nvfp4A16Tma_128x256_K64_S2_SB_TF =
    Nvfp4A16TmaSchedule<128, 256, 64, 32, 128, 2, 1, Nvfp4A16TmaRaster::TokenFast, 0, 32,
                        Nvfp4A16TmaFragmentPipeline::StreamB, Nvfp4A16TmaDecode::NativeCvt>;

using Nvfp4A16Tma_128x256_K64_S2_SB_L2_G8 =
    Nvfp4A16TmaSchedule<128, 256, 64, 32, 128, 2, 1, Nvfp4A16TmaRaster::GroupedRows, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::StreamB, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

// 128x256, BK=64, 8+4 warps (setmaxnreg dec 40 / inc 232), StreamB, 2 stages
using Nvfp4A16Tma_128x256_K64_S2_P128_SB_G8 =
    Nvfp4A16TmaSchedule<128, 256, 64, 32, 128, 2, 1, Nvfp4A16TmaRaster::GroupedRows, 8, 128,
                        Nvfp4A16TmaFragmentPipeline::StreamB, Nvfp4A16TmaDecode::NativeCvt>;

// 128x128, BK=64, 4+1 warps (4x1 -> MT=2, NT=16, 1/16 A-decode/MMA), StreamB, 4 stages
using Nvfp4A16Tma_128x128_K64_S4_W4_SB_G8 =
    Nvfp4A16TmaSchedule<128, 128, 64, 32, 128, 4, 1, Nvfp4A16TmaRaster::GroupedRows, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::StreamB, Nvfp4A16TmaDecode::NativeCvt>;

// 64x256, BK=64, 8+1 warps (2x4 -> MT=2, NT=8, 64 accs), 2 stages (71 KB), PingPong
using Nvfp4A16Tma_64x256_K64_S2_G8 =
    Nvfp4A16TmaSchedule<64, 256, 64, 32, 64, 2, 1, Nvfp4A16TmaRaster::GroupedRows, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt>;

// 64x128, BK=64, 4+1 warps (2x2 -> MT=2, NT=8, 64 accs), 2 stages (38 KB -> 2 CTAs/SM!)
using Nvfp4A16Tma_64x128_K64_S2_M2_G8 =
    Nvfp4A16TmaSchedule<64, 128, 64, 32, 64, 2, 2, Nvfp4A16TmaRaster::GroupedRows, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt>;

// Decode A/B variant: Lop3Mul vs NativeCvt on the 128x256 StreamB schedule.
using Nvfp4A16Tma_128x256_K64_S2_SB_Lop3_G8 =
    Nvfp4A16TmaSchedule<128, 256, 64, 32, 128, 2, 1, Nvfp4A16TmaRaster::GroupedRows, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::StreamB, Nvfp4A16TmaDecode::Lop3Mul>;

// ---------------------------------------------------------------------------
// Round-2 tuning candidates (building on #289 winners: P128 & L2_128B!)
// ---------------------------------------------------------------------------
using Nvfp4A16Tma_128x256_K64_S2_P128_SB_L2_G8 =
    Nvfp4A16TmaSchedule<128, 256, 64, 32, 128, 2, 1, Nvfp4A16TmaRaster::GroupedRows, 8, 128,
                        Nvfp4A16TmaFragmentPipeline::StreamB, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

using Nvfp4A16Tma_128x256_K64_S2_P128_SB_L2_TF =
    Nvfp4A16TmaSchedule<128, 256, 64, 32, 128, 2, 1, Nvfp4A16TmaRaster::TokenFast, 0, 128,
                        Nvfp4A16TmaFragmentPipeline::StreamB, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

using Nvfp4A16Tma_128x256_K64_S2_P128_SB_L2_G4 =
    Nvfp4A16TmaSchedule<128, 256, 64, 32, 128, 2, 1, Nvfp4A16TmaRaster::GroupedRows, 4, 128,
                        Nvfp4A16TmaFragmentPipeline::StreamB, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

using Nvfp4A16Tma_128x256_K64_S2_P128_B8_L2_G8 =
    Nvfp4A16TmaSchedule<128, 256, 64, 32, 128, 2, 1, Nvfp4A16TmaRaster::GroupedRows, 8, 128,
                        Nvfp4A16TmaFragmentPipeline::StreamB, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, 8>;

using Nvfp4A16Tma_128x256_K64_S2_P128_PA_L2_G8 =
    Nvfp4A16TmaSchedule<128, 256, 64, 32, 128, 2, 1, Nvfp4A16TmaRaster::GroupedRows, 8, 128,
                        Nvfp4A16TmaFragmentPipeline::PingPongA, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

using Nvfp4A16Tma_128x256_K64_S2_P128_PP_L2_G8 =
    Nvfp4A16TmaSchedule<128, 256, 64, 32, 128, 2, 1, Nvfp4A16TmaRaster::GroupedRows, 8, 128,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

using Nvfp4A16Tma_128x128_K64_S4_P128_L2_G8 =
    Nvfp4A16TmaSchedule<128, 128, 64, 32, 64, 4, 1, Nvfp4A16TmaRaster::GroupedRows, 8, 128,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

using Nvfp4A16Tma_64x128_K64_S2_M2_L2_G8 =
    Nvfp4A16TmaSchedule<64, 128, 64, 32, 64, 2, 2, Nvfp4A16TmaRaster::GroupedRows, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

using Nvfp4A16Tma_128x256_K64_S2_P128_SB_L256_G8 =
    Nvfp4A16TmaSchedule<128, 256, 64, 32, 128, 2, 1, Nvfp4A16TmaRaster::GroupedRows, 8, 128,
                        Nvfp4A16TmaFragmentPipeline::StreamB, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_256B>;

// Measured cold-L2 winners from #289 (qkvg K=6656 & attn_out K=4096, tokens > 128).
// Extended to K in {1536, 19968, 33280} for dfl_down, dfl_feat, and small projections.
template <int K>
Nvfp4MulRoute select_nvfp4_mul_a16_tma(int tokens) {
    static_assert(K == 1536 || K == 4096 || K == 6656 || K == 19968 || K == 33280,
                  "select_nvfp4_mul_a16_tma is specialized for Blackwell K widths");
    if constexpr (K == 6656) {
        if (tokens <= 256)
            return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_128x128_K64_S4_L2_G8, K>>, true};
        if (tokens <= 512)
            return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_128x256_K64_S2_SB_L2_G8, K>>, true};
        if (tokens <= 1024)
            return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_128x128_K64_S4_L2_G8, K>>, true};
        return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_128x256_K64_S2_P128_SB_G8, K>>, true};
    } else if constexpr (K == 4096) {
        if (tokens <= 256)
            return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_128x128_K64_S4_G8, K>>, true};
        if (tokens <= 512)
            return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_128x256_K64_S2_P128_SB_G8, K>>, true};
        if (tokens <= 1024)
            return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_64x128_K64_S2_M2_G8, K>>, true};
        if (tokens <= 2048)
            return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_128x128_K64_S4_L2_G8, K>>, true};
        return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_128x128_K64_S4_G8, K>>, true};
    } else {
        // K in {1536, 19968, 33280}: reuse the K=6656/4096 Phase-4 winners (N=6656 on
        // dfl_down/dfl_feat favors 64x128 M=2 at T<=384 for 208-312 CTAs, then 128x256 P128).
        if (tokens <= 384)
            return {nvfp4_mul_linear_a16_tma<
                        Nvfp4ScheduleInstance<Nvfp4A16Tma_64x128_K64_S2_M2_L2_G8, K>>,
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
}

} // namespace ninfer::ops::detail
