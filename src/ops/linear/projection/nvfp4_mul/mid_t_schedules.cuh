#pragma once

#include "core/pdl.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/host/launch.h"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_a16_tma.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_a4_mma.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_a4_quantize.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_operands.h"
#include "ops/linear/kernels/nvfp4/nvfp4_schedule.cuh"
#include "ops/linear/projection/nvfp4_mul/a16_tma_launch.cuh"
#include "ops/linear/projection/nvfp4_mul/dispatch.h"
#include "ops/linear/projection/nvfp4_mul/launch.cuh"

// Mid-T (T in [17..128]) & T<=16 decode candidate schedules for RTX PRO 6000 Blackwell (sm_120a).
// All TMA and A4 schedules preserve exact ascending K-order reduction (bit-exact with baseline).
// Sliced-K candidate for T=17..32 uses pairwise warp reduction (benchmark/parity-check separately).
//
// Compile-time sweep selectors (default 0 = measured cold-L2 bit-exact winners from #313):
//   NINFER_MID_T_A16_32_CFG  : 0=64x32_K128_S3_M2_L2 (winner), 1=32x32_K64_S4_M4,
//                              2=32x32_K128_S2_M4, 3=64x32_K64_S4_M3, 4=64x32_K128_S3_M2,
//                              5=SlicedK_W4_T32_S2_Vec (rejected), 6=Medium(cp.async)
//   NINFER_MID_T_A16_64_CFG  : 0=64x64_K64_S4_M2_L2 (winner), 1=32x64_K64_S4_M2,
//                              2=64x64_K64_S4_M2_L2, 3=32x64_K128_S2_M2_L2,
//                              4=64x64_K128_S2_M2_L2, 5=32x64_K128_S4_M1_L2
//   NINFER_MID_T_A16_128_CFG : 0=winner (K in {4096,6656} & N<=8704: 64x128_K64_S4_P128_L2;
//                              else large N / K=33280: 64x128_K64_S2_M2_L2_G8),
//                              1=32x128_K64_S2_M2_L2, 2=32x128_K64_S4_P128_L2,
//                              3=64x128_K64_S4_P128_L2, 4=32x64_K64_S4_M2_L2
//   NINFER_MID_T_A4_32_CFG   : 0=winner (gu:32x64x512, down:32x64x512_2x4_S3_M1, PDL),
//                              1=32x32x256_2x2_S3_M2 (PDL)
//   NINFER_MID_T_A4_64_CFG   : 0=winner (gu:64x32x512_2x4_S3_M1, down:64x64x512_2x4_S2_M1, PDL),
//                              1=64x32x512_4x2_S3_M1, 2=64x32x512_2x2_S3_M1,
//                              3=64x32x256_2x2_S3_M2, 4=64x64x512_2x4_S2_M1, 5=64x64x256_2x4_S4_M1
//   NINFER_MID_T_A4_128_CFG  : 0=winner (gu:128x128x256_4x2_S2_M1, down:128x64x256_4x2_S3_M1, PDL),
//                              1=128x32x256_4x2_S4_M1, 2=64x32x512_2x4_S3_M1,
//                              3=128x64x256_4x2_S3_M1, 4=128x128x256_4x2_S2_M1
//   NINFER_DECODE_A4_16_CFG  : 0=baseline (winner; down:16x32x512_1x4_S3_M2, gu:16x64x512_1x8_S3_M1),
//                              1=gu:16x32x512_1x4_S3_M2 / down:16x16x512_1x2_S4_M2,
//                              2=gu:16x64x512_1x8_S4_M1 / down:16x32x512_1x4_S4_M1,
//                              3=Cache::ca weights (down:16x32x512_S3_M2, gu:16x64x512_S3_M1),
//                              4=T8 transposed 32x8x512_S4_M2 (PDL, zero wasted half-tile at T<=8),
//                              5=T8 transposed 64x8x512_S4_M1 (PDL, zero wasted half-tile at T<=8)

#ifndef NINFER_MID_T_A16_32_CFG
#define NINFER_MID_T_A16_32_CFG 0
#endif
#ifndef NINFER_MID_T_A16_64_CFG
#define NINFER_MID_T_A16_64_CFG 0
#endif
#ifndef NINFER_MID_T_A16_128_CFG
#define NINFER_MID_T_A16_128_CFG 0
#endif
#ifndef NINFER_MID_T_A4_32_CFG
#define NINFER_MID_T_A4_32_CFG 0
#endif
#ifndef NINFER_MID_T_A4_64_CFG
#define NINFER_MID_T_A4_64_CFG 0
#endif
#ifndef NINFER_MID_T_A4_128_CFG
#define NINFER_MID_T_A4_128_CFG 0
#endif
#ifndef NINFER_DECODE_A4_16_CFG
#define NINFER_DECODE_A4_16_CFG 0
#endif

namespace ninfer::ops::detail {

// ---------------------------------------------------------------------------
// A16 TMA candidate schedules for T in [17..32]
// ---------------------------------------------------------------------------
// 32x32, BK=64, 2+1 warps (2x1 -> MT=1, NT=4, 16 accs), 4 stages (22 KiB -> 4 CTAs/SM!)
// Grid: qkvg=272, attn_out=208, dfl_feat=208, dfl_qkv=192
using Nvfp4A16Tma_32x32_K64_S4_M4_L2 =
    Nvfp4A16TmaSchedule<32, 32, 64, 16, 32, 4, 4, Nvfp4A16TmaRaster::GroupedRows, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

// 32x32, BK=128 (SWIZZLE_64B codes), 2+1 warps (2x1 -> MT=1, NT=4), 2 stages (22 KiB -> 4 CTAs/SM!)
using Nvfp4A16Tma_32x32_K128_S2_M4_L2 =
    Nvfp4A16TmaSchedule<32, 32, 128, 16, 32, 2, 4, Nvfp4A16TmaRaster::GroupedRows, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

// 64x32, BK=64, 4+1 warps (4x1 -> MT=1, NT=4, 16 accs), 4 stages (26 KiB -> 3 CTAs/SM!)
// Grid: qkvg=136, attn_out=104, out_head=3158
using Nvfp4A16Tma_64x32_K64_S4_M3_L2 =
    Nvfp4A16TmaSchedule<64, 32, 64, 16, 32, 4, 3, Nvfp4A16TmaRaster::GroupedRows, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

// 64x32, BK=128, 4+1 warps (4x1 -> MT=1, NT=4), 3 stages (39 KiB -> 2 CTAs/SM!)
using Nvfp4A16Tma_64x32_K128_S3_M2_L2 =
    Nvfp4A16TmaSchedule<64, 32, 128, 16, 32, 3, 2, Nvfp4A16TmaRaster::GroupedRows, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

// Sliced-K MMA candidate for T=17..32 (non-exact K reduction order vs MMA; check oracle separately!)
using Nvfp4A16SlicedK_W4_T32_S2_M2_Vec =
    Nvfp4A16SlicedKMmaSchedule<4, 32, 2, Cache::ca, Cache::cg, Nvfp4ActivationStage::ActiveOnly, 2,
                               true>;

// ---------------------------------------------------------------------------
// A16 TMA candidate schedules for T in [33..64]
// ---------------------------------------------------------------------------
// 32x64, BK=64, 4+1 warps (2x2 -> MT=1, NT=4, 16 accs), 4 stages (38 KiB -> 2 CTAs/SM!)
// Grid: qkvg=272, attn_out=208, dfl_feat=208, dfl_qkv=192
using Nvfp4A16Tma_32x64_K64_S4_M2_L2 =
    Nvfp4A16TmaSchedule<32, 64, 64, 16, 32, 4, 2, Nvfp4A16TmaRaster::RowFast, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

using Nvfp4A16Tma_32x64_K64_S4_M2 =
    Nvfp4A16TmaSchedule<32, 64, 64, 16, 32, 4, 2, Nvfp4A16TmaRaster::RowFast, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt>;

// 64x64, BK=64, 4+1 warps (2x2 -> MT=2, NT=4, 32 accs), 4 stages (42 KiB -> 2 CTAs/SM!)
// Grid: qkvg=136 (1 wave!), attn_out=104 (1 wave!), dfl_feat=104, out_head=3158
using Nvfp4A16Tma_64x64_K64_S4_M2_L2 =
    Nvfp4A16TmaSchedule<64, 64, 64, 32, 32, 4, 2, Nvfp4A16TmaRaster::RowFast, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

// 32x64, BK=128 (SWIZZLE_64B codes), 4+1 warps (2x2 -> MT=1, NT=4), 2 stages (38 KiB -> 2 CTAs/SM!)
using Nvfp4A16Tma_32x64_K128_S2_M2_L2 =
    Nvfp4A16TmaSchedule<32, 64, 128, 16, 32, 2, 2, Nvfp4A16TmaRaster::RowFast, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

// 64x64, BK=128, 4+1 warps (2x2 -> MT=2, NT=4), 2 stages (42 KiB -> 2 CTAs/SM!)
using Nvfp4A16Tma_64x64_K128_S2_M2_L2 =
    Nvfp4A16TmaSchedule<64, 64, 128, 32, 32, 2, 2, Nvfp4A16TmaRaster::RowFast, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

// 32x64, BK=128, 4+1 warps (2x2 -> MT=1, NT=4), 4 stages (76 KiB -> 1 CTA/SM)
using Nvfp4A16Tma_32x64_K128_S4_M1_L2 =
    Nvfp4A16TmaSchedule<32, 64, 128, 16, 32, 4, 1, Nvfp4A16TmaRaster::RowFast, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

// ---------------------------------------------------------------------------
// A16 TMA candidate schedules for T in [65..128]
// ---------------------------------------------------------------------------
// 32x128, BK=64, 4+1 warps (2x2 -> MT=1, NT=8, 32 accs), 2 stages (35 KiB -> 2 CTAs/SM!)
// Grid: qkvg=272, attn_out=208, dfl_feat=208, dfl_qkv=192
using Nvfp4A16Tma_32x128_K64_S2_M2_L2 =
    Nvfp4A16TmaSchedule<32, 128, 64, 16, 64, 2, 2, Nvfp4A16TmaRaster::RowFast, 8, 32,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

// 32x128, BK=64, 8+4 warps (P128 setmaxnreg dec 40 / inc 232, 2x4 -> MT=1, NT=4), 4 stages (70 KiB)
using Nvfp4A16Tma_32x128_K64_S4_P128_L2 =
    Nvfp4A16TmaSchedule<32, 128, 64, 16, 32, 4, 1, Nvfp4A16TmaRaster::RowFast, 8, 128,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

// 64x128, BK=64, 8+4 warps (P128 setmaxnreg dec 40 / inc 232, 2x4 -> MT=2, NT=4), 4 stages (74 KiB)
using Nvfp4A16Tma_64x128_K64_S4_P128_L2 =
    Nvfp4A16TmaSchedule<64, 128, 64, 32, 32, 4, 1, Nvfp4A16TmaRaster::RowFast, 8, 128,
                        Nvfp4A16TmaFragmentPipeline::PingPong, Nvfp4A16TmaDecode::NativeCvt,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B>;

// ---------------------------------------------------------------------------
// A4 MMA candidate schedules for T in [17..32], [33..64], [65..128], and T<=16
// ---------------------------------------------------------------------------
// T=17..32
using Nvfp4A4_32x32x512_2x4_S3_M1 = Nvfp4A4MmaSchedule<32, 32, 512, 2, 4, 3, 1>;
using Nvfp4A4_32x32x256_2x2_S3_M2 = Nvfp4A4MmaSchedule<32, 32, 256, 2, 2, 3, 2>;
using Nvfp4A4_32x64x512_2x4_S3_M1 = Nvfp4A4MmaSchedule<32, 64, 512, 2, 4, 3, 1>;

// T=33..64 (mlp.down 6656x19968 -> 208 CTAs at BM=32 vs 52 CTAs before!)
using Nvfp4A4_64x32x512_2x4_S3_M1 = Nvfp4A4MmaSchedule<64, 32, 512, 2, 4, 3, 1>;
using Nvfp4A4_64x32x512_4x2_S3_M1 = Nvfp4A4MmaSchedule<64, 32, 512, 4, 2, 3, 1>;
using Nvfp4A4_64x32x512_2x2_S3_M1 = Nvfp4A4MmaSchedule<64, 32, 512, 2, 2, 3, 1>;
using Nvfp4A4_64x32x256_2x2_S3_M2 = Nvfp4A4MmaSchedule<64, 32, 256, 2, 2, 3, 2>;
using Nvfp4A4_64x64x512_2x4_S2_M1 = Nvfp4A4MmaSchedule<64, 64, 512, 2, 4, 2, 1>;
using Nvfp4A4_64x64x256_2x4_S4_M1 = Nvfp4A4MmaSchedule<64, 64, 256, 2, 4, 4, 1>;

// T=65..128 (mlp.down 6656x19968 -> 208 CTAs at BM=32, 1x weight read!)
using Nvfp4A4_128x32x512_4x2_S2_M1  = Nvfp4A4MmaSchedule<128, 32, 512, 4, 2, 2, 1>;
using Nvfp4A4_128x32x256_4x2_S4_M1  = Nvfp4A4MmaSchedule<128, 32, 256, 4, 2, 4, 1>;
using Nvfp4A4_128x64x256_4x2_S3_M1  = Nvfp4A4MmaSchedule<128, 64, 256, 4, 2, 3, 1>;
using Nvfp4A4_128x128x256_4x2_S2_M1 = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>;

// T<=16 decode candidates
using Nvfp4A4_16x32x512_1x4_S3_M2    = Nvfp4A4MmaSchedule<16, 32, 512, 1, 4, 3, 2>;
using Nvfp4A4_16x32x512_1x4_S3_M2_CA = Nvfp4A4MmaSchedule<16, 32, 512, 1, 4, 3, 2, Cache::ca>;
using Nvfp4A4_16x32x512_1x4_S4_M1    = Nvfp4A4MmaSchedule<16, 32, 512, 1, 4, 4, 1>;
using Nvfp4A4_16x16x512_1x2_S4_M2    = Nvfp4A4MmaSchedule<16, 16, 512, 1, 2, 4, 2>;
using Nvfp4A4_16x64x512_1x8_S3_M1    = Nvfp4A4MmaSchedule<16, 64, 512, 1, 8, 3, 1>;
using Nvfp4A4_16x64x512_1x8_S3_M1_CA = Nvfp4A4MmaSchedule<16, 64, 512, 1, 8, 3, 1, Cache::ca>;
using Nvfp4A4_16x64x512_1x8_S4_M1    = Nvfp4A4MmaSchedule<16, 64, 512, 1, 8, 4, 1>;

// ---------------------------------------------------------------------------
// Transposed A4 MMA for T<=8 (M=weight rows, N=8 tokens): ZERO wasted half-tile!
// Uses the exact same m16n8k64 e2m1x4 UE4M3 MMA in exact ascending K-order.
// ---------------------------------------------------------------------------
template <int BlockRows, int BlockK, int WarpsRows, int Stages, int MinBlocksPerSm,
          Cache WeightCache = Cache::cg, Cache ActivationCache = Cache::cg>
struct Nvfp4A4T8Schedule {
    static constexpr int kBlockTokens       = 8;
    static constexpr int kBlockRows         = BlockRows;
    static constexpr int kBlockK            = BlockK;
    static constexpr int kWarpsRows         = WarpsRows;
    static constexpr int kStages            = Stages;
    static constexpr int kMinBlocksPerSm    = MinBlocksPerSm;
    static constexpr Cache kWeightCache     = WeightCache;
    static constexpr Cache kActivationCache = ActivationCache;
    static constexpr int kThreads           = WarpsRows * 32;
    static constexpr int kWarpRows          = BlockRows / WarpsRows;
    static constexpr int kMmaRows           = kWarpRows / 16;
    static constexpr int kK64PerStage       = BlockK / 64;
    static constexpr int kCodeRowBytes      = BlockK / 2;
    static constexpr int kSegmentsPerRow    = kCodeRowBytes / 16;
    static constexpr int kQuartilesPerTile  = BlockRows / 32;
    static constexpr int kScaleBytesPerTask = kQuartilesPerTile * 4;
    static constexpr int kOutputStride      = BlockRows + 8;
    static constexpr int kStagingBytes =
        Stages * (kBlockTokens + BlockRows) * (BlockK / 2 + BlockK / 16);
    static constexpr int kOutputBytes = kBlockTokens * kOutputStride * 2;
    static constexpr int kSharedBytes = kStagingBytes > kOutputBytes ? kStagingBytes : kOutputBytes;

    static_assert(BlockRows == 32 || BlockRows == 64);
    static_assert(BlockK >= 64 && (BlockK % 64) == 0 && (kK64PerStage % 4) == 0);
    static_assert((BlockRows % WarpsRows) == 0 && (kWarpRows % 16) == 0);
    static_assert((kSegmentsPerRow & (kSegmentsPerRow - 1)) == 0);
    static_assert(Stages >= 2 && Stages <= 4);
    static_assert(kSharedBytes <= 99 * 1024);
};

template <class Schedule>
struct Nvfp4A4T8SharedStorage {
    alignas(16)
        std::uint8_t a_codes[Schedule::kStages][Schedule::kBlockTokens * Schedule::kCodeRowBytes];
    alignas(16)
        std::uint8_t b_codes[Schedule::kStages][Schedule::kBlockRows * Schedule::kCodeRowBytes];
    alignas(16)
        std::uint32_t a_scale4[Schedule::kStages][Schedule::kBlockTokens * Schedule::kK64PerStage];
    alignas(16)
        std::uint8_t b_scales[Schedule::kStages][Schedule::kBlockRows * Schedule::kK64PerStage * 4];
};

template <class Schedule>
__device__ __forceinline__ int nvfp4_a4_t8_swizzle(int row, int logical_byte) {
    const int seg  = logical_byte >> 4;
    const int off  = logical_byte & 15;
    const int phys = seg ^ (row & (Schedule::kSegmentsPerRow - 1));
    return phys * 16 + off;
}

template <class Schedule>
__device__ __forceinline__ void
stage_nvfp4_a4_t8_weight(const std::uint8_t* __restrict__ codes,
                         const std::uint8_t* __restrict__ scales,
                         Nvfp4A4T8SharedStorage<Schedule>& shared, int stage, int k_tile,
                         int row_begin, int k) {
    constexpr int kCodeTasks = Schedule::kBlockRows * Schedule::kSegmentsPerRow;
    for (int task = static_cast<int>(threadIdx.x); task < kCodeTasks; task += Schedule::kThreads) {
        const int row  = task / Schedule::kSegmentsPerRow;
        const int seg  = task - row * Schedule::kSegmentsPerRow;
        const int phys = nvfp4_a4_t8_swizzle<Schedule>(row, seg * 16);
        auto* dst      = shared.b_codes[stage] + row * Schedule::kCodeRowBytes + phys;
        const auto* src = codes + static_cast<std::int64_t>(row_begin + row) * (k / 2) +
                          k_tile * Schedule::kCodeRowBytes + seg * 16;
        common::cp_async<16, Schedule::kWeightCache>(dst, src);
    }
    constexpr int kScaleTasks = Schedule::kK64PerStage * 32;
    const int persistent_tile = row_begin / 128;
    const int first_quartile  = (row_begin & 127) / 32;
    for (int task = static_cast<int>(threadIdx.x); task < kScaleTasks; task += Schedule::kThreads) {
        const int local_k64  = task / 32;
        const int row_mod32  = task - local_k64 * 32;
        const int global_k64 = k_tile * Schedule::kK64PerStage + local_k64;
        auto* dst            = shared.b_scales[stage] +
                    (local_k64 * 32 + row_mod32) * Schedule::kScaleBytesPerTask;
        const auto* src = scales +
                          static_cast<std::int64_t>(persistent_tile * (k / 64) + global_k64) * 512 +
                          row_mod32 * 16 + first_quartile * 4;
        common::cp_async<Schedule::kScaleBytesPerTask>(dst, src);
    }
}

template <class Schedule>
__device__ __forceinline__ void
stage_nvfp4_a4_t8_act(const std::uint8_t* __restrict__ x,
                      const std::uint8_t* __restrict__ x_scales,
                      Nvfp4A4T8SharedStorage<Schedule>& shared, int stage, int k_tile,
                      int active_tokens, int k) {
    constexpr int kCodeTasks = Schedule::kBlockTokens * Schedule::kSegmentsPerRow;
    for (int task = static_cast<int>(threadIdx.x); task < kCodeTasks; task += Schedule::kThreads) {
        const int row  = task / Schedule::kSegmentsPerRow;
        const int seg  = task - row * Schedule::kSegmentsPerRow;
        const bool ok  = row < active_tokens;
        const int src_t = ok ? row : 0;
        const int phys = nvfp4_a4_t8_swizzle<Schedule>(row, seg * 16);
        auto* dst      = shared.a_codes[stage] + row * Schedule::kCodeRowBytes + phys;
        const auto* src = x + static_cast<std::int64_t>(src_t) * (k / 2) +
                          k_tile * Schedule::kCodeRowBytes + seg * 16;
        common::cp_async_zfill<16, Schedule::kActivationCache>(dst, src, ok ? 16 : 0);
    }
    constexpr int kSegPerRow  = Schedule::kK64PerStage / 4;
    constexpr int kScaleTasks = Schedule::kBlockTokens * kSegPerRow;
    for (int task = static_cast<int>(threadIdx.x); task < kScaleTasks; task += Schedule::kThreads) {
        const int row   = task / kSegPerRow;
        const int seg   = task - row * kSegPerRow;
        const bool ok   = row < active_tokens;
        const int src_t = ok ? row : 0;
        const int lk64  = seg * 4;
        auto* dst       = &shared.a_scale4[stage][row * Schedule::kK64PerStage + lk64];
        const auto* src = x_scales + (static_cast<std::int64_t>(src_t) * (k / 64) +
                                      k_tile * Schedule::kK64PerStage + lk64) *
                                         4;
        common::cp_async_zfill<16>(dst, src, ok ? 16 : 0);
    }
}

template <class Schedule, int K, bool FullTokens, bool Programmatic = true>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void
nvfp4_a4_t8_mma_kernel(const std::uint8_t* __restrict__ x,
                       const std::uint8_t* __restrict__ x_scales,
                       const std::uint8_t* __restrict__ weight_codes,
                       const std::uint8_t* __restrict__ weight_scales, float alpha,
                       __nv_bfloat16* __restrict__ out, int rows, int active_tokens) {
    auto* shared_raw = common::shared_storage<Schedule::kSharedBytes>();
    auto& shared     = *reinterpret_cast<Nvfp4A4T8SharedStorage<Schedule>*>(shared_raw);
    const int row_begin = static_cast<int>(blockIdx.x) * Schedule::kBlockRows;
    constexpr int kKTiles     = K / Schedule::kBlockK;
    constexpr int kWaitGroups = Schedule::kStages - 1;

    if constexpr (Programmatic) {
#pragma unroll
        for (int stage = 0; stage < Schedule::kStages; ++stage)
            stage_nvfp4_a4_t8_weight<Schedule>(weight_codes, weight_scales, shared, stage, stage,
                                               row_begin, K);
        pdl::wait_for_dependencies();
    }
#pragma unroll
    for (int stage = 0; stage < Schedule::kStages; ++stage) {
        stage_nvfp4_a4_t8_act<Schedule>(x, x_scales, shared, stage, stage, active_tokens, K);
        if constexpr (!Programmatic)
            stage_nvfp4_a4_t8_weight<Schedule>(weight_codes, weight_scales, shared, stage, stage,
                                               row_begin, K);
        common::cp_commit();
    }

    // Swapped operands: A = weights (M=16 rows), B = activations (N=8 tokens)
    float accumulators[Schedule::kMmaRows][4] = {};
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int a_mat  = lane >> 3;
    const int a_row  = (lane & 7) + ((a_mat & 1) << 3);
    const int a_colb = (a_mat >> 1) * 16;
    const int b_row  = lane & 7;
    const int b_colb = ((lane >> 3) & 1) * 16;
    const int sfa_r  = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_r  = lane >> 2;

    for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
        const int stage = k_tile % Schedule::kStages;
        common::cp_wait<kWaitGroups>();
        __syncthreads();

#pragma unroll
        for (int lk64 = 0; lk64 < Schedule::kK64PerStage; ++lk64) {
            unsigned b_frag[2];
            const int b_phys = nvfp4_a4_t8_swizzle<Schedule>(b_row, lk64 * 32 + b_colb);
            common::ldmatrix_x2(
                b_frag[0], b_frag[1],
                common::smem_addr(shared.a_codes[stage] + b_row * Schedule::kCodeRowBytes + b_phys));
            const unsigned sfb = shared.a_scale4[stage][sfb_r * Schedule::kK64PerStage + lk64];

#pragma unroll
            for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
                unsigned a_frag[4];
                const int wr     = warp * Schedule::kWarpRows + mr * 16 + a_row;
                const int a_phys = nvfp4_a4_t8_swizzle<Schedule>(wr, lk64 * 32 + a_colb);
                common::ldmatrix_x4(
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    common::smem_addr(shared.b_codes[stage] + wr * Schedule::kCodeRowBytes + a_phys));
                const int srow = warp * Schedule::kWarpRows + mr * 16 + sfa_r;
                const auto* sp = shared.b_scales[stage] +
                                 (lk64 * 32 + (srow & 31)) * Schedule::kScaleBytesPerTask +
                                 (srow >> 5) * 4;
                const unsigned sfa = common::load_vec<unsigned>(sp);
                common::mma_nvfp4_e4m3(accumulators[mr][0], accumulators[mr][1],
                                       accumulators[mr][2], accumulators[mr][3], a_frag[0],
                                       a_frag[1], a_frag[2], a_frag[3], b_frag[0], b_frag[1], sfa,
                                       sfb);
            }
        }

        __syncthreads();
        const int next = k_tile + Schedule::kStages;
        if (next < kKTiles) {
            stage_nvfp4_a4_t8_act<Schedule>(x, x_scales, shared, stage, next, active_tokens, K);
            stage_nvfp4_a4_t8_weight<Schedule>(weight_codes, weight_scales, shared, stage, next,
                                               row_begin, K);
        }
        common::cp_commit();
    }

    const int ar = lane >> 2;
    const int ac = 2 * (lane & 3);
    auto* tile   = reinterpret_cast<__nv_bfloat16*>(shared_raw);
    constexpr int stride = Schedule::kOutputStride;
#pragma unroll
    for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
        const int r0 = warp * Schedule::kWarpRows + mr * 16 + ar;
        const int r1 = r0 + 8;
        const float v0 = accumulators[mr][0] * alpha;
        const float v1 = accumulators[mr][1] * alpha;
        const float v2 = accumulators[mr][2] * alpha;
        const float v3 = accumulators[mr][3] * alpha;
        tile[ac * stride + r0]       = __float2bfloat16_rn(v0);
        tile[(ac + 1) * stride + r0] = __float2bfloat16_rn(v1);
        tile[ac * stride + r1]       = __float2bfloat16_rn(v2);
        tile[(ac + 1) * stride + r1] = __float2bfloat16_rn(v3);
    }
    __syncthreads();
    constexpr int kVecsPerToken = Schedule::kBlockRows / 8;
    for (int item = static_cast<int>(threadIdx.x); item < 8 * kVecsPerToken;
         item += Schedule::kThreads) {
        const int t = item / kVecsPerToken;
        const int r = (item - t * kVecsPerToken) * 8;
        if (FullTokens || t < active_tokens) {
            common::store_vec(out + static_cast<std::int64_t>(t) * rows + row_begin + r,
                              common::load_vec<uint4>(tile + t * stride + r));
        }
    }
}

using Nvfp4A4T8_32x8x512_W2_S4_M2 = Nvfp4A4T8Schedule<32, 512, 2, 4, 2>;
using Nvfp4A4T8_64x8x512_W4_S4_M1 = Nvfp4A4T8Schedule<64, 512, 4, 4, 1>;

template <int K, class Schedule, bool Programmatic = true, bool FusedSwiglu = false>
void a4_t8(const Tensor& x, const Weight& w, Tensor& out, Nvfp4A4Workspace scratch,
           cudaStream_t stream) {
    constexpr auto layout = Nvfp4ScaleLayout::RowMajor;
    constexpr int threads = 256;
    const int tokens      = x.ne[1];
    const int groups      = (K / 16) * tokens;
    if constexpr (FusedSwiglu) {
        nvfp4_a4_packed_swiglu_quantize_kernel<Nvfp4ActivationGeometry<K>, threads, layout,
                                               Programmatic, true>
            <<<(groups + threads - 1) / threads, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), scratch.codes, scratch.scales, tokens,
                tokens, w.input_scale);
    } else {
        nvfp4_a4_quantize_kernel<Nvfp4ActivationGeometry<K>, threads, layout, __nv_bfloat16,
                                 Programmatic, true>
            <<<(groups + threads - 1) / threads, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), scratch.codes, scratch.scales, tokens,
                tokens, w.input_scale);
    }
    CUDA_CHECK(cudaGetLastError());
    const dim3 grid(w.n / Schedule::kBlockRows);
    const float alpha = w.input_scale * w.weight_scale;
    const auto launch = [&]<bool FullTokens>() {
        constexpr auto kernel = nvfp4_a4_t8_mma_kernel<Schedule, K, FullTokens, Programmatic>;
        const int bytes       = common::prepare_shared<Schedule::kSharedBytes, kernel>();
        if constexpr (Programmatic) {
            CUDA_CHECK(pdl::launch_dependent(
                {grid, dim3(Schedule::kThreads), std::size_t(bytes), stream}, kernel, scratch.codes,
                scratch.scales, static_cast<const uint8_t*>(w.qdata),
                static_cast<const uint8_t*>(w.scales), alpha, static_cast<__nv_bfloat16*>(out.data),
                w.n, tokens));
        } else {
            kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                scratch.codes, scratch.scales, static_cast<const uint8_t*>(w.qdata),
                static_cast<const uint8_t*>(w.scales), alpha, static_cast<__nv_bfloat16*>(out.data),
                w.n, tokens);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    if (tokens == 8)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
}

// ---------------------------------------------------------------------------
// Route selectors for mid-T A16
// ---------------------------------------------------------------------------
template <int K>
void mid_t_a16_65_128_winner(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    // qkvg (8704x6656) & attn_out (6656x4096) & small-N favor P128 S4;
    // out_head (202112x6656), dfl_gu (39936x6656), and dfl_feat (6656x33280) favor M2 S2.
    if constexpr (K == 4096 || K == 6656) {
        if (w.n <= 8704) {
            nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_64x128_K64_S4_P128_L2, K>>(
                x, w, out, stream);
            return;
        }
    }
    nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_64x128_K64_S2_M2_L2_G8, K>>(
        x, w, out, stream);
}

template <int K>
Nvfp4MulRoute mid_t_a16_17_32() {
#if NINFER_MID_T_A16_32_CFG == 1
    return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_32x32_K64_S4_M4_L2, K>>, true};
#elif NINFER_MID_T_A16_32_CFG == 2
    return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_32x32_K128_S2_M4_L2, K>>, true};
#elif NINFER_MID_T_A16_32_CFG == 3
    return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_64x32_K64_S4_M3_L2, K>>, true};
#elif NINFER_MID_T_A16_32_CFG == 5
    return {nvfp4_mul_linear_sliced<Nvfp4ScheduleInstance<Nvfp4A16SlicedK_W4_T32_S2_M2_Vec, K, 32, false>>, true};
#elif NINFER_MID_T_A16_32_CFG == 6
    using Medium = Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2, Cache::cg, Cache::cg,
                                       Nvfp4MmaFragmentPipeline::PingPong, true, 0, true>;
    return {nvfp4_mul_linear_mma<Nvfp4ScheduleInstance<Medium, K>>, true};
#else
    // Default (0 or 4): measured winner across all shapes (-30% to -45% vs Medium, bit_diff=0).
    return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_64x32_K128_S3_M2_L2, K>>, true};
#endif
}

template <int K>
Nvfp4MulRoute mid_t_a16_33_64() {
#if NINFER_MID_T_A16_64_CFG == 1
    return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_32x64_K64_S4_M2, K>>, true};
#elif NINFER_MID_T_A16_64_CFG == 3
    return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_32x64_K128_S2_M2_L2, K>>, true};
#elif NINFER_MID_T_A16_64_CFG == 4
    return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_64x64_K128_S2_M2_L2, K>>, true};
#elif NINFER_MID_T_A16_64_CFG == 5
    return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_32x64_K128_S4_M1_L2, K>>, true};
#else
    // Default (0 or 2): measured winner across all shapes (bit_diff=0).
    return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_64x64_K64_S4_M2_L2, K>>, true};
#endif
}

template <int K>
Nvfp4MulRoute mid_t_a16_65_128() {
#if NINFER_MID_T_A16_128_CFG == 1
    return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_32x128_K64_S2_M2_L2, K>>, true};
#elif NINFER_MID_T_A16_128_CFG == 2
    return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_32x128_K64_S4_P128_L2, K>>, true};
#elif NINFER_MID_T_A16_128_CFG == 3
    return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_64x128_K64_S4_P128_L2, K>>, true};
#elif NINFER_MID_T_A16_128_CFG == 4
    return {nvfp4_mul_linear_a16_tma<Nvfp4ScheduleInstance<Nvfp4A16Tma_32x64_K64_S4_M2_L2, K>>, true};
#else
    return {mid_t_a16_65_128_winner<K>, true};
#endif
}

} // namespace ninfer::ops::detail
