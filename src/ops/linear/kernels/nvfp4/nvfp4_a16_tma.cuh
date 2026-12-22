#pragma once

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/math.h"
#include "ops/common/quant/fp8.cuh"
#include "ops/common/quant/nvfp4.cuh"

#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_operands.h"
#include "ops/linear/kernels/nvfp4/nvfp4_schedule.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

// NVFP4 codes multiplied by their raw E4M3 G16 scales are exactly representable
// in BF16 (at most six significand bits). Activations stay BF16, mma.sync.m16n8k16
// accumulates in exact ascending K order into FP32, and the matrix scalar alpha
// is applied once after the full reduction before the epilogue and BF16 store.
// This preserves exact mathematical and K-order parity with nvfp4_a16_mma_kernel.

namespace ninfer::ops::detail {

enum class Nvfp4A16TmaRaster : std::uint8_t {
    RowFast,     // blockIdx.x (row tile) fastest
    TokenFast,   // blockIdx.y (token tile) fastest — max L2 weight reuse
    GroupedRows, // RasterGroupRows row tiles sweep all token tiles together
};

enum class Nvfp4A16TmaFragmentPipeline : std::uint8_t {
    PingPong,  // Double-buffer A[2][MT][4] and B[2][NT][2] (best when MT*NT <= 16)
    PingPongA, // Double-buffer A[2][MT][4], single-buffer B[NT][2]
    StreamB,   // Double-buffer A[2][MT][4], stream B[2][kBChunk][2] (best when NT >= 16)
};

enum class Nvfp4A16TmaDecode : std::uint8_t {
    NativeCvt, // PTX 9.2 cvt.rn.bf16x2.e2m1x2 + mul.rn.bf16x2
    Lop3Mul,   // Bit-unpack into subnormal-biased BF16 + mul(2^126) + mul(scale)
};

template <int BlockRows, int BlockTokens, int BlockK, int WarpRows, int WarpTokens, int Stages,
          int MinBlocksPerSm,
          Nvfp4A16TmaRaster Raster                   = Nvfp4A16TmaRaster::GroupedRows,
          int RasterGroupRows                        = 8,
          int ProducerThreads                        = 32,
          Nvfp4A16TmaFragmentPipeline FragPipeline   = Nvfp4A16TmaFragmentPipeline::PingPong,
          Nvfp4A16TmaDecode Decode                   = Nvfp4A16TmaDecode::NativeCvt,
          CUtensorMapL2promotion WeightCodePromotion = CU_TENSOR_MAP_L2_PROMOTION_NONE,
          int BChunkTokens                           = 4>
struct Nvfp4A16TmaSchedule {
    static constexpr int kStaticK                           = 0;
    static constexpr int kBlockRows                         = BlockRows;
    static constexpr int kBlockTokens                       = BlockTokens;
    static constexpr int kBlockK                            = BlockK;
    static constexpr int kWarpRows                          = WarpRows;
    static constexpr int kWarpTokens                        = WarpTokens;
    static constexpr int kStages                            = Stages;
    static constexpr int kMinBlocksPerSm                    = MinBlocksPerSm;
    static constexpr Nvfp4A16TmaRaster kRaster              = Raster;
    static constexpr int kRasterGroupRows                   = RasterGroupRows;
    static constexpr int kProducerThreads                   = ProducerThreads;
    static constexpr Nvfp4A16TmaFragmentPipeline kPipeline    = FragPipeline;
    static constexpr Nvfp4A16TmaDecode kDecode              = Decode;
    static constexpr auto kWeightCodePromotion              = WeightCodePromotion;

    static constexpr int kWarpsRows       = BlockRows / WarpRows;
    static constexpr int kWarpsTokens     = BlockTokens / WarpTokens;
    static constexpr int kConsumerWarps   = kWarpsRows * kWarpsTokens;
    static constexpr int kConsumerThreads = kConsumerWarps * 32;
    static constexpr int kThreads         = kConsumerThreads + ProducerThreads;
    static constexpr int kMmaRows         = WarpRows / 16;
    static constexpr int kMmaTokens       = WarpTokens / 8;
    static constexpr int kMmaK            = BlockK / 16;
    static constexpr int kK64PerStage     = BlockK / 64;
    static constexpr int kCodeRowBytes    = BlockK / 2;
    static constexpr int kScaleSlabRows   = (BlockRows + 127) / 128;
    static constexpr int kScaleStageBytes = kScaleSlabRows * kK64PerStage * 512;
    static constexpr int kActStageBytes   = BlockTokens * BlockK * static_cast<int>(sizeof(__nv_bfloat16));
    static constexpr int kCodeStageBytes  = BlockRows * kCodeRowBytes;
    static constexpr int kBChunk          = (kMmaTokens >= BChunkTokens && (kMmaTokens % BChunkTokens) == 0)
                                                ? BChunkTokens
                                                : ((kMmaTokens >= 2 && (kMmaTokens % 2) == 0) ? 2 : 1);
    static constexpr bool kSwizzleCodes64 = (BlockK == 128);

    // Output staging stride padded by 8 BF16 (16B) eliminates sts.32 bank conflicts.
    static constexpr int kOutputStride    = BlockRows + 8;
    static constexpr int kOutputBytes     = BlockTokens * kOutputStride * static_cast<int>(sizeof(__nv_bfloat16));

    static_assert(BlockRows == 32 || BlockRows == 64 || BlockRows == 128 || BlockRows == 256);
    static_assert(BlockRows > 128 || (128 % BlockRows) == 0);
    static_assert(BlockTokens > 0 && (BlockTokens % 16) == 0 && BlockTokens <= 256);
    static_assert(BlockK == 64 || BlockK == 128);
    static_assert(BlockRows % WarpRows == 0 && BlockTokens % WarpTokens == 0);
    static_assert(WarpRows % 16 == 0 && WarpTokens % 8 == 0);
    static_assert(Stages >= 2 && Stages <= 4);
    static_assert(ProducerThreads == 32 || ProducerThreads == 128);
    static_assert(kThreads <= 1024);
    static_assert(MinBlocksPerSm >= 1);
    static_assert(Raster != Nvfp4A16TmaRaster::GroupedRows || RasterGroupRows > 0);
    static_assert(BChunkTokens == 1 || BChunkTokens == 2 || BChunkTokens == 4 || BChunkTokens == 8);
};

// Passed by value as a __grid_constant__ kernel parameter. TMA requires 64-byte descriptor
// alignment. MSVC reports __cplusplus == 199711L and cannot pass a parameter aligned beyond
// 64 bytes by value (matches nvfp4_a4_tma.cuh).
struct alignas(64) Nvfp4A16TmaDescriptors {
    CUtensorMap x;
    CUtensorMap b_codes;
    CUtensorMap b_scales;
};
static_assert(alignof(Nvfp4A16TmaDescriptors) % 64 == 0);

template <class Schedule>
struct Nvfp4A16TmaConsumerSchedule : Schedule {
    static constexpr int kThreads         = Schedule::kConsumerThreads;
    static constexpr int kProducerThreads = 0;
};

template <class Schedule>
struct Nvfp4A16TmaTensorStorage {
    alignas(1024) __nv_bfloat16 activations[Schedule::kStages][Schedule::kBlockTokens * Schedule::kBlockK];
    alignas(1024) std::uint8_t b_codes[Schedule::kStages][Schedule::kCodeStageBytes];
    alignas(128) std::uint8_t b_scales[Schedule::kStages][Schedule::kScaleStageBytes];
};

template <class Schedule, class Epilogue>
union alignas(1024) Nvfp4A16TmaScratch {
    Nvfp4A16TmaTensorStorage<Schedule> tensors;
    static constexpr int kEpilogueBytes = [] {
        if constexpr (requires { Epilogue::template kSharedBytes<Nvfp4A16TmaConsumerSchedule<Schedule>>; })
            return Epilogue::template kSharedBytes<Nvfp4A16TmaConsumerSchedule<Schedule>>;
        else
            return 1;
    }();
    unsigned char epilogue_scratch[kEpilogueBytes];
    __nv_bfloat16 output[Schedule::kBlockTokens * Schedule::kOutputStride];
};

template <class Schedule, class Epilogue>
struct Nvfp4A16TmaSharedStorage {
    Nvfp4A16TmaScratch<Schedule, Epilogue> scratch;
    alignas(8) std::uint64_t full[Schedule::kStages];
    alignas(8) std::uint64_t empty[Schedule::kStages];
};

inline void nvfp4_a16_tma_check_driver(CUresult status, const char* operation) {
    if (status == CUDA_SUCCESS) return;
    const char* name = nullptr;
    (void)cuGetErrorName(status, &name);
    throw std::runtime_error(std::string(operation) + ": " +
                             (name != nullptr ? name : "CUDA driver error"));
}

template <class Schedule>
inline CUtensorMap nvfp4_a16_tma_activation_map(const Nvfp4A16Operands& p) {
    CUtensorMap map{};
    if constexpr (Schedule::kBlockK == 64) {
        const std::uint64_t dims[]    = {static_cast<std::uint64_t>(p.k),
                                         static_cast<std::uint64_t>(p.tokens)};
        const std::uint64_t strides[] = {static_cast<std::uint64_t>(p.k) * 2};
        const std::uint32_t box[]     = {64, static_cast<std::uint32_t>(Schedule::kBlockTokens)};
        const std::uint32_t step[]    = {1, 1};
        nvfp4_a16_tma_check_driver(
            cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
                                   const_cast<__nv_bfloat16*>(p.x), dims, strides, box, step,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                   CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            "encode NVFP4 A16 activation 2D TMA");
    } else {
        // Factor K into 64-element (128-byte) sectors for CU_TENSOR_MAP_SWIZZLE_128B.
        const std::uint64_t dims[]    = {64, static_cast<std::uint64_t>(p.k / 64),
                                         static_cast<std::uint64_t>(p.tokens)};
        const std::uint64_t strides[] = {128, static_cast<std::uint64_t>(p.k) * 2};
        const std::uint32_t box[]     = {64, 2, static_cast<std::uint32_t>(Schedule::kBlockTokens)};
        const std::uint32_t step[]    = {1, 1, 1};
        nvfp4_a16_tma_check_driver(
            cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3,
                                   const_cast<__nv_bfloat16*>(p.x), dims, strides, box, step,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                   CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            "encode NVFP4 A16 activation 3D TMA");
    }
    return map;
}

template <class Schedule>
inline Nvfp4A16TmaDescriptors make_nvfp4_a16_tma_descriptors(const Nvfp4A16Operands& p) {
    Nvfp4A16TmaDescriptors d{};
    d.x = nvfp4_a16_tma_activation_map<Schedule>(p);

    // Weight codes: [rows, K/2] uint8.
    // For BK=64 (32B box width), SWIZZLE_NONE is valid.
    // For BK=128 (64B box width), SWIZZLE_64B eliminates 2-way bank conflicts across gid 0..7.
    {
        const std::uint64_t dims[]    = {static_cast<std::uint64_t>(p.k / 2),
                                         static_cast<std::uint64_t>(p.rows)};
        const std::uint64_t strides[] = {static_cast<std::uint64_t>(p.k / 2)};
        const std::uint32_t box[]     = {static_cast<std::uint32_t>(Schedule::kCodeRowBytes),
                                         static_cast<std::uint32_t>(Schedule::kBlockRows)};
        const std::uint32_t step[]    = {1, 1};
        const auto swizzle = Schedule::kSwizzleCodes64 ? CU_TENSOR_MAP_SWIZZLE_64B
                                                       : CU_TENSOR_MAP_SWIZZLE_NONE;
        nvfp4_a16_tma_check_driver(
            cuTensorMapEncodeTiled(&d.b_codes, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2,
                                   const_cast<std::uint8_t*>(p.codes), dims, strides, box, step,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                                   Schedule::kWeightCodePromotion,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            "encode NVFP4 A16 weight codes TMA");
    }

    // Weight scales: BlockScaleK16M128x4 layout. Each (128-row, 64-K) tile is a contiguous
    // 512-byte slab of 32 rows x 16 bytes.
    {
        const std::uint64_t slab_rows =
            static_cast<std::uint64_t>(p.rows / 128) * static_cast<std::uint64_t>(p.k / 64) * 32;
        const std::uint64_t dims[]    = {16, slab_rows};
        const std::uint64_t strides[] = {16};
        const std::uint32_t box[]     = {16, static_cast<std::uint32_t>(Schedule::kK64PerStage * 32)};
        const std::uint32_t step[]    = {1, 1};
        nvfp4_a16_tma_check_driver(
            cuTensorMapEncodeTiled(&d.b_scales, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2,
                                   const_cast<std::uint8_t*>(p.scales), dims, strides, box, step,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                   Schedule::kWeightCodePromotion,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            "encode NVFP4 A16 weight scales TMA");
    }
    return d;
}

template <class Schedule>
__device__ __forceinline__ int nvfp4_a16_tma_act_col(int row, int col) {
    if constexpr (Schedule::kBlockK == 64) {
        return common::swizzle_xor_64(row, col);
    } else {
        const int sector = (row * Schedule::kBlockK + col) / 64;
        return (col & ~63) + ((((col & 63) >> 3) ^ (sector & 7)) << 3) + (col & 7);
    }
}

template <class Schedule>
__device__ __forceinline__ int nvfp4_a16_tma_code_offset(int row, int logical_byte) {
    if constexpr (Schedule::kSwizzleCodes64) {
        // Matches CU_TENSOR_MAP_SWIZZLE_64B on 64B-wide rows (see nvfp4_a4_tma.cuh).
        const int physical_byte =
            ((logical_byte >> 4) ^ ((row >> 1) & 3)) * 16 + (logical_byte & 15);
        return row * Schedule::kCodeRowBytes + physical_byte;
    } else {
        return row * Schedule::kCodeRowBytes + logical_byte;
    }
}

__device__ __forceinline__ unsigned nvfp4_bcast_bf16_lo(unsigned bf16x2) {
    unsigned out;
    asm("prmt.b32 %0, %1, 0, 0x1010;" : "=r"(out) : "r"(bf16x2));
    return out;
}

__device__ __forceinline__ unsigned nvfp4_bcast_bf16_hi(unsigned bf16x2) {
    unsigned out;
    asm("prmt.b32 %0, %1, 0, 0x3232;" : "=r"(out) : "r"(bf16x2));
    return out;
}

template <Nvfp4A16TmaDecode Decode>
__device__ __forceinline__ void nvfp4_decode_row_k16(unsigned& out0, unsigned& out1, uint2 code8,
                                                     unsigned scale_bf16x2, unsigned byte_shift) {
    if constexpr (Decode == Nvfp4A16TmaDecode::NativeCvt) {
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
        const unsigned b0 = code8.x >> byte_shift;
        const unsigned b1 = code8.y >> byte_shift;
        unsigned v0, v1;
        asm("{\n"
            ".reg .b8 p0, p1;\n"
            "mov.b32 {p0, _, _, _}, %2;\n"
            "mov.b32 {p1, _, _, _}, %3;\n"
            "cvt.rn.bf16x2.e2m1x2 %0, p0;\n"
            "cvt.rn.bf16x2.e2m1x2 %1, p1;\n"
            "}\n"
            : "=r"(v0), "=r"(v1)
            : "r"(b0), "r"(b1));
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out0) : "r"(v0), "r"(scale_bf16x2));
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out1) : "r"(v1), "r"(scale_bf16x2));
#else
        const auto c0 = static_cast<std::uint8_t>((code8.x >> byte_shift) & 0xFFu);
        const auto c1 = static_cast<std::uint8_t>((code8.y >> byte_shift) & 0xFFu);
        out0          = common::nvfp4_pair_bf16_scaled(c0, scale_bf16x2);
        out1          = common::nvfp4_pair_bf16_scaled(c1, scale_bf16x2);
#endif
    } else {
        // Exact E2M1 -> BF16 via subnormal placement scaled by 2^-126, then * 2^126, then * scale.
        // Zero stays exact +/-0.0; nonzeros scale to exact BF16 (<= 6 significand bits).
        const auto unpack = [&](unsigned byte) {
            const unsigned bp = (byte & 0x0Fu) | ((byte & 0xF0u) << 12);
            const unsigned em = (bp << 6) & 0x01C001C0u;
            const unsigned sg = (bp << 12) & 0x80008000u;
            unsigned raw      = em | sg;
            unsigned scaled, result;
            constexpr unsigned kExpBias = 0x7E807E80u; // (2^126, 2^126) in BF16x2
            asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(scaled) : "r"(raw), "r"(kExpBias));
            asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(scaled), "r"(scale_bf16x2));
            return result;
        };
        out0 = unpack((code8.x >> byte_shift) & 0xFFu);
        out1 = unpack((code8.y >> byte_shift) & 0xFFu);
    }
}

template <class Schedule>
__device__ __forceinline__ void nvfp4_a16_tma_raster(int& row_tile, int& token_tile) {
    if constexpr (Schedule::kRaster == Nvfp4A16TmaRaster::RowFast) {
        row_tile   = static_cast<int>(blockIdx.x);
        token_tile = static_cast<int>(blockIdx.y);
    } else if constexpr (Schedule::kRaster == Nvfp4A16TmaRaster::TokenFast) {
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

template <class Schedule, bool FullTokens, class Output, class Epilogue,
          class Rows = Nvfp4IdentityRows>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void
nvfp4_a16_tma_kernel(const __grid_constant__ Nvfp4A16TmaDescriptors descriptors, float alpha,
                     Output output, Epilogue epilogue, int rows, int input_rows, int token_offset,
                     int count) {
    static_assert(!Rows::kPaired, "nvfp4_a16_tma_kernel supports contiguous row tiles only");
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
    constexpr int KSUB = Schedule::kMmaK;

    extern __shared__ __align__(1024) unsigned char shared_bytes[];
    auto& shared = *reinterpret_cast<Nvfp4A16TmaSharedStorage<Schedule, Epilogue>*>(shared_bytes);

    int row_tile   = 0;
    int token_tile = 0;
    nvfp4_a16_tma_raster<Schedule>(row_tile, token_tile);
    const int row_begin   = row_tile * BM;
    const int token_begin = token_offset + token_tile * BN;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < ST; ++stage) {
            common::cta_mbarrier_init(&shared.full[stage], 1);
            common::cta_mbarrier_init(&shared.empty[stage], Schedule::kConsumerWarps);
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
            constexpr std::uint32_t kTxBytes = static_cast<std::uint32_t>(
                Schedule::kActStageBytes + Schedule::kCodeStageBytes + Schedule::kScaleStageBytes);
            auto& tensors = shared.scratch.tensors;
#pragma unroll 1
            for (int k_tile = 0; k_tile < kTiles; ++k_tile) {
                const int stage                 = k_tile % ST;
                const std::uint32_t empty_phase = 1U ^ ((k_tile / ST) & 1U);
                common::cta_mbarrier_wait(&shared.empty[stage], empty_phase);
                common::cta_mbarrier_arrive_expect_tx(&shared.full[stage], kTxBytes);

                if constexpr (BK == 64) {
                    common::tma_load_2d(tensors.activations[stage], &descriptors.x, k_tile * BK,
                                        token_begin, &shared.full[stage]);
                } else {
                    common::tma_load_3d(tensors.activations[stage], &descriptors.x, 0,
                                        k_tile * Schedule::kK64PerStage, token_begin,
                                        &shared.full[stage]);
                }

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
    const unsigned byte_shift = static_cast<unsigned>(lid << 3);

    const int b_inner_row  = lane & 7;
    const int b_col_offset = ((lane >> 3) & 1) << 3;

    // Precompute constant per-lane row offsets for A codes and scales.
    const int row_base = wm * WM + gid;
    const int scale_row_sub = row_begin & 127;

    float accumulators[MT][NT][4] = {};

#pragma unroll 1
    for (int k_tile = 0; k_tile < kTiles; ++k_tile) {
        const int stage                = k_tile % ST;
        const std::uint32_t full_phase = (k_tile / ST) & 1U;
        common::cta_mbarrier_wait(&shared.full[stage], full_phase);

        const auto* tile_x      = tensors.activations[stage];
        const auto* tile_codes  = tensors.b_codes[stage];
        const auto* tile_scales = tensors.b_scales[stage];

        // Convert the 4 E4M3 scales per (row, K64) once into 2 bf16x2 registers,
        // then broadcast each scale per k_step with a single prmt.b32.
        unsigned sc_bf[MT][2][2];
        const auto load_k64_scales = [&](int k64) {
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int r_in_tile = row_base + mi * 16 + half * 8;
                    const int r_abs     = (BM == 128) ? r_in_tile : (scale_row_sub + r_in_tile);
                    const int slab      = (BM <= 128) ? 0 : (r_in_tile >> 7);
                    const int r         = (BM <= 128) ? r_abs : (r_in_tile & 127);
                    const unsigned sw = common::load_vec<unsigned>(
                        tile_scales + (slab * Schedule::kK64PerStage + k64) * 512 +
                        (r & 31) * 16 + (r >> 5) * 4);
                    sc_bf[mi][half][0] = common::fp8_e4m3x2_to_bf16x2_bits(sw & 0xFFFFu);
                    sc_bf[mi][half][1] = common::fp8_e4m3x2_to_bf16x2_bits(sw >> 16);
                }
            }
        };

        const auto decode_a = [&](unsigned (&a_dst)[MT][4], int k_step) {
            const int k_sub     = k_step & 3;
            const int word_idx  = k_sub >> 1;
            const bool hi_half  = (k_sub & 1) != 0;
            const int log_byte  = k_step * 8;
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int r0 = row_base + mi * 16;
                const int r1 = r0 + 8;
                const unsigned sf0 = hi_half ? nvfp4_bcast_bf16_hi(sc_bf[mi][0][word_idx])
                                             : nvfp4_bcast_bf16_lo(sc_bf[mi][0][word_idx]);
                const unsigned sf1 = hi_half ? nvfp4_bcast_bf16_hi(sc_bf[mi][1][word_idx])
                                             : nvfp4_bcast_bf16_lo(sc_bf[mi][1][word_idx]);
                const uint2 c0 = common::load_vec<uint2>(
                    tile_codes + nvfp4_a16_tma_code_offset<Schedule>(r0, log_byte));
                const uint2 c1 = common::load_vec<uint2>(
                    tile_codes + nvfp4_a16_tma_code_offset<Schedule>(r1, log_byte));
                nvfp4_decode_row_k16<Schedule::kDecode>(a_dst[mi][0], a_dst[mi][2], c0, sf0,
                                                        byte_shift);
                nvfp4_decode_row_k16<Schedule::kDecode>(a_dst[mi][1], a_dst[mi][3], c1, sf1,
                                                        byte_shift);
            }
        };

        const auto load_b_all = [&](unsigned (&b_dst)[NT][2], int k_step) {
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int row = wn * WN + ni * 8 + b_inner_row;
                const int col = k_step * 16 + b_col_offset;
                common::ldmatrix_x2(
                    b_dst[ni][0], b_dst[ni][1],
                    common::smem_addr(&tile_x[row * BK + nvfp4_a16_tma_act_col<Schedule>(row, col)]));
            }
        };

        if constexpr (Schedule::kPipeline == Nvfp4A16TmaFragmentPipeline::PingPong) {
            unsigned a_frag[2][MT][4];
            unsigned b_frag[2][NT][2];
            load_k64_scales(0);
            decode_a(a_frag[0], 0);
            load_b_all(b_frag[0], 0);
#pragma unroll
            for (int k_step = 0; k_step < KSUB; ++k_step) {
                const int slot = k_step & 1;
                if (k_step + 1 < KSUB) {
                    if constexpr (BK == 128) {
                        if (k_step + 1 == 4) load_k64_scales(1);
                    }
                    decode_a(a_frag[slot ^ 1], k_step + 1);
                    load_b_all(b_frag[slot ^ 1], k_step + 1);
                }
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        common::mma_bf16(accumulators[mi][ni][0], accumulators[mi][ni][1],
                                         accumulators[mi][ni][2], accumulators[mi][ni][3],
                                         a_frag[slot][mi][0], a_frag[slot][mi][1],
                                         a_frag[slot][mi][2], a_frag[slot][mi][3],
                                         b_frag[slot][ni][0], b_frag[slot][ni][1]);
                    }
                }
            }
        } else if constexpr (Schedule::kPipeline == Nvfp4A16TmaFragmentPipeline::PingPongA) {
            unsigned a_frag[2][MT][4];
            unsigned b_frag[NT][2];
            load_k64_scales(0);
            decode_a(a_frag[0], 0);
#pragma unroll
            for (int k_step = 0; k_step < KSUB; ++k_step) {
                const int slot = k_step & 1;
                load_b_all(b_frag, k_step);
                if (k_step + 1 < KSUB) {
                    if constexpr (BK == 128) {
                        if (k_step + 1 == 4) load_k64_scales(1);
                    }
                    decode_a(a_frag[slot ^ 1], k_step + 1);
                }
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        common::mma_bf16(accumulators[mi][ni][0], accumulators[mi][ni][1],
                                         accumulators[mi][ni][2], accumulators[mi][ni][3],
                                         a_frag[slot][mi][0], a_frag[slot][mi][1],
                                         a_frag[slot][mi][2], a_frag[slot][mi][3], b_frag[ni][0],
                                         b_frag[ni][1]);
                    }
                }
            }
        } else {
            // StreamB: double-buffer A across k_step and stream B in chunks of kBChunk.
            // Keeps register footprint minimal even for MT=2, NT=16 (128 accumulator regs).
            constexpr int kBC      = Schedule::kBChunk;
            constexpr int kBChunks = NT / kBC;
            unsigned a_frag[2][MT][4];
            unsigned b_frag[2][kBC][2];
            const auto load_b_chunk = [&](int b_slot, int k_step, int chunk) {
#pragma unroll
                for (int j = 0; j < kBC; ++j) {
                    const int ni  = chunk * kBC + j;
                    const int row = wn * WN + ni * 8 + b_inner_row;
                    const int col = k_step * 16 + b_col_offset;
                    common::ldmatrix_x2(
                        b_frag[b_slot][j][0], b_frag[b_slot][j][1],
                        common::smem_addr(
                            &tile_x[row * BK + nvfp4_a16_tma_act_col<Schedule>(row, col)]));
                }
            };
            load_k64_scales(0);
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
                    // Kick off next k_step's A decode mid-way through B chunks to overlap
                    // cvt/mul latency with MMA issue without delaying chunk 0.
                    constexpr int kDecodeChunk = (kBChunks >= 2) ? 1 : 0;
                    if (chunk == kDecodeChunk && k_step + 1 < KSUB) {
                        if constexpr (BK == 128) {
                            if (k_step + 1 == 4) load_k64_scales(1);
                        }
                        decode_a(a_frag[a_slot ^ 1], k_step + 1);
                    }
#pragma unroll
                    for (int j = 0; j < kBC; ++j) {
                        const int ni = chunk * kBC + j;
#pragma unroll
                        for (int mi = 0; mi < MT; ++mi) {
                            common::mma_bf16(accumulators[mi][ni][0], accumulators[mi][ni][1],
                                             accumulators[mi][ni][2], accumulators[mi][ni][3],
                                             a_frag[a_slot][mi][0], a_frag[a_slot][mi][1],
                                             a_frag[a_slot][mi][2], a_frag[a_slot][mi][3],
                                             b_frag[b_slot][j][0], b_frag[b_slot][j][1]);
                        }
                    }
                }
            }
        }

        // Order generic shared-memory reads (codes/scales) before the producer's next async TMA write.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) common::cta_mbarrier_arrive(&shared.empty[stage]);
    }

    // All producer TMA writes are complete before consumers pass their final mbarrier wait.
    asm volatile("bar.sync 1, %0;" : : "r"(Schedule::kConsumerThreads) : "memory");

    const auto destination = linear_output_tile<BM>(output, row_begin);
    if constexpr (requires {
                      epilogue.template finish_tile<Nvfp4A16TmaConsumerSchedule<Schedule>, FullTokens>(
                          destination, shared_bytes, accumulators, row_begin, token_begin, rows,
                          tokens);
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
        epilogue.template finish_tile<Nvfp4A16TmaConsumerSchedule<Schedule>, FullTokens>(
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
                const int t0 = wn * WN + ni * 8 + 2 * lid;
                const int t1 = t0 + 1;
                const auto& v = accumulators[mi][ni];
                float v0 = v[0] * alpha;
                float v1 = v[1] * alpha;
                float v2 = v[2] * alpha;
                float v3 = v[3] * alpha;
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

template <class Schedule, class Output, class Epilogue, class Rows = Nvfp4IdentityRows>
void launch_nvfp4_a16_tma(const Nvfp4A16Operands& p, Output output, Epilogue epilogue,
                          cudaStream_t stream, Rows = {}) {
    static_assert(!Rows::kPaired, "NVFP4 A16 TMA requires contiguous row tiles");
    validate_nvfp4_operands<Schedule>(p);
    if (p.rows % Schedule::kBlockRows || p.k % Schedule::kBlockK ||
        (Schedule::kBlockRows <= 128 && (p.rows % 128) != 0))
        throw std::invalid_argument("NVFP4 A16 TMA requires complete row and K tiles");
    constexpr int bytes = static_cast<int>(sizeof(Nvfp4A16TmaSharedStorage<Schedule, Epilogue>));
    static_assert(bytes <= 99 * 1024, "NVFP4 A16 TMA shared storage exceeds 99 KiB limit");

    const auto descriptors = make_nvfp4_a16_tma_descriptors<Schedule>(p);

    common::for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(p.rows / Schedule::kBlockRows,
                        common::div_up(count, Schedule::kBlockTokens));
        const auto launch = [&]<bool FullTokens>() {
            constexpr auto kernel =
                nvfp4_a16_tma_kernel<Schedule, FullTokens, Output, Epilogue, Rows>;
            (void)common::prepare_shared<bytes, kernel, true>();
            // Named again here: MSVC cannot reach a constexpr local inside this lambda (C2326).
            nvfp4_a16_tma_kernel<Schedule, FullTokens, Output, Epilogue, Rows>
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
