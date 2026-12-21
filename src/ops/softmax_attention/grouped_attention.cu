#include "ninfer/ops/grouped_attention.h"

#include "ops/common/host/operands.h"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/numeric/math.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ninfer::ops {
namespace {
using B           = __nv_bfloat16;
using U           = std::uint32_t;
namespace op      = common::operand;
constexpr int dim = 128, queries = 32, heads = 2, group = queries / heads;
constexpr int q = queries * dim, kv = heads * dim, gate = q + 2 * kv, stride = gate + q;
constexpr int window = 2048, page = kPagedKVPageSize;
constexpr int partial_stride = dim + 4;
constexpr unsigned mask      = 0xffffffffu;
constexpr auto name          = "grouped_attention";

struct Batch {
    const int *pos, *lengths, *cu, *segments;
    int width, n;

    __device__ int row(int col) const { return segments ? segments[col] : col / width; }

    __device__ int start(int row) const { return cu ? cu[row] : row * width; }
};

struct KvStore {
    B* k;
    __half* v;
    const std::int64_t* offsets;
    const int* tables;
    int pitch;

    template <bool sliding>
    __device__ __forceinline__ std::int64_t offset(int row, int h, int p) const {
        if constexpr (sliding) return offsets[row] / 2 + (h * window + (p & (window - 1))) * dim;
        const auto index = std::int64_t(tables[row]) * pitch + p / page;
        return offsets[index] / 2 + (h * page + p % page) * dim;
    }
};

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16(x)); }

template <bool rotate>
__global__ void normalize(B* data, Batch batch, GroupedAttentionNorm norm) {
    const int i   = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int col = i / (queries + heads), h = i % (queries + heads);
    if (col >= batch.n) return;
    const int row = batch.row(col);
    if (col - batch.start(row) >= batch.lengths[row]) return;
    const int lane = threadIdx.x & 31;
    auto* ptr      = data + std::int64_t(col) * stride + h * dim;
    float x[4];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = float(ptr[lane + j * 32]);
        sum  = fmaf(x[j], x[j], sum);
    }
#pragma unroll
    for (int d = 16; d; d /= 2) sum += __shfl_xor_sync(mask, sum, d);
    const float inv = rsqrtf(sum / dim + norm.epsilon);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = bf(x[j] * inv);
        if (h < queries) x[j] = bf(x[j] * norm.query_scale);
    }
    if constexpr (rotate) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float freq = 1.f / powf(norm.theta, float(lane + j * 32) / 64.f);
            float s, c;
            sincosf(float(batch.pos[col]) * freq, &s, &c);
            const float a = x[j], b = x[j + 2];
            x[j]     = bf(a * bf(c)) - bf(b * bf(s));
            x[j + 2] = bf(b * bf(c)) + bf(a * bf(s));
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        ptr[lane + j * 32] = B(x[j]);
        // Round new values at the same boundary as history, including FP16 subnormals.
        if (h >= queries) {
            auto& v = ptr[kv + lane + j * 32];
            v       = B(__half2float(__float2half_rn(float(v))));
        }
    }
}

__device__ __forceinline__ U load_pair(const B* p) { return *reinterpret_cast<const U*>(p); }

__device__ __forceinline__ U transpose(U x) {
    U y;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}

__device__ __forceinline__ U pair(float x, float y) {
    const auto v = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const U*>(&v);
}

__device__ __forceinline__ void mma(float* d, const U* a, U b0, U b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float max4(float x) {
    x = fmaxf(x, __shfl_xor_sync(mask, x, 1));
    return fmaxf(x, __shfl_xor_sync(mask, x, 2));
}

__device__ __forceinline__ float sum4(float x) {
    x += __shfl_xor_sync(mask, x, 1);
    return x + __shfl_xor_sync(mask, x, 2);
}

__device__ __forceinline__ B gated(float x, B g) {
    return B(bf(x) * bf(1.f / (1.f + __expf(-float(g)))));
}

// The engine's bf16 KV profile stores K as BF16 and V as FP16.
__device__ __forceinline__ U value_pair(const B* p, bool history) {
    if (!history) return load_pair(p);
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(p));
    return pair(v.x, v.y);
}

// A warp owns 16 heads at one query position. Each tile processes 16 keys
// using two QK fragments, then 16 PV fragments with an in-register transpose.
// Context partitions keep small batches parallel without padding KV to a bucket.
template <bool sliding, bool split, int warps>
__global__ void attend(const B* data, Batch batch, KvStore cache, int parts, float* scratch, B* out) {
    const int warp = blockIdx.x * warps + threadIdx.x / 32;
    const int part = warp % parts;
    const int col = warp / parts / heads, h = (warp / parts) % heads;
    if (col >= batch.n) return;
    const int row = batch.row(col), first = batch.start(row);
    if (col - first >= batch.lengths[row]) return;
    const int past = batch.pos[first], end = batch.pos[col] + 1;
    const int begin      = sliding ? max(0, end - window) : 0;
    const int tiles      = (end - begin + 15) / 16;
    const int tile_begin = begin + 16 * (tiles * part / parts);
    const int tile_end   = begin + 16 * (tiles * (part + 1) / parts);
    const int lane = threadIdx.x % 32, r = lane / 4, c = (lane % 4) * 2;
    const int head    = h * group + r;
    if constexpr (split) {
        if (tile_begin >= tile_end) {
            if (c == 0) {
#pragma unroll
                for (int y = 0; y < 2; ++y) {
                    const int hh    = head + 8 * y;
                    const auto base = std::int64_t(col) * queries + hh;
                    auto* dest      = scratch + (base * parts + part) * partial_stride;
                    dest[dim]       = -CUDART_INF_F;
                    dest[dim + 1]   = 0.f;
                }
            }
            return;
        }
    }
    const auto* cur   = data + std::int64_t(col) * stride;
    const auto* query = cur + head * dim;
    U a[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const auto* base = query + 16 * i + c;
        a[i][0]          = load_pair(base);
        a[i][1]          = load_pair(base + 8 * dim);
        a[i][2]          = load_pair(base + 8);
        a[i][3]          = load_pair(base + 8 * dim + 8);
    }
    float acc[16][4] = {};
    float m[2] = {-CUDART_INF_F, -CUDART_INF_F}, z[2] = {};
    for (int tile = tile_begin; tile < tile_end; tile += 16) {
        float logits[2][4] = {};
        const B* values[2];
        bool historical[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int pos = min(end - 1, tile + 8 * j + r);
            const B* keys;
            historical[j] = pos < past;
            if (historical[j]) {
                const auto offset = cache.offset<sliding>(row, h, pos);
                keys              = cache.k + offset;
                values[j]         = reinterpret_cast<const B*>(cache.v + offset);
            } else {
                keys      = data + std::int64_t(first + pos - past) * stride + q + h * dim;
                values[j] = keys + kv;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const B* k = keys + 16 * i + c;
                mma(logits[j], a[i], load_pair(k), load_pair(k + 8));
            }
        }
        U prob[4];
#pragma unroll
        for (int y = 0; y < 2; ++y) {
            float scores[4];
            float hi = m[y];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int pos = tile + (j / 2) * 8 + c + (j & 1);
                scores[j]     = pos < end
                                    ? logits[j / 2][2 * y + (j & 1)] * (1.44269504089f * 0.08838834765f)
                                    : -CUDART_INF_F;
                hi            = fmaxf(hi, scores[j]);
            }
            hi                  = max4(hi);
            const float rescale = exp2f(m[y] - hi);
            m[y]                = hi;
            float sum           = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                scores[j] = exp2f(scores[j] - hi);
                sum += scores[j];
            }
            z[y] = fmaf(z[y], rescale, sum4(sum));
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                acc[j][2 * y] *= rescale;
                acc[j][2 * y + 1] *= rescale;
            }
            prob[y]     = pair(scores[0], scores[1]);
            prob[2 + y] = pair(scores[2], scores[3]);
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int d = 8 * j + c;
            const U v0  = transpose(value_pair(values[0] + d, historical[0]));
            const U v1  = transpose(value_pair(values[1] + d, historical[1]));
            mma(acc[j], prob, v0, v1);
        }
    }
#pragma unroll
    for (int y = 0; y < 2; ++y) {
        const int hh    = head + 8 * y;
        const auto base = std::int64_t(col) * queries + hh;
        if constexpr (split) {
            auto* dest = scratch + (base * parts + part) * partial_stride;
            if (c == 0) {
                dest[dim]     = m[y];
                dest[dim + 1] = z[y];
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                dest[8 * j + c]     = acc[j][2 * y];
                dest[8 * j + c + 1] = acc[j][2 * y + 1];
            }
        } else {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int d = 8 * (j / 2) + c + (j & 1);
                out[base * dim + d] =
                    gated(acc[j / 2][2 * y + (j & 1)] / z[y], cur[gate + hh * dim + d]);
            }
        }
    }
}

// Flash-GQA-16:1 prefill: warps share multi-buffered swizzled K/V tiles in SMEM
// (12x or 8x less L2 KV traffic). Historical FP16 V is converted to BF16 once
// per CTA during staging, eliminating the per-iteration history branch and
// half->bf16 conversion in P@V. Both Q@K and P@V use ldmatrix.x4(.trans) +
// m16n8k16 MMA with begin-aligned StepK-key online softmax for bit-exact chunk
// invariance.
#ifndef NINFER_ATTN_PREFILL_CFG
#define NINFER_ATTN_PREFILL_CFG 5
#endif
#ifndef NINFER_ATTN_PREFILL_SPLIT_KV
// Default 0: Split-KV changes online-softmax reduction order vs parts=1 and fails invariance 7 (chunk=256 vs 3072).
#define NINFER_ATTN_PREFILL_SPLIT_KV 0
#endif

constexpr float kPrefillScaleLog2 = 1.44269504089f * 0.08838834765f;

__device__ __forceinline__ void convert_fp16x8_to_bf16x8_inplace(void* ptr) {
    uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    auto conv = [](U h2_bits) -> U {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
        return pair(f.x, f.y);
    };
    raw.x                          = conv(raw.x);
    raw.y                          = conv(raw.y);
    raw.z                          = conv(raw.z);
    raw.w                          = conv(raw.w);
    *reinterpret_cast<uint4*>(ptr) = raw;
}

template <bool sliding, int StepK>
__device__ __forceinline__ void attend_prefill_slow(const B* data, Batch batch, KvStore cache, int row,
                                                 int first, int past, int col, int h, int head,
                                                 int begin, int end, const U (&a)[8][4],
                                                 float (&acc)[16][4], float (&m)[2],
                                                 float (&z)[2]) {
    constexpr int ScoreTiles = StepK / 8;
    constexpr int PVSubTiles = StepK / 16;
    const int lane           = static_cast<int>(threadIdx.x) & 31;
    const int r = lane / 4, c = (lane % 4) * 2;
    for (int tile = begin; tile < end; tile += StepK) {
        float logits[ScoreTiles][4] = {};
        const B* values[ScoreTiles];
        bool historical[ScoreTiles];
#pragma unroll
        for (int j = 0; j < ScoreTiles; ++j) {
            const int p = min(end - 1, tile + 8 * j + r);
            const B* keys;
            historical[j] = p < past;
            if (historical[j]) {
                const auto offset = cache.offset<sliding>(row, h, p);
                keys              = cache.k + offset;
                values[j]         = reinterpret_cast<const B*>(cache.v + offset);
            } else {
                keys      = data + std::int64_t(first + p - past) * stride + q + h * dim;
                values[j] = keys + kv;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const B* k = keys + 16 * i + c;
                mma(logits[j], a[i], load_pair(k), load_pair(k + 8));
            }
        }
#pragma unroll
        for (int y = 0; y < 2; ++y) {
            float hi = m[y];
#pragma unroll
            for (int t = 0; t < ScoreTiles; ++t) {
                const int p0 = tile + t * 8 + c;
                if (p0 >= end) logits[t][2 * y] = -CUDART_INF_F;
                if (p0 + 1 >= end) logits[t][2 * y + 1] = -CUDART_INF_F;
                hi = fmaxf(hi, fmaxf(logits[t][2 * y], logits[t][2 * y + 1]));
            }
            hi                   = max4(hi);
            const float prev     = m[y];
            const float scaled_m = hi * kPrefillScaleLog2;
            const float rescale =
                (hi > prev) ? common::exp2_approx(__fmaf_rn(prev, kPrefillScaleLog2, -scaled_m))
                            : 1.0f;
            m[y]      = hi;
            float sum = 0.0f;
#pragma unroll
            for (int t = 0; t < ScoreTiles; ++t) {
                const float e0 =
                    common::exp2_approx(__fmaf_rn(logits[t][2 * y], kPrefillScaleLog2, -scaled_m));
                const float e1 = common::exp2_approx(
                    __fmaf_rn(logits[t][2 * y + 1], kPrefillScaleLog2, -scaled_m));
                sum += e0 + e1;
                logits[t][y] = __uint_as_float(pair(e0, e1));
            }
            z[y] = fmaf(z[y], rescale, sum4(sum));
            if (__any_sync(mask, rescale != 1.0f)) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    acc[j][2 * y] *= rescale;
                    acc[j][2 * y + 1] *= rescale;
                }
            }
        }
#pragma unroll
        for (int k = 0; k < PVSubTiles; ++k) {
            const U prob[4] = {__float_as_uint(logits[2 * k][0]),
                               __float_as_uint(logits[2 * k][1]),
                               __float_as_uint(logits[2 * k + 1][0]),
                               __float_as_uint(logits[2 * k + 1][1])};
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int d = 8 * j + c;
                const U v0  = transpose(value_pair(values[2 * k] + d, historical[2 * k]));
                const U v1  = transpose(value_pair(values[2 * k + 1] + d, historical[2 * k + 1]));
                mma(acc[j], prob, v0, v1);
            }
        }
    }
    (void)col;
    (void)head;
}

template <bool sliding, int Bq, int StepK, int Stages, int MinBlocks = 1>
__global__ __launch_bounds__(Bq * 32, MinBlocks) void attend_prefill(const B* data, Batch batch,
                                                                     KvStore cache, B* out) {
    constexpr int Threads      = Bq * 32;
    constexpr int ScoreTiles   = StepK / 8;
    constexpr int PVSubTiles   = StepK / 16;
    constexpr int StageKeys    = StepK + (sliding ? Bq : 0);
    constexpr int SmemStride   = dim;
    constexpr int ChunksPerRow = dim / 8;
    constexpr int TotalChunks  = StageKeys * ChunksPerRow;

    struct alignas(16) Shared {
        B k[Stages][StageKeys][SmemStride];
        B v[Stages][StageKeys][SmemStride];
        int active[Bq];
        int row[Bq];
        int pos[Bq];
        int first[Bq];
        int past[Bq];
    };
    Shared* smem_ptr;
    if constexpr (sizeof(Shared) > 46 * 1024) {
        extern __shared__ __align__(16) unsigned char dynamic_smem[];
        smem_ptr = reinterpret_cast<Shared*>(dynamic_smem);
    } else {
        __shared__ Shared static_smem;
        smem_ptr = &static_smem;
    }
    Shared& smem = *smem_ptr;

    const int tid  = static_cast<int>(threadIdx.x);
    const int w    = tid >> 5;
    const int lane = tid & 31;
    // LPT scheduling: longest causal CTAs launch first to minimize tail-wave imbalance.
    const int col_base = (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) * Bq;
    const int h        = static_cast<int>(blockIdx.y);
    const int col      = col_base + w;

    bool active = false;
    int row = -1, first = 0, past = 0, pos = 0, end = 0, begin = 0;
    if (col < batch.n) {
        row   = batch.row(col);
        first = batch.start(row);
        if (col - first < batch.lengths[row]) {
            active = true;
            past   = batch.pos[first];
            pos    = batch.pos[col];
            end    = pos + 1;
            begin  = sliding ? max(0, end - window) : 0;
        }
    }
    if (lane == 0) {
        smem.active[w] = active ? 1 : 0;
        smem.row[w]    = row;
        smem.pos[w]    = pos;
        smem.first[w]  = first;
        smem.past[w]   = past;
    }
    __syncthreads();

    int first_a = -1, last_a = -1;
#pragma unroll
    for (int i = 0; i < Bq; ++i) {
        if (smem.active[i]) {
            if (first_a < 0) first_a = i;
            last_a = i;
        }
    }
    if (first_a < 0) return;

    const int row0     = smem.row[first_a];
    const int pos0     = smem.pos[first_a];
    const int first0   = smem.first[first_a];
    const int past0    = smem.past[first_a];
    const int pos_last = smem.pos[last_a];
    bool fast          = (((reinterpret_cast<std::uintptr_t>(data) |
                   reinterpret_cast<std::uintptr_t>(cache.k) |
                   reinterpret_cast<std::uintptr_t>(cache.v)) &
                  15U) == 0);
    if (fast) {
        for (int i = first_a; i <= last_a; ++i) {
            if (!smem.active[i] || smem.row[i] != row0 || smem.pos[i] != pos0 + (i - first_a) ||
                smem.first[i] != first0 || smem.past[i] != past0) {
                fast = false;
                break;
            }
        }
    }

    const int r = lane / 4, c = (lane % 4) * 2;
    const int head  = h * group + r;
    const auto* cur = data + std::int64_t(col) * stride;
    U a[8][4];
    if (active) {
        const auto* query = cur + head * dim;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const auto* base = query + 16 * i + c;
            a[i][0]          = load_pair(base);
            a[i][1]          = load_pair(base + 8 * dim);
            a[i][2]          = load_pair(base + 8);
            a[i][3]          = load_pair(base + 8 * dim + 8);
        }
    }

    float acc[16][4] = {};
    float m[2] = {-CUDART_INF_F, -CUDART_INF_F}, z[2] = {};

    if (!fast) {
        if (!active) return;
        attend_prefill_slow<sliding, StepK>(data, batch, cache, row, first, past, col, h, head,
                                            begin, end, a, acc, m, z);
    } else {
        const int min_begin     = sliding ? max(0, pos0 + 1 - window) : 0;
        const int max_end       = pos_last + 1;
        const int num_stages    = (max_end - min_begin + StepK - 1) / StepK;
        const int kr            = (lane & 7) + (lane >> 4) * 8;
        const int kc_off        = lane & 8;
        const int vr            = lane & 15;
        const int vc_off        = (lane >> 4) * 8;
        const int smem_row_base = sliding ? (begin - min_begin) : 0;

        const auto stage_kv = [&](int slot, int st) {
            const int stage_base = min_begin + st * StepK;
            const bool all_hist =
                (stage_base + StageKeys <= past0) &&
                (sliding ? (((stage_base & (window - 1)) + StageKeys) <= window)
                         : (StageKeys <= page && ((stage_base % page) + StageKeys) <= page));
            if (all_hist) {
                const auto offset = cache.offset<sliding>(row0, h, stage_base);
                const B* k_base   = cache.k + offset;
                const B* v_base   = reinterpret_cast<const B*>(cache.v + offset);
#pragma unroll 1
                for (int i = tid; i < TotalChunks; i += Threads) {
                    const int k_idx   = i / ChunksPerRow;
                    const int col_off = (i % ChunksPerRow) * 8;
                    const int swz_col = common::swizzle_xor_64(k_idx, col_off);
                    const auto roff   = k_idx * dim + col_off;
                    common::cp_async<16, ops::Cache::cg>(&smem.k[slot][k_idx][swz_col],
                                                         k_base + roff);
                    common::cp_async<16, ops::Cache::cg>(&smem.v[slot][k_idx][swz_col],
                                                         v_base + roff);
                }
                common::cp_commit();
                return;
            }
#pragma unroll 1
            for (int i = tid; i < TotalChunks; i += Threads) {
                const int k_idx   = i / ChunksPerRow;
                const int col_off = (i % ChunksPerRow) * 8;
                const int swz_col = common::swizzle_xor_64(k_idx, col_off);
                const int p       = min(max_end - 1, stage_base + k_idx);
                const B* k_src;
                const B* v_src;
                if (p < past0) {
                    const auto offset = cache.offset<sliding>(row0, h, p);
                    k_src             = cache.k + offset;
                    v_src             = reinterpret_cast<const B*>(cache.v + offset);
                } else {
                    k_src = data + std::int64_t(first0 + p - past0) * stride + q + h * dim;
                    v_src = k_src + kv;
                }
                common::cp_async<16, ops::Cache::cg>(&smem.k[slot][k_idx][swz_col],
                                                     k_src + col_off);
                common::cp_async<16, ops::Cache::cg>(&smem.v[slot][k_idx][swz_col],
                                                     v_src + col_off);
            }
            common::cp_commit();
        };

        const auto convert_v = [&](int slot, int st) {
            const int stage_base = min_begin + st * StepK;
            if (stage_base >= past0) return;
#pragma unroll 1
            for (int i = tid; i < TotalChunks; i += Threads) {
                const int k_idx = i / ChunksPerRow;
                const int p     = min(max_end - 1, stage_base + k_idx);
                if (p < past0) {
                    const int col_off = (i % ChunksPerRow) * 8;
                    const int swz_col = common::swizzle_xor_64(k_idx, col_off);
                    convert_fp16x8_to_bf16x8_inplace(&smem.v[slot][k_idx][swz_col]);
                }
            }
        };

        const int prefetch = min(Stages - 1, num_stages);
        for (int p = 0; p < prefetch; ++p) stage_kv(p % Stages, p);
        for (int st = 0; st < num_stages; ++st) {
            const int cur_slot = st % Stages;
            if (st + Stages - 1 < num_stages) {
                stage_kv((st + Stages - 1) % Stages, st + Stages - 1);
                if constexpr (Stages == 2)
                    common::cp_wait<1>();
                else
                    common::cp_wait<Stages - 2>();
            } else {
                common::cp_wait<0>();
            }
            convert_v(cur_slot, st);
            __syncthreads();
            if (active) {
                const int tile = begin + st * StepK;
                if (tile < end) {
                    const int stage_base   = min_begin + st * StepK;
                    const bool full_tile   = (tile + StepK <= end);
                    const int max_smem_row = (end - 1) - stage_base;
                    const B* smem_k        = &smem.k[cur_slot][0][0];
                    const B* smem_v        = &smem.v[cur_slot][0][0];

                    float logits[ScoreTiles][4] = {};
                    constexpr int KPairs        = ScoreTiles / 2;
                    constexpr int KLoads        = 8 * KPairs;
                    auto load_k = [&](int step, U* frag) {
                        const int d   = step / KPairs;
                        const int n   = (step % KPairs) * 2;
                        const int rw  = full_tile ? (smem_row_base + n * 8 + kr)
                                                  : min(max_smem_row, smem_row_base + n * 8 + kr);
                        const int col = common::swizzle_xor_64(rw, d * 16 + kc_off);
                        common::ldmatrix_x4(frag[0], frag[1], frag[2], frag[3],
                                            common::smem_addr(smem_k + rw * dim + col));
                    };
                    U k_frag[2][4];
                    load_k(0, k_frag[0]);
#pragma unroll
                    for (int step = 0; step < KLoads; ++step) {
                        const int d   = step / KPairs;
                        const int n   = (step % KPairs) * 2;
                        const int cur = step & 1;
                        if (step + 1 < KLoads) load_k(step + 1, k_frag[cur ^ 1]);
                        const U* b = k_frag[cur];
                        mma(logits[n], a[d], b[0], b[1]);
                        mma(logits[n + 1], a[d], b[2], b[3]);
                    }

                    // Pack BF162 probabilities back into logits[t][0..1] to avoid a
                    // separate prob[PVSubTiles][4] register array.
#pragma unroll
                    for (int y = 0; y < 2; ++y) {
                        float hi = m[y];
#pragma unroll
                        for (int t = 0; t < ScoreTiles; ++t) {
                            if (!full_tile) {
                                const int p0 = tile + t * 8 + c;
                                if (p0 >= end) logits[t][2 * y] = -CUDART_INF_F;
                                if (p0 + 1 >= end) logits[t][2 * y + 1] = -CUDART_INF_F;
                            }
                            hi = fmaxf(hi, fmaxf(logits[t][2 * y], logits[t][2 * y + 1]));
                        }
                        hi                   = max4(hi);
                        const float prev     = m[y];
                        const float scaled_m = hi * kPrefillScaleLog2;
                        const float rescale =
                            (hi > prev)
                                ? common::exp2_approx(__fmaf_rn(prev, kPrefillScaleLog2, -scaled_m))
                                : 1.0f;
                        m[y]      = hi;
                        float sum = 0.0f;
#pragma unroll
                        for (int t = 0; t < ScoreTiles; ++t) {
                            const float e0 = common::exp2_approx(
                                __fmaf_rn(logits[t][2 * y], kPrefillScaleLog2, -scaled_m));
                            const float e1 = common::exp2_approx(
                                __fmaf_rn(logits[t][2 * y + 1], kPrefillScaleLog2, -scaled_m));
                            sum += e0 + e1;
                            logits[t][y] = __uint_as_float(pair(e0, e1));
                        }
                        z[y] = fmaf(z[y], rescale, sum4(sum));
                        if (__any_sync(mask, rescale != 1.0f)) {
#pragma unroll
                            for (int j = 0; j < 16; ++j) {
                                acc[j][2 * y] *= rescale;
                                acc[j][2 * y + 1] *= rescale;
                            }
                        }
                    }

                    constexpr int DPairs = 8;
                    constexpr int VLoads = PVSubTiles * DPairs;
                    auto load_v = [&](int step, U* frag) {
                        const int k   = step / DPairs;
                        const int n   = (step % DPairs) * 2;
                        const int rw  = full_tile ? (smem_row_base + k * 16 + vr)
                                                  : min(max_smem_row, smem_row_base + k * 16 + vr);
                        const int col = common::swizzle_xor_64(rw, n * 8 + vc_off);
                        common::ldmatrix_x4_t(frag[0], frag[1], frag[2], frag[3],
                                              common::smem_addr(smem_v + rw * dim + col));
                    };
                    U v_frag[2][4];
                    load_v(0, v_frag[0]);
#pragma unroll
                    for (int step = 0; step < VLoads; ++step) {
                        const int k   = step / DPairs;
                        const int n   = (step % DPairs) * 2;
                        const int cur = step & 1;
                        if (step + 1 < VLoads) load_v(step + 1, v_frag[cur ^ 1]);
                        const U* v   = v_frag[cur];
                        const U p[4] = {__float_as_uint(logits[2 * k][0]),
                                        __float_as_uint(logits[2 * k][1]),
                                        __float_as_uint(logits[2 * k + 1][0]),
                                        __float_as_uint(logits[2 * k + 1][1])};
                        mma(acc[n], p, v[0], v[1]);
                        mma(acc[n + 1], p, v[2], v[3]);
                    }
                }
            }
            if (st + 1 < num_stages) __syncthreads();
        }
    }

    if (!active) return;
#pragma unroll
    for (int y = 0; y < 2; ++y) {
        const int hh      = head + 8 * y;
        const auto base   = std::int64_t(col) * queries + hh;
        const float inv_z = __frcp_rn(z[y]);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int d   = 8 * j + c;
            const auto g2 = *reinterpret_cast<const __nv_bfloat162*>(cur + gate + hh * dim + d);
            const auto o2 = __nv_bfloat162(gated(acc[j][2 * y] * inv_z, g2.x),
                                           gated(acc[j][2 * y + 1] * inv_z, g2.y));
            *reinterpret_cast<__nv_bfloat162*>(out + base * dim + d) = o2;
        }
    }
}

template <bool sliding, int Bq, int StepK, int Stages, int MinBlocks = 1>
void launch_attend_prefill(int n, const B* projected, Batch batch, KvStore cache, B* output,
                           cudaStream_t stream) {
    constexpr int StageKeys = StepK + (sliding ? Bq : 0);
    constexpr int kSmemBytes =
        Stages * 2 * StageKeys * dim * static_cast<int>(sizeof(B)) + 5 * Bq * static_cast<int>(sizeof(int));
    constexpr auto kernel = attend_prefill<sliding, Bq, StepK, Stages, MinBlocks>;
    int dyn_bytes         = 0;
    if constexpr (kSmemBytes > 46 * 1024) {
        static const bool configured = []() {
            CUDA_CHECK(cudaFuncSetAttribute(attend_prefill<sliding, Bq, StepK, Stages, MinBlocks>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            kSmemBytes));
            return true;
        }();
        (void)configured;
        dyn_bytes = kSmemBytes;
    }
    kernel<<<dim3((n + Bq - 1) / Bq, heads), Bq * 32, dyn_bytes, stream>>>(projected, batch, cache,
                                                                           output);
}

// Round-2 Flash-GQA-16:1 prefill (single contiguous sequence, 16B-aligned):
// Q resides in swizzled SMEM (frees 32 Q regs per thread), unlocking
// Bq=12/StepK=64 (192 FLOP/B, 1:1 page=64, 18.75% sliding overlap) and
// Bq=16/StepK=32 (256 FLOP/B, 4 warps/sched!) with K/V overlapped against
// Q@K and P@V. Preserves exact begin-aligned StepK softmax & chunk invariance.
template <bool sliding, int Bq, int StepK>
__global__ __launch_bounds__(Bq * 32, 1) void attend_prefill_qsmem(const B* data, Batch batch,
                                                                   KvStore cache, B* out) {
    constexpr int Threads      = Bq * 32;
    constexpr int ScoreTiles   = StepK / 8;
    constexpr int PVSubTiles   = StepK / 16;
    constexpr int StageKeys    = StepK + (sliding ? Bq : 0);
    constexpr int ChunksPerRow = dim / 8;
    constexpr int TotalChunks  = StageKeys * ChunksPerRow;

    struct alignas(16) Shared {
        B q_buf[Bq][group][dim];
        B k[StageKeys][dim];
        B v[StageKeys][dim];
    };
    extern __shared__ __align__(16) unsigned char dynamic_smem[];
    Shared& smem = *reinterpret_cast<Shared*>(dynamic_smem);

    const int tid      = static_cast<int>(threadIdx.x);
    const int w        = tid >> 5;
    const int lane     = tid & 31;
    // LPT scheduling: longest causal CTAs launch first to minimize tail-wave imbalance.
    const int col_base = (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) * Bq;
    const int h        = static_cast<int>(blockIdx.y);
    const int col      = col_base + w;
    const int valid_n  = min(batch.n, batch.lengths[0]);
    if (col_base >= valid_n) return;

    const bool active    = col < valid_n;
    const int past0      = batch.pos[0];
    const int pos0       = batch.pos[col_base];
    const int pos_last   = batch.pos[min(valid_n - 1, col_base + Bq - 1)];
    const int pos        = active ? batch.pos[col] : pos_last;
    const int end        = pos + 1;
    const int begin      = sliding ? max(0, end - window) : 0;
    const int min_begin  = sliding ? max(0, pos0 + 1 - window) : 0;
    const int max_end    = pos_last + 1;
    const int num_stages = (max_end - min_begin + StepK - 1) / StepK;

    const int r     = lane / 4;
    const int c     = (lane % 4) * 2;
    const int head  = h * group + r;
    const auto* cur = data + std::int64_t(col) * stride;

    if (active) {
        const B* q_src = cur + h * group * dim;
#pragma unroll
        for (int i = lane; i < group * ChunksPerRow; i += 32) {
            const int qr      = i / ChunksPerRow;
            const int col_off = (i % ChunksPerRow) * 8;
            const int swz_col = common::swizzle_xor_64(qr, col_off);
            common::cp_async<16, ops::Cache::cg>(&smem.q_buf[w][qr][swz_col],
                                                 q_src + qr * dim + col_off);
        }
    }

    auto stage_plane = [&](auto& dst, bool is_v, int stage_base) {
        const bool all_hist =
            (stage_base + StageKeys <= past0) &&
            (sliding ? (((stage_base & (window - 1)) + StageKeys) <= window)
                     : (StageKeys <= page && ((stage_base % page) + StageKeys) <= page));
        if (all_hist) {
            const auto offset = cache.offset<sliding>(0, h, stage_base);
            const B* base =
                is_v ? reinterpret_cast<const B*>(cache.v + offset) : (cache.k + offset);
#pragma unroll
            for (int i = tid; i < TotalChunks; i += Threads) {
                const int k_idx   = i / ChunksPerRow;
                const int col_off = (i % ChunksPerRow) * 8;
                const int swz_col = common::swizzle_xor_64(k_idx, col_off);
                common::cp_async<16, ops::Cache::cg>(&dst[k_idx][swz_col], base + (i << 3));
            }
            return;
        }
#pragma unroll
        for (int i = tid; i < TotalChunks; i += Threads) {
            const int k_idx   = i / ChunksPerRow;
            const int col_off = (i % ChunksPerRow) * 8;
            const int swz_col = common::swizzle_xor_64(k_idx, col_off);
            const int p       = min(max_end - 1, stage_base + k_idx);
            const B* src;
            if (p < past0) {
                const auto offset = cache.offset<sliding>(0, h, p);
                src = is_v ? reinterpret_cast<const B*>(cache.v + offset) : (cache.k + offset);
            } else {
                src = data + std::int64_t(p - past0) * stride + q + h * dim + (is_v ? kv : 0);
            }
            common::cp_async<16, ops::Cache::cg>(&dst[k_idx][swz_col], src + col_off);
        }
    };

    auto convert_v = [&](int stage_base) {
        if (stage_base >= past0) return;
        if (stage_base + StageKeys <= past0) {
#pragma unroll
            for (int i = tid; i < TotalChunks; i += Threads) {
                const int k_idx   = i / ChunksPerRow;
                const int col_off = (i % ChunksPerRow) * 8;
                const int swz_col = common::swizzle_xor_64(k_idx, col_off);
                convert_fp16x8_to_bf16x8_inplace(&smem.v[k_idx][swz_col]);
            }
        } else {
#pragma unroll
            for (int i = tid; i < TotalChunks; i += Threads) {
                const int k_idx = i / ChunksPerRow;
                const int p     = min(max_end - 1, stage_base + k_idx);
                if (p < past0) {
                    const int col_off = (i % ChunksPerRow) * 8;
                    const int swz_col = common::swizzle_xor_64(k_idx, col_off);
                    convert_fp16x8_to_bf16x8_inplace(&smem.v[k_idx][swz_col]);
                }
            }
        }
    };

    if (num_stages > 0) stage_plane(smem.k, false, min_begin);
    common::cp_commit();

    float acc[16][4]        = {};
    float m[2]              = {-CUDART_INF_F, -CUDART_INF_F};
    float z[2]              = {};
    const int qr            = (lane & 7) + (lane & 8);
    const int qc_off        = (lane >> 4) * 8;
    const int kr            = (lane & 7) + (lane >> 4) * 8;
    const int kc_off        = lane & 8;
    const int vr            = lane & 15;
    const int vc_off        = (lane >> 4) * 8;
    const int smem_row_base = sliding ? (begin - min_begin) : 0;

    common::cp_wait<0>();
    __syncthreads();

    for (int st = 0; st < num_stages; ++st) {
        const int stage_base = min_begin + st * StepK;
        stage_plane(smem.v, true, stage_base);
        common::cp_commit();

        const int tile       = begin + st * StepK;
        const bool has_work  = active && (tile < end);
        const bool full_tile = (tile + StepK <= end);
        const int max_srow   = (end - 1) - stage_base;
        U prob[PVSubTiles][4];
        if (has_work) {
            float logits[ScoreTiles][4] = {};
            constexpr int KPairs        = ScoreTiles / 2;
            const B* smem_k             = &smem.k[0][0];
            auto load_q = [&](int d, U* qa) {
                const int col_swz = common::swizzle_xor_64(qr, d * 16 + qc_off);
                common::ldmatrix_x4(qa[0], qa[1], qa[2], qa[3],
                                    common::smem_addr(&smem.q_buf[w][qr][col_swz]));
            };
            auto load_k_pair = [&](int d, int n, U* kb) {
                const int rw      = full_tile ? (smem_row_base + n * 8 + kr)
                                              : min(max_srow, smem_row_base + n * 8 + kr);
                const int col_swz = common::swizzle_xor_64(rw, d * 16 + kc_off);
                common::ldmatrix_x4(kb[0], kb[1], kb[2], kb[3],
                                    common::smem_addr(smem_k + rw * dim + col_swz));
            };
            U q_frag[2][4];
            U k_frag[2][4];
            load_q(0, q_frag[0]);
            load_k_pair(0, 0, k_frag[0]);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                if (d + 1 < 8) load_q(d + 1, q_frag[(d & 1) ^ 1]);
#pragma unroll
                for (int p = 0; p < KPairs; ++p) {
                    const int step = d * KPairs + p;
                    const int cur  = step & 1;
                    if (step + 1 < 8 * KPairs) {
                        const int nd = (step + 1) / KPairs;
                        const int nn = ((step + 1) % KPairs) * 2;
                        load_k_pair(nd, nn, k_frag[cur ^ 1]);
                    }
                    const U* kb = k_frag[cur];
                    mma(logits[p * 2], q_frag[d & 1], kb[0], kb[1]);
                    mma(logits[p * 2 + 1], q_frag[d & 1], kb[2], kb[3]);
                }
            }

#pragma unroll
            for (int y = 0; y < 2; ++y) {
                float hi = m[y];
#pragma unroll
                for (int t = 0; t < ScoreTiles; ++t) {
                    if (!full_tile) {
                        const int p0 = tile + t * 8 + c;
                        if (p0 >= end) logits[t][2 * y] = -CUDART_INF_F;
                        if (p0 + 1 >= end) logits[t][2 * y + 1] = -CUDART_INF_F;
                    }
                    hi = fmaxf(hi, fmaxf(logits[t][2 * y], logits[t][2 * y + 1]));
                }
                hi                   = max4(hi);
                const float prev     = m[y];
                const float scaled_m = hi * kPrefillScaleLog2;
                const float rescale =
                    (hi > prev)
                        ? common::exp2_approx(__fmaf_rn(prev, kPrefillScaleLog2, -scaled_m))
                        : 1.0f;
                m[y]      = hi;
                float sum = 0.0f;
#pragma unroll
                for (int t = 0; t < ScoreTiles; ++t) {
                    const float e0 = common::exp2_approx(
                        __fmaf_rn(logits[t][2 * y], kPrefillScaleLog2, -scaled_m));
                    const float e1 = common::exp2_approx(
                        __fmaf_rn(logits[t][2 * y + 1], kPrefillScaleLog2, -scaled_m));
                    sum += e0 + e1;
                    prob[t >> 1][((t & 1) << 1) + y] = pair(e0, e1);
                }
                z[y] = fmaf(z[y], rescale, sum4(sum));
                if (__any_sync(mask, rescale != 1.0f)) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        acc[j][2 * y] *= rescale;
                        acc[j][2 * y + 1] *= rescale;
                    }
                }
            }
        }

        common::cp_wait<0>();
        convert_v(stage_base);
        __syncthreads();
        if (st + 1 < num_stages) {
            stage_plane(smem.k, false, stage_base + StepK);
            common::cp_commit();
        }
        if (has_work) {
            const B* smem_v      = &smem.v[0][0];
            constexpr int DPairs = 8;
            constexpr int VLoads = PVSubTiles * DPairs;
            auto load_v = [&](int step, U* frag) {
                const int k       = step / DPairs;
                const int n       = (step % DPairs) * 2;
                const int rw      = full_tile ? (smem_row_base + k * 16 + vr)
                                              : min(max_srow, smem_row_base + k * 16 + vr);
                const int col_swz = common::swizzle_xor_64(rw, n * 8 + vc_off);
                common::ldmatrix_x4_t(frag[0], frag[1], frag[2], frag[3],
                                      common::smem_addr(smem_v + rw * dim + col_swz));
            };
            U v_frag[2][4];
            load_v(0, v_frag[0]);
#pragma unroll
            for (int step = 0; step < VLoads; ++step) {
                const int k   = step / DPairs;
                const int n   = (step % DPairs) * 2;
                const int cur = step & 1;
                if (step + 1 < VLoads) load_v(step + 1, v_frag[cur ^ 1]);
                const U* v = v_frag[cur];
                mma(acc[n], prob[k], v[0], v[1]);
                mma(acc[n + 1], prob[k], v[2], v[3]);
            }
        }
        if (st + 1 < num_stages) {
            common::cp_wait<0>();
            __syncthreads();
        }
    }

    if (!active) return;
#pragma unroll
    for (int y = 0; y < 2; ++y) {
        const int hh      = head + 8 * y;
        const auto base   = std::int64_t(col) * queries + hh;
        const float inv_z = __frcp_rn(z[y]);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int d   = 8 * j + c;
            const auto g2 = *reinterpret_cast<const __nv_bfloat162*>(cur + gate + hh * dim + d);
            const auto o2 = __nv_bfloat162(gated(acc[j][2 * y] * inv_z, g2.x),
                                           gated(acc[j][2 * y + 1] * inv_z, g2.y));
            *reinterpret_cast<__nv_bfloat162*>(out + base * dim + d) = o2;
        }
    }
}

template <bool sliding, int Bq, int StepK>
void launch_attend_prefill_qsmem(int n, const B* projected, Batch batch, KvStore cache, B* output,
                                 cudaStream_t stream) {
    constexpr int StageKeys  = StepK + (sliding ? Bq : 0);
    constexpr int kSmemBytes = (Bq * group * dim + 2 * StageKeys * dim) * static_cast<int>(sizeof(B));
    static const bool configured = []() {
        CUDA_CHECK(cudaFuncSetAttribute(attend_prefill_qsmem<sliding, Bq, StepK>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
        return true;
    }();
    (void)configured;
    attend_prefill_qsmem<sliding, Bq, StepK>
        <<<dim3((n + Bq - 1) / Bq, heads), Bq * 32, kSmemBytes, stream>>>(projected, batch, cache,
                                                                          output);
}

// Round-3 Flash-GQA-16:1 prefill (single contiguous 16B-aligned sequence):
// Q resides in swizzled SMEM (48 KiB for Bq=12, 32 KiB for Bq=8) paired with
// 3 staggered K/V ping-pong slots (3 x 16 KiB = 48 KiB global, 96 KiB total <= 99 KiB).
// Keeps 2 cp.async planes in flight across Q@K and P@V with cp_wait<1>(),
// eliminating the single-stage load stalls that caused CFG=3's bimodal global medians.
// Supports Split-KV across global StepK=64 stages when small T runs on a long prefix.
template <bool sliding, int Bq, int StepK, bool split>
__global__ __launch_bounds__(Bq * 32, 1) void attend_prefill_qsmem_pp3(const B* data, Batch batch,
                                                                       KvStore cache, int parts,
                                                                       float* scratch, B* out) {
    constexpr int Threads      = Bq * 32;
    constexpr int ScoreTiles   = StepK / 8;
    constexpr int PVSubTiles   = StepK / 16;
    constexpr int StageKeys    = StepK + (sliding ? Bq : 0);
    constexpr int ChunksPerRow = dim / 8;
    constexpr int TotalChunks  = StageKeys * ChunksPerRow;

    struct alignas(16) Shared {
        B q_buf[Bq][group][dim];
        B kv[3][StageKeys][dim];
    };
    static_assert(sizeof(Shared) <= 101376,
                  "attend_prefill_qsmem_pp3 exceeds sm_120a 99 KiB dynamic SMEM");
    extern __shared__ __align__(16) unsigned char dynamic_smem[];
    Shared& smem = *reinterpret_cast<Shared*>(dynamic_smem);

    const int tid      = static_cast<int>(threadIdx.x);
    const int w        = tid >> 5;
    const int lane     = tid & 31;
    // LPT scheduling: longest causal CTAs launch first to minimize tail-wave imbalance.
    const int col_base = (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) * Bq;
    const int h        = static_cast<int>(blockIdx.y);
    const int part     = split ? static_cast<int>(blockIdx.z) : 0;
    const int col      = col_base + w;
    const int valid_n  = min(batch.n, batch.lengths[0]);
    if (col_base >= valid_n) return;

    const bool active      = col < valid_n;
    const int past0        = batch.pos[0];
    const int pos0         = batch.pos[col_base];
    const int pos_last     = batch.pos[min(valid_n - 1, col_base + Bq - 1)];
    const int pos          = active ? batch.pos[col] : pos_last;
    const int end          = pos + 1;
    const int begin        = sliding ? max(0, end - window) : 0;
    const int min_begin    = sliding ? max(0, pos0 + 1 - window) : 0;
    const int max_end      = pos_last + 1;
    const int total_stages = (max_end - min_begin + StepK - 1) / StepK;
    const int st_begin     = split ? ((total_stages * part) / parts) : 0;
    const int st_end       = split ? ((total_stages * (part + 1)) / parts) : total_stages;
    const int num_stages   = st_end - st_begin;

    const int r     = lane / 4;
    const int c     = (lane % 4) * 2;
    const int head  = h * group + r;
    const auto* cur = data + std::int64_t(col) * stride;

    if (num_stages <= 0) {
        if constexpr (split) {
            if (active && c == 0) {
#pragma unroll
                for (int y = 0; y < 2; ++y) {
                    const int hh    = head + 8 * y;
                    const auto base = std::int64_t(col) * queries + hh;
                    auto* dest      = scratch + (base * parts + part) * partial_stride;
                    dest[dim]       = -CUDART_INF_F;
                    dest[dim + 1]   = 0.f;
                }
            }
        }
        return;
    }

    if (active) {
        const B* q_src = cur + h * group * dim;
#pragma unroll
        for (int i = lane; i < group * ChunksPerRow; i += 32) {
            const int qr      = i / ChunksPerRow;
            const int col_off = (i % ChunksPerRow) * 8;
            const int swz_col = common::swizzle_xor_64(qr, col_off);
            common::cp_async<16, ops::Cache::cg>(&smem.q_buf[w][qr][swz_col],
                                                 q_src + qr * dim + col_off);
        }
    }
    common::cp_commit();

    auto stage_plane = [&](int slot, bool is_v, int stage_base) {
        B(*dst)[dim]        = smem.kv[slot];
        const bool all_hist =
            (stage_base + StageKeys <= past0) &&
            (sliding ? (((stage_base & (window - 1)) + StageKeys) <= window)
                     : (StageKeys <= page && ((stage_base % page) + StageKeys) <= page));
        if (all_hist) {
            const auto offset = cache.offset<sliding>(0, h, stage_base);
            const B* base =
                is_v ? reinterpret_cast<const B*>(cache.v + offset) : (cache.k + offset);
#pragma unroll 1
            for (int i = tid; i < TotalChunks; i += Threads) {
                const int k_idx   = i / ChunksPerRow;
                const int col_off = (i % ChunksPerRow) * 8;
                const int swz_col = common::swizzle_xor_64(k_idx, col_off);
                common::cp_async<16, ops::Cache::cg>(&dst[k_idx][swz_col], base + (i << 3));
            }
            return;
        }
#pragma unroll 1
        for (int i = tid; i < TotalChunks; i += Threads) {
            const int k_idx   = i / ChunksPerRow;
            const int col_off = (i % ChunksPerRow) * 8;
            const int swz_col = common::swizzle_xor_64(k_idx, col_off);
            const int p       = min(max_end - 1, stage_base + k_idx);
            const B* src;
            if (p < past0) {
                const auto offset = cache.offset<sliding>(0, h, p);
                src = is_v ? reinterpret_cast<const B*>(cache.v + offset) : (cache.k + offset);
            } else {
                src = data + std::int64_t(p - past0) * stride + q + h * dim + (is_v ? kv : 0);
            }
            common::cp_async<16, ops::Cache::cg>(&dst[k_idx][swz_col], src + col_off);
        }
    };

    auto convert_v = [&](int slot, int stage_base) {
        if (stage_base >= past0) return;
        B(*dst)[dim] = smem.kv[slot];
        if (stage_base + StageKeys <= past0) {
#pragma unroll 1
            for (int i = tid; i < TotalChunks; i += Threads) {
                const int k_idx   = i / ChunksPerRow;
                const int col_off = (i % ChunksPerRow) * 8;
                const int swz_col = common::swizzle_xor_64(k_idx, col_off);
                convert_fp16x8_to_bf16x8_inplace(&dst[k_idx][swz_col]);
            }
        } else {
#pragma unroll 1
            for (int i = tid; i < TotalChunks; i += Threads) {
                const int k_idx = i / ChunksPerRow;
                const int p     = min(max_end - 1, stage_base + k_idx);
                if (p < past0) {
                    const int col_off = (i % ChunksPerRow) * 8;
                    const int swz_col = common::swizzle_xor_64(k_idx, col_off);
                    convert_fp16x8_to_bf16x8_inplace(&dst[k_idx][swz_col]);
                }
            }
        }
    };

    const int first_stage_base = min_begin + st_begin * StepK;
    stage_plane(0, false, first_stage_base);
    common::cp_commit();
    stage_plane(1, true, first_stage_base);
    common::cp_commit();

    float acc[16][4]        = {};
    float m[2]              = {-CUDART_INF_F, -CUDART_INF_F};
    float z[2]              = {};
    const int qr            = (lane & 7) + (lane & 8);
    const int qc_off        = (lane >> 4) * 8;
    const int kr            = (lane & 7) + (lane >> 4) * 8;
    const int kc_off        = lane & 8;
    const int vr            = lane & 15;
    const int vc_off        = (lane >> 4) * 8;
    const int smem_row_base = sliding ? (begin - min_begin) : 0;

    // Wait for Q and K[0]; V[0] stays in flight in slot 1.
    common::cp_wait<1>();
    __syncthreads();

    int k_slot = 0, v_slot = 1, next_slot = 2;
    for (int i = 0; i < num_stages; ++i) {
        const int st         = st_begin + i;
        const int stage_base = min_begin + st * StepK;
        const bool has_next  = (i + 1 < num_stages);
        if (has_next) {
            stage_plane(next_slot, false, stage_base + StepK);
            common::cp_commit();
        }

        const int tile       = begin + st * StepK;
        const bool has_work  = active && (tile < end);
        const bool full_tile = (tile + StepK <= end);
        const int max_srow   = (end - 1) - stage_base;
        U prob[PVSubTiles][4];
        if (has_work) {
            float logits[ScoreTiles][4] = {};
            constexpr int KPairs        = ScoreTiles / 2;
            const B* smem_k             = &smem.kv[k_slot][0][0];
            auto load_q = [&](int d, U* qa) {
                const int col_swz = common::swizzle_xor_64(qr, d * 16 + qc_off);
                common::ldmatrix_x4(qa[0], qa[1], qa[2], qa[3],
                                    common::smem_addr(&smem.q_buf[w][qr][col_swz]));
            };
            auto load_k_pair = [&](int d, int n, U* kb) {
                const int rw      = full_tile ? (smem_row_base + n * 8 + kr)
                                              : min(max_srow, smem_row_base + n * 8 + kr);
                const int col_swz = common::swizzle_xor_64(rw, d * 16 + kc_off);
                common::ldmatrix_x4(kb[0], kb[1], kb[2], kb[3],
                                    common::smem_addr(smem_k + rw * dim + col_swz));
            };
            U q_frag[2][4];
            U k_frag[2][4];
            load_q(0, q_frag[0]);
            load_k_pair(0, 0, k_frag[0]);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                if (d + 1 < 8) load_q(d + 1, q_frag[(d & 1) ^ 1]);
#pragma unroll
                for (int p = 0; p < KPairs; ++p) {
                    const int step = d * KPairs + p;
                    const int cur  = step & 1;
                    if (step + 1 < 8 * KPairs) {
                        const int nd = (step + 1) / KPairs;
                        const int nn = ((step + 1) % KPairs) * 2;
                        load_k_pair(nd, nn, k_frag[cur ^ 1]);
                    }
                    const U* kb = k_frag[cur];
                    mma(logits[p * 2], q_frag[d & 1], kb[0], kb[1]);
                    mma(logits[p * 2 + 1], q_frag[d & 1], kb[2], kb[3]);
                }
            }

#pragma unroll
            for (int y = 0; y < 2; ++y) {
                float hi = m[y];
#pragma unroll
                for (int t = 0; t < ScoreTiles; ++t) {
                    if (!full_tile) {
                        const int p0 = tile + t * 8 + c;
                        if (p0 >= end) logits[t][2 * y] = -CUDART_INF_F;
                        if (p0 + 1 >= end) logits[t][2 * y + 1] = -CUDART_INF_F;
                    }
                    hi = fmaxf(hi, fmaxf(logits[t][2 * y], logits[t][2 * y + 1]));
                }
                hi                   = max4(hi);
                const float prev     = m[y];
                const float scaled_m = hi * kPrefillScaleLog2;
                const float rescale =
                    (hi > prev)
                        ? common::exp2_approx(__fmaf_rn(prev, kPrefillScaleLog2, -scaled_m))
                        : 1.0f;
                m[y]      = hi;
                float sum = 0.0f;
#pragma unroll
                for (int t = 0; t < ScoreTiles; ++t) {
                    const float e0 = common::exp2_approx(
                        __fmaf_rn(logits[t][2 * y], kPrefillScaleLog2, -scaled_m));
                    const float e1 = common::exp2_approx(
                        __fmaf_rn(logits[t][2 * y + 1], kPrefillScaleLog2, -scaled_m));
                    sum += e0 + e1;
                    prob[t >> 1][((t & 1) << 1) + y] = pair(e0, e1);
                }
                z[y] = fmaf(z[y], rescale, sum4(sum));
                if (__any_sync(mask, rescale != 1.0f)) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        acc[j][2 * y] *= rescale;
                        acc[j][2 * y + 1] *= rescale;
                    }
                }
            }
        }

        // Wait for V[st]; K[st+1] stays in flight in next_slot when has_next.
        if (has_next)
            common::cp_wait<1>();
        else
            common::cp_wait<0>();
        convert_v(v_slot, stage_base);
        __syncthreads();
        // All warps finished reading K[st] from k_slot -> reuse k_slot for V[st+1].
        if (has_next) {
            stage_plane(k_slot, true, stage_base + StepK);
            common::cp_commit();
        }
        if (has_work) {
            const B* smem_v      = &smem.kv[v_slot][0][0];
            constexpr int DPairs = 8;
            constexpr int VLoads = PVSubTiles * DPairs;
            auto load_v = [&](int step, U* frag) {
                const int k       = step / DPairs;
                const int n       = (step % DPairs) * 2;
                const int rw      = full_tile ? (smem_row_base + k * 16 + vr)
                                              : min(max_srow, smem_row_base + k * 16 + vr);
                const int col_swz = common::swizzle_xor_64(rw, n * 8 + vc_off);
                common::ldmatrix_x4_t(frag[0], frag[1], frag[2], frag[3],
                                      common::smem_addr(smem_v + rw * dim + col_swz));
            };
            U v_frag[2][4];
            load_v(0, v_frag[0]);
#pragma unroll
            for (int step = 0; step < VLoads; ++step) {
                const int k   = step / DPairs;
                const int n   = (step % DPairs) * 2;
                const int cur = step & 1;
                if (step + 1 < VLoads) load_v(step + 1, v_frag[cur ^ 1]);
                const U* v = v_frag[cur];
                mma(acc[n], prob[k], v[0], v[1]);
                mma(acc[n + 1], prob[k], v[2], v[3]);
            }
        }
        if (has_next) {
            // Wait for K[st+1] in next_slot; V[st+1] stays in flight in k_slot.
            common::cp_wait<1>();
            __syncthreads();
            const int prev_k = k_slot;
            k_slot           = next_slot;
            next_slot        = v_slot;
            v_slot           = prev_k;
        }
    }

    if (!active) return;
#pragma unroll
    for (int y = 0; y < 2; ++y) {
        const int hh    = head + 8 * y;
        const auto base = std::int64_t(col) * queries + hh;
        if constexpr (split) {
            auto* dest = scratch + (base * parts + part) * partial_stride;
            if (c == 0) {
                dest[dim]     = (m[y] == -CUDART_INF_F) ? -CUDART_INF_F : (m[y] * kPrefillScaleLog2);
                dest[dim + 1] = z[y];
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                dest[8 * j + c]     = acc[j][2 * y];
                dest[8 * j + c + 1] = acc[j][2 * y + 1];
            }
        } else {
            const float inv_z = __frcp_rn(z[y]);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int d   = 8 * j + c;
                const auto g2 = *reinterpret_cast<const __nv_bfloat162*>(cur + gate + hh * dim + d);
                const auto o2 = __nv_bfloat162(gated(acc[j][2 * y] * inv_z, g2.x),
                                               gated(acc[j][2 * y + 1] * inv_z, g2.y));
                *reinterpret_cast<__nv_bfloat162*>(out + base * dim + d) = o2;
            }
        }
    }
}

template <bool sliding, int Bq, int StepK, bool split>
void launch_attend_prefill_qsmem_pp3(int n, const B* projected, Batch batch, KvStore cache,
                                     int parts, float* scratch, B* output, cudaStream_t stream) {
    constexpr int StageKeys  = StepK + (sliding ? Bq : 0);
    constexpr int kSmemBytes = (Bq * group * dim + 3 * StageKeys * dim) * static_cast<int>(sizeof(B));
    static const bool configured = []() {
        CUDA_CHECK(cudaFuncSetAttribute(attend_prefill_qsmem_pp3<sliding, Bq, StepK, split>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
        return true;
    }();
    (void)configured;
    attend_prefill_qsmem_pp3<sliding, Bq, StepK, split>
        <<<dim3((n + Bq - 1) / Bq, heads, split ? parts : 1), Bq * 32, kSmemBytes, stream>>>(
            projected, batch, cache, parts, scratch, output);
}

int choose_prefill_split_parts(int n, int q_head_ctas, int pitch) {
    static const int sms = []() {
        int count = 0;
        if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess ||
            count <= 0) {
            return 188;
        }
        return count;
    }();
    const std::size_t per_part =
        std::size_t(n) * queries * partial_stride * sizeof(float);
    constexpr std::size_t kMaxSplitBytes = std::size_t(36) * 1024 * 1024;
    const int cap_mem = static_cast<int>(kMaxSplitBytes / per_part);
    const int cap_kv  = std::max(1, pitch / 16);
    const int cap     = std::min({16, cap_mem, cap_kv});
    if (cap <= 1 || q_head_ctas >= sms) return 1;
    // Minimize wave-quantized runtime ceil(q_head_ctas * p / sms) / p while
    // requiring >=10% net wave improvement per step to justify merge & scratch.
    int best_p    = 1;
    double best_t = 1.0;
    for (int p = 2; p <= cap; ++p) {
        const int ctas  = q_head_ctas * p;
        const int waves = (ctas + sms - 1) / sms;
        const double t  = static_cast<double>(waves) / static_cast<double>(p);
        if (t < best_t * 0.90) {
            best_t = t;
            best_p = p;
        }
    }
    return best_p;
}

__global__ void merge(const B* data, Batch batch, int parts, const float* scratch, B* out) {
    const int head = blockIdx.x, col = head / queries, d = threadIdx.x;
    const int row = batch.row(col);
    if (col - batch.start(row) >= batch.lengths[row]) return;
    const auto* src = scratch + head * parts * partial_stride;
    __shared__ float weights[128];
    __shared__ float denom;
    if (d < 32) {
        float m = -CUDART_INF_F;
        for (int i = d; i < parts; i += 32) m = fmaxf(m, src[i * partial_stride + dim]);
#pragma unroll
        for (int delta = 16; delta; delta >>= 1) m = fmaxf(m, __shfl_xor_sync(mask, m, delta));
        float z = 0;
        for (int i = d; i < parts; i += 32) {
            const float p_m = src[i * partial_stride + dim];
            const float a   = p_m == -CUDART_INF_F ? 0.f : exp2f(p_m - m);
            weights[i]      = a;
            if (a != 0.f) z = fmaf(a, src[i * partial_stride + dim + 1], z);
        }
#pragma unroll
        for (int delta = 16; delta; delta >>= 1) z += __shfl_xor_sync(mask, z, delta);
        if (d == 0) denom = z;
    }
    __syncthreads();
    float x = 0;
    for (int i = 0; i < parts; ++i)
        if (weights[i] != 0.f) x = fmaf(weights[i], src[i * partial_stride + d], x);
    out[head * dim + d] = gated(x / denom, data[col * stride + gate + (head % queries) * dim + d]);
}

template <bool sliding, bool pending, bool commit>
__global__ void publish(const B* data, Batch batch, KvStore cache, B* keys, B* values) {
    const int col = blockIdx.x, d = threadIdx.x;
    const int row = batch.row(col), local = col - batch.start(row);
    if (local >= batch.lengths[row]) return;
    if constexpr (sliding && !pending)
        if (local + window < batch.lengths[row]) return;
    const auto i = std::int64_t(col) * kv + d;
    B k, v;
    if constexpr (commit) {
        k = keys[i];
        v = values[i];
    } else {
        const auto j = std::int64_t(col) * stride + q + d;
        k            = data[j];
        v            = data[j + kv];
    }
    if constexpr (pending) {
        keys[i]   = k;
        values[i] = v;
    } else {
        const auto off = cache.offset<sliding>(row, d / dim, batch.pos[col]) + d % dim;
        cache.k[off]   = k;
        cache.v[off]   = __float2half_rn(float(v));
    }
}

// Multi-token shared-KV split decode: up to 8 verify tokens in the same row
// cooperate to load each historical K/V token once into double-buffered SMEM
// (up to 8x less global KV traffic during DFlash2 verification) while executing
// the exact same per-query 16-key MMA and online softmax order as attend<>.
template <bool sliding>
__global__ __launch_bounds__(256, 1) void attend_decode_grouped(const B* data, Batch batch,
                                                                KvStore cache, int parts,
                                                                float* scratch) {
    constexpr int Bq         = 8;
    constexpr int StageKeys  = sliding ? 40 : 32;
    constexpr int SmemStride = dim + 8;

    struct alignas(16) Shared {
        B k[2][StageKeys][SmemStride];
        B v[2][StageKeys][SmemStride];
        std::uint8_t hist[2][StageKeys];
        int work[Bq];
        int pos[Bq];
        int end[Bq];
        int tb[Bq];
        int te[Bq];
    };
    __shared__ Shared smem;

    const int tid          = static_cast<int>(threadIdx.x);
    const int w            = tid >> 5;
    const int lane         = tid & 31;
    const int r            = lane / 4;
    const int c            = (lane % 4) * 2;
    const int width_groups = (batch.width + Bq - 1) / Bq;
    const int row          = static_cast<int>(blockIdx.x) / width_groups;
    const int wg           = static_cast<int>(blockIdx.x) % width_groups;
    const int h            = static_cast<int>(blockIdx.y);
    const int part         = static_cast<int>(blockIdx.z);
    const int local        = wg * Bq + w;
    const int first        = row * batch.width;
    const int col          = first + local;
    const int head         = h * group + r;

    bool active   = local < batch.width && local < batch.lengths[row];
    bool has_work = false;
    int past = 0, pos = 0, end = 0, tile_begin = 0, tile_end = 0;
    if (active) {
        past             = batch.pos[first];
        pos              = batch.pos[col];
        end              = pos + 1;
        const int begin  = sliding ? max(0, end - window) : 0;
        const int tiles  = (end - begin + 15) / 16;
        tile_begin       = begin + 16 * (tiles * part / parts);
        tile_end         = begin + 16 * (tiles * (part + 1) / parts);
        has_work         = tile_begin < tile_end;
        if (!has_work && c == 0) {
#pragma unroll
            for (int y = 0; y < 2; ++y) {
                const int hh    = head + 8 * y;
                const auto base = std::int64_t(col) * queries + hh;
                auto* dest      = scratch + (base * parts + part) * partial_stride;
                dest[dim]       = -CUDART_INF_F;
                dest[dim + 1]   = 0.f;
            }
        }
    }
    if (lane == 0) {
        smem.work[w] = has_work ? 1 : 0;
        smem.pos[w]  = pos;
        smem.end[w]  = end;
        smem.tb[w]   = tile_begin;
        smem.te[w]   = tile_end;
    }
    __syncthreads();

    int first_w = -1, last_w = -1;
    int min_tb = INT_MAX, max_tb = 0, max_te = 0, max_end = 0;
#pragma unroll
    for (int i = 0; i < Bq; ++i) {
        if (smem.work[i]) {
            if (first_w < 0) first_w = i;
            last_w  = i;
            min_tb  = min(min_tb, smem.tb[i]);
            max_tb  = max(max_tb, smem.tb[i]);
            max_te  = max(max_te, smem.te[i]);
            max_end = max(max_end, smem.end[i]);
        }
    }
    if (first_w < 0) return;

    const int pos0 = smem.pos[first_w];
    bool fast      = (((reinterpret_cast<std::uintptr_t>(data) |
                   reinterpret_cast<std::uintptr_t>(cache.k) |
                   reinterpret_cast<std::uintptr_t>(cache.v)) &
                  15U) == 0) &&
                ((max_tb - min_tb) <= (sliding ? 23 : 16));
    if (fast) {
        for (int i = first_w; i <= last_w; ++i) {
            if (!smem.work[i] || smem.pos[i] != pos0 + (i - first_w)) {
                fast = false;
                break;
            }
        }
    }

    U a[8][4];
    if (has_work) {
        const auto* query = data + std::int64_t(col) * stride + head * dim;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const auto* base = query + 16 * i + c;
            a[i][0]          = load_pair(base);
            a[i][1]          = load_pair(base + 8 * dim);
            a[i][2]          = load_pair(base + 8);
            a[i][3]          = load_pair(base + 8 * dim + 8);
        }
    }

    float acc[16][4] = {};
    float m[2] = {-CUDART_INF_F, -CUDART_INF_F}, z[2] = {};

    if (!fast) {
        if (!has_work) return;
        for (int tile = tile_begin; tile < tile_end; tile += 16) {
            float logits[2][4] = {};
            const B* values[2];
            bool historical[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int p = min(end - 1, tile + 8 * j + r);
                const B* keys;
                historical[j] = p < past;
                if (historical[j]) {
                    const auto offset = cache.offset<sliding>(row, h, p);
                    keys              = cache.k + offset;
                    values[j]         = reinterpret_cast<const B*>(cache.v + offset);
                } else {
                    keys      = data + std::int64_t(first + p - past) * stride + q + h * dim;
                    values[j] = keys + kv;
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const B* k = keys + 16 * i + c;
                    mma(logits[j], a[i], load_pair(k), load_pair(k + 8));
                }
            }
            U prob[4];
#pragma unroll
            for (int y = 0; y < 2; ++y) {
                float scores[4];
                float hi = m[y];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int p = tile + (j / 2) * 8 + c + (j & 1);
                    scores[j]   = p < end ? logits[j / 2][2 * y + (j & 1)] *
                                                (1.44269504089f * 0.08838834765f)
                                          : -CUDART_INF_F;
                    hi          = fmaxf(hi, scores[j]);
                }
                hi                  = max4(hi);
                const float rescale = exp2f(m[y] - hi);
                m[y]                = hi;
                float sum           = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    scores[j] = exp2f(scores[j] - hi);
                    sum += scores[j];
                }
                z[y] = fmaf(z[y], rescale, sum4(sum));
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    acc[j][2 * y] *= rescale;
                    acc[j][2 * y + 1] *= rescale;
                }
                prob[y]     = pair(scores[0], scores[1]);
                prob[2 + y] = pair(scores[2], scores[3]);
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int d = 8 * j + c;
                const U v0  = transpose(value_pair(values[0] + d, historical[0]));
                const U v1  = transpose(value_pair(values[1] + d, historical[1]));
                mma(acc[j], prob, v0, v1);
            }
        }
    } else {
        const int past0 = batch.pos[first];
        const int step_k =
            sliding ? ((max_tb - min_tb <= 7) ? 32 : 16) : ((max_tb == min_tb) ? 32 : 16);
        const int subs       = step_k >> 4;
        const int num_stages = (max_te - min_tb + step_k - 1) / step_k;
        const int row_iter   = tid >> 4;
        const int chunk      = tid & 15;
        const int col_off    = chunk * 8;

        const auto stage_kv = [&](int slot, int st) {
            const int stage_base = min_tb + st * step_k;
#pragma unroll
            for (int k0 = 0; k0 < StageKeys; k0 += 16) {
                const int k_idx = k0 + row_iter;
                if (k_idx < StageKeys) {
                    const int p     = min(max_end - 1, stage_base + k_idx);
                    const bool hist = p < past0;
                    const B* k_src;
                    const B* v_src;
                    if (hist) {
                        const auto offset = cache.offset<sliding>(row, h, p);
                        k_src             = cache.k + offset;
                        v_src             = reinterpret_cast<const B*>(cache.v + offset);
                    } else {
                        k_src = data + std::int64_t(first + p - past0) * stride + q + h * dim;
                        v_src = k_src + kv;
                    }
                    common::cp_async<16, ops::Cache::cg>(&smem.k[slot][k_idx][col_off],
                                                         k_src + col_off);
                    common::cp_async<16, ops::Cache::cg>(&smem.v[slot][k_idx][col_off],
                                                         v_src + col_off);
                    if (chunk == 0) smem.hist[slot][k_idx] = hist ? 1 : 0;
                }
            }
            common::cp_commit();
        };

        if (num_stages > 0) stage_kv(0, 0);
        for (int st = 0; st < num_stages; ++st) {
            const int cur_slot = st & 1;
            if (st + 1 < num_stages) {
                stage_kv(cur_slot ^ 1, st + 1);
                common::cp_wait<1>();
            } else {
                common::cp_wait<0>();
            }
            __syncthreads();
            if (has_work) {
                const int stage_base = min_tb + st * step_k;
                for (int sub = 0; sub < subs; ++sub) {
                    const int tile = tile_begin + st * step_k + sub * 16;
                    if (tile >= tile_end) break;
                    float logits[2][4] = {};
                    const B* values[2];
                    bool historical[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int smem_idx = min(end - 1, tile + 8 * j + r) - stage_base;
                        const B* keys      = smem.k[cur_slot][smem_idx];
                        values[j]          = smem.v[cur_slot][smem_idx];
                        historical[j]      = smem.hist[cur_slot][smem_idx] != 0;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const B* k = keys + 16 * i + c;
                            mma(logits[j], a[i], load_pair(k), load_pair(k + 8));
                        }
                    }
                    U prob[4];
#pragma unroll
                    for (int y = 0; y < 2; ++y) {
                        float scores[4];
                        float hi = m[y];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int p = tile + (j / 2) * 8 + c + (j & 1);
                            scores[j]   = p < end ? logits[j / 2][2 * y + (j & 1)] *
                                                        (1.44269504089f * 0.08838834765f)
                                                  : -CUDART_INF_F;
                            hi          = fmaxf(hi, scores[j]);
                        }
                        hi                  = max4(hi);
                        const float rescale = exp2f(m[y] - hi);
                        m[y]                = hi;
                        float sum           = 0;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            scores[j] = exp2f(scores[j] - hi);
                            sum += scores[j];
                        }
                        z[y] = fmaf(z[y], rescale, sum4(sum));
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            acc[j][2 * y] *= rescale;
                            acc[j][2 * y + 1] *= rescale;
                        }
                        prob[y]     = pair(scores[0], scores[1]);
                        prob[2 + y] = pair(scores[2], scores[3]);
                    }
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const int d = 8 * j + c;
                        const U v0  = transpose(value_pair(values[0] + d, historical[0]));
                        const U v1  = transpose(value_pair(values[1] + d, historical[1]));
                        mma(acc[j], prob, v0, v1);
                    }
                }
            }
            if (st + 1 < num_stages) __syncthreads();
        }
    }

    if (!has_work) return;
#pragma unroll
    for (int y = 0; y < 2; ++y) {
        const int hh    = head + 8 * y;
        const auto base = std::int64_t(col) * queries + hh;
        auto* dest      = scratch + (base * parts + part) * partial_stride;
        if (c == 0) {
            dest[dim]     = m[y];
            dest[dim + 1] = z[y];
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            dest[8 * j + c]     = acc[j][2 * y];
            dest[8 * j + c + 1] = acc[j][2 * y + 1];
        }
    }
}

// Batch size must not perturb the online softmax or merge order. Packed chunks
// expose enough parallel queries to run one full reduction per KV head.
// Global layers (16K-64K) keep 64-way split with grouped KV sharing; sliding
// layers (W=2048) use 16-way split with direct 1-warp attend to cut merge overhead.
constexpr int global_decode_parts  = 64;
constexpr int sliding_decode_parts = 16;
constexpr int max_decode_parts     = 64;
static_assert(global_decode_parts <= max_decode_parts &&
              sliding_decode_parts <= max_decode_parts);

KvStore ring(const CyclicKVCacheLayerView& c, int rows, Device device) {
    if (c.capacity != window || c.padded_capacity != window || c.head_dim != dim ||
        c.num_kv_heads != heads || c.storage != KvCacheStorage::BFloat16 ||
        c.k.records.byte_offsets.data != c.v.records.byte_offsets.data ||
        c.k.records.byte_offsets.ne[0] != rows)
        throw std::invalid_argument("grouped_attention: invalid ring");
    op::state_field(c.k, DType::BF16, {dim, window, heads}, 4, name, "keys", device);
    op::state_field(c.v, DType::FP16, {dim, window, heads}, 4, name, "values", device);
    return {op::state_field_base<B>(c.k), op::state_field_base<__half>(c.v),
            static_cast<const std::int64_t*>(c.k.records.byte_offsets.data), nullptr, 0};
}

int rows(const GroupedAttentionBatch& b) {
    return b.ragged ? b.ragged->num_seqs() : b.valid_columns.ne[0];
}

Batch check(const GroupedAttentionBatch& b, int n, Device device) {
    const int r = rows(b);
    if (r <= 0 || b.width <= 0 ||
        (b.ragged ? b.ragged->total_tokens() != n : std::int64_t(b.width) * r != n))
        throw std::invalid_argument("grouped_attention: row extents differ");
    const auto i32 = [&](const Tensor& t, int count) {
        op::tensor(t, DType::I32, {count}, 4, name, "batch metadata", device);
        return static_cast<const int*>(t.data);
    };
    return {i32(b.positions, n),
            i32(b.ragged ? b.ragged->seq_lengths : b.valid_columns, r),
            b.ragged ? i32(b.ragged->cu_seqlens, r + 1) : nullptr,
            b.ragged ? i32(b.ragged->token_to_seq, n) : nullptr,
            b.width,
            n};
}

void check_pending(const Tensor& k, const Tensor& v, int width, int rows, Device device) {
    if (width < 1 || width > 16) throw std::invalid_argument("grouped_attention: invalid width");
    op::tensor(k, DType::BF16, {dim, heads, width, rows}, 4, name, "pending keys", device);
    op::tensor(v, DType::BF16, {dim, heads, width, rows}, 4, name, "pending values", device);
    op::disjoint(op::range(k, name), op::range(v, name), name);
}

template <bool sliding>
void run(Tensor& x, const GroupedAttentionBatch& b, GroupedAttentionNorm norm, KvStore cache,
         Tensor& y, MemoryArena& workspace, CudaExecutionView execution, Tensor pk = {},
         Tensor pv = {}) {
    const auto device = execution.device();
    const auto stream = execution.stream();
    const int n = x.ne[1],
              parts = b.ragged ? 1 : (sliding ? sliding_decode_parts : global_decode_parts);
    auto batch = check(b, n, device);
    op::tensor(x, DType::BF16, {stride, n}, 4, name, "QKVG", device);
    op::tensor(y, DType::BF16, {q, n}, 4, name, "output", device);
    op::disjoint(op::range(x, name), op::range(y, name), name);
    if (!(norm.epsilon > 0 && norm.query_scale > 0 && norm.theta >= 0) ||
        !std::isfinite(norm.epsilon) || !std::isfinite(norm.query_scale) ||
        !std::isfinite(norm.theta))
        throw std::invalid_argument("grouped_attention: invalid norm or rotation");
    if (pk.data || pv.data) {
        if (b.ragged) throw std::invalid_argument("grouped_attention: cannot defer prefill");
        check_pending(pk, pv, b.width, rows(b), device);
    }
    auto scope = workspace.scope();
    auto* scratch =
        parts == 1 ? nullptr
                   : static_cast<float*>(
                         workspace.alloc_bytes(grouped_attention_decode_workspace_bytes(n)).data);
    auto* projected  = static_cast<B*>(x.data);
    auto* output     = static_cast<B*>(y.data);
    const int blocks = (n * (queries + heads) + 3) / 4;
    if (norm.theta)
        normalize<true><<<blocks, 128, 0, stream>>>(projected, batch, norm);
    else
        normalize<false><<<blocks, 128, 0, stream>>>(projected, batch, norm);
    if (parts > 1) {
        if constexpr (!sliding) {
            if (b.width >= 2) {
                const int width_groups = (b.width + 7) / 8;
                attend_decode_grouped<sliding>
                    <<<dim3(rows(b) * width_groups, heads, parts), 256, 0, stream>>>(
                        projected, batch, cache, parts, scratch);
            } else {
                attend<sliding, true, 1>
                    <<<n * heads * parts, 32, 0, stream>>>(projected, batch, cache, parts, scratch,
                                                           output);
            }
        } else {
            attend<sliding, true, 1>
                <<<n * heads * parts, 32, 0, stream>>>(projected, batch, cache, parts, scratch,
                                                       output);
        }
        merge<<<n * queries, dim, 0, stream>>>(projected, batch, parts, scratch, output);
    } else {
#if NINFER_ATTN_PREFILL_CFG == 0
        launch_attend_prefill<sliding, 12, 32, 3>(n, projected, batch, cache, output, stream);
#elif NINFER_ATTN_PREFILL_CFG == 1
        launch_attend_prefill<sliding, 8, 64, 2>(n, projected, batch, cache, output, stream);
#elif NINFER_ATTN_PREFILL_CFG == 2
        launch_attend_prefill<sliding, 8, 32, 3>(n, projected, batch, cache, output, stream);
#elif NINFER_ATTN_PREFILL_CFG == 3
        // Same StepK=64 softmax across both Bq tiers -> 100% bit-exact chunk invariance!
        const bool single_aligned =
            b.ragged->num_seqs() == 1 &&
            (((reinterpret_cast<std::uintptr_t>(projected) |
               reinterpret_cast<std::uintptr_t>(cache.k) |
               reinterpret_cast<std::uintptr_t>(cache.v)) &
              15U) == 0);
        if (n <= 1024 || !single_aligned)
            launch_attend_prefill<sliding, 8, 64, 2>(n, projected, batch, cache, output, stream);
        else
            launch_attend_prefill_qsmem<sliding, 12, 64>(n, projected, batch, cache, output, stream);
#elif NINFER_ATTN_PREFILL_CFG == 4
        // Same StepK=32 softmax across all tiers -> 100% bit-exact chunk invariance!
        const bool single_aligned =
            b.ragged->num_seqs() == 1 &&
            (((reinterpret_cast<std::uintptr_t>(projected) |
               reinterpret_cast<std::uintptr_t>(cache.k) |
               reinterpret_cast<std::uintptr_t>(cache.v)) &
              15U) == 0);
        if (n <= 1024 || !single_aligned)
            launch_attend_prefill<sliding, 8, 32, 3>(n, projected, batch, cache, output, stream);
        else if constexpr (!sliding)
            launch_attend_prefill_qsmem<false, 16, 32>(n, projected, batch, cache, output, stream);
        else
            launch_attend_prefill<true, 12, 32, 3>(n, projected, batch, cache, output, stream);
#elif NINFER_ATTN_PREFILL_CFG == 5
        // Same StepK=64 softmax across all non-split tiers -> 100% bit-exact chunk invariance!
        // Global n>752: 12x64 3-slot staggered K/V ping-pong Q-SMEM (96 KiB).
        // Sliding n>752: 12x64 2-slot Q-SMEM (86 KiB; 3 slots would exceed 99 KiB).
        // n<=752 single_aligned: 8x64 3-slot ping-pong Q-SMEM (80 KiB global, 86 KiB sliding).
        // Global n<=752 on long prefix (pitch*64>=4096): Split-KV across SMs when arena fits.
        const bool single_aligned =
            b.ragged->num_seqs() == 1 &&
            (((reinterpret_cast<std::uintptr_t>(projected) |
               reinterpret_cast<std::uintptr_t>(cache.k) |
               reinterpret_cast<std::uintptr_t>(cache.v)) &
              15U) == 0);
        if (!single_aligned) {
            launch_attend_prefill<sliding, 8, 64, 2>(n, projected, batch, cache, output, stream);
        } else if (n <= 752) {
            bool dispatched = false;
#if NINFER_ATTN_PREFILL_SPLIT_KV
            if constexpr (!sliding) {
                const int num_q_ctas = (n + 7) / 8;
                if (cache.pitch * page >= 4096 && num_q_ctas < 128) {
                    const int parts =
                        choose_prefill_split_parts(n, num_q_ctas * heads, cache.pitch);
                    if (parts > 1) {
                        const std::size_t need =
                            std::size_t(n) * queries * parts * partial_stride * sizeof(float);
                        const std::size_t cur   = (workspace.used() + 255U) & ~std::size_t(255U);
                        const std::size_t avail =
                            (cur < workspace.capacity()) ? (workspace.capacity() - cur) : 0;
                        if (avail >= need) {
                            auto* split_scratch =
                                static_cast<float*>(workspace.alloc_bytes(need).data);
                            launch_attend_prefill_qsmem_pp3<false, 8, 64, true>(
                                n, projected, batch, cache, parts, split_scratch, output, stream);
                            merge<<<n * queries, dim, 0, stream>>>(projected, batch, parts,
                                                                   split_scratch, output);
                            dispatched = true;
                        }
                    }
                }
            }
#endif
            if (!dispatched) {
                launch_attend_prefill_qsmem_pp3<sliding, 8, 64, false>(
                    n, projected, batch, cache, 1, nullptr, output, stream);
            }
        } else if constexpr (!sliding) {
            launch_attend_prefill_qsmem_pp3<false, 12, 64, false>(
                n, projected, batch, cache, 1, nullptr, output, stream);
        } else {
            launch_attend_prefill_qsmem<true, 12, 64>(n, projected, batch, cache, output, stream);
        }
#else
#error "Invalid NINFER_ATTN_PREFILL_CFG"
#endif
    }
    if (pk.data)
        publish<sliding, true, false><<<n, kv, 0, stream>>>(
            projected, batch, cache, static_cast<B*>(pk.data), static_cast<B*>(pv.data));
    else
        publish<sliding, false, false>
            <<<n, kv, 0, stream>>>(projected, batch, cache, nullptr, nullptr);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

std::size_t grouped_attention_decode_workspace_bytes(int n) {
    if (n < 1 || n > 128) throw std::invalid_argument("grouped_attention: invalid decode columns");
    constexpr int parts = max_decode_parts;
    return std::size_t(n) * queries * parts * partial_stride * sizeof(float);
}

void grouped_paged_attention(Tensor& projected, const GroupedAttentionBatch& batch,
                             GroupedAttentionNorm norm, const PagedKVBatchLayerView& cache,
                             const Tensor& tables, Tensor& out, MemoryArena& workspace,
                             CudaExecutionView execution) {
    const auto& k       = cache.k_pages;
    const auto& v       = cache.v_pages;
    const auto& offsets = k.records.page_offsets;
    if (cache.storage != KvCacheStorage::BFloat16 || cache.num_kv_heads != heads ||
        cache.head_dim != dim || k.records.page_tokens != page)
        throw std::invalid_argument("grouped_attention: invalid paged storage");
    const auto device = execution.device();
    op::paged_plane(k, DType::BF16, {dim, page, heads}, 4, name, "keys", device);
    op::paged_plane(v, DType::FP16, {dim, page, heads}, 4, name, "values", device);
    op::same_paged_records(k, v, name, "KV pages");
    op::tensor(tables, DType::I32, {rows(batch)}, 4, name, "table rows", device);
    const auto base = [](const PagedPlaneView& p) {
        return reinterpret_cast<B*>(static_cast<std::byte*>(p.records.storage.data) +
                                    p.plane.tensor.region.offset);
    };
    run<false>(projected, batch, norm,
               {base(k), reinterpret_cast<__half*>(base(v)),
                static_cast<const std::int64_t*>(offsets.data),
                static_cast<const int*>(tables.data), offsets.ne[0]},
               out, workspace, execution);
}

void grouped_sliding_attention(Tensor& projected, const GroupedAttentionBatch& batch,
                               GroupedAttentionNorm norm, const CyclicKVCacheLayerView& cache,
                               Tensor& out, MemoryArena& workspace, CudaExecutionView execution,
                               Tensor pending_k, Tensor pending_v) {
    run<true>(projected, batch, norm, ring(cache, rows(batch), execution.device()), out, workspace,
              execution, pending_k, pending_v);
}

void commit_sliding_kv(const Tensor& k, const Tensor& v, const Tensor& positions,
                       const Tensor& counts, const CyclicKVCacheLayerView& cache,
                       CudaExecutionView execution) {
    const int width = k.ne[2], n = k.ne[3];
    check_pending(k, v, width, n, execution.device());
    const auto batch = check({positions, counts, width, nullptr}, n * width, execution.device());
    const auto dest  = ring(cache, n, execution.device());
    publish<true, false, true><<<batch.n, kv, 0, execution.stream()>>>(
        nullptr, batch, dest, static_cast<B*>(k.data), static_cast<B*>(v.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
