#include "ninfer/ops/grouped_attention.h"

#include "ops/common/host/operands.h"
#include "ops/common/cuda/pipeline.cuh"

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

__device__ __forceinline__ U load_pair_cs(const B* p) {
    return __ldcs(reinterpret_cast<const U*>(p));
}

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

__device__ __forceinline__ U value_pair_cs(const B* p, bool history) {
    if (!history) return load_pair(p);
    const auto bits = __ldcs(reinterpret_cast<const U*>(p));
    const float2 v  = __half22float2(*reinterpret_cast<const __half2*>(&bits));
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
                if constexpr (split) {
                    const U k0 = historical[j] ? load_pair_cs(k) : load_pair(k);
                    const U k1 = historical[j] ? load_pair_cs(k + 8) : load_pair(k + 8);
                    mma(logits[j], a[i], k0, k1);
                } else {
                    mma(logits[j], a[i], load_pair(k), load_pair(k + 8));
                }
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
            const U v0  = transpose(split ? value_pair_cs(values[0] + d, historical[0])
                                          : value_pair(values[0] + d, historical[0]));
            const U v1  = transpose(split ? value_pair_cs(values[1] + d, historical[1])
                                          : value_pair(values[1] + d, historical[1]));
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

// Flash-GQA-16:1 prefill: 8 warps share one double-buffered K/V tile in SMEM
// (8x less global KV traffic) while preserving the exact per-query 16-key MMA
// and online-softmax order for bit-exact chunk invariance.
template <bool sliding>
__global__ __launch_bounds__(256, 1) void attend_prefill(const B* data, Batch batch, KvStore cache,
                                                         B* out) {
    constexpr int Bq         = 8;
    constexpr int StepK      = 32;
    constexpr int StageKeys  = sliding ? 40 : 32;
    constexpr int SmemStride = dim + 8;

    struct alignas(16) Shared {
        B k[2][StageKeys][SmemStride];
        B v[2][StageKeys][SmemStride];
        std::uint8_t hist[2][StageKeys];
        int active[Bq];
        int row[Bq];
        int pos[Bq];
        int first[Bq];
        int past[Bq];
    };
    __shared__ Shared smem;

    const int tid      = static_cast<int>(threadIdx.x);
    const int w        = tid >> 5;
    const int lane     = tid & 31;
    const int col_base = static_cast<int>(blockIdx.x) * Bq;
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
    const int head    = h * group + r;
    const auto* cur   = data + std::int64_t(col) * stride;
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
        for (int tile = begin; tile < end; tile += 16) {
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
        const int min_begin  = sliding ? max(0, pos0 + 1 - window) : 0;
        const int max_end    = pos_last + 1;
        const int num_stages = (max_end - min_begin + StepK - 1) / StepK;
        const int row_iter   = tid >> 4;
        const int chunk      = tid & 15;
        const int col_off    = chunk * 8;

        const auto stage_kv = [&](int slot, int st) {
            const int stage_base = min_begin + st * StepK;
#pragma unroll
            for (int k0 = 0; k0 < StageKeys; k0 += 16) {
                const int k_idx = k0 + row_iter;
                if (k_idx < StageKeys) {
                    const int p     = min(max_end - 1, stage_base + k_idx);
                    const bool hist = p < past0;
                    const B* k_src;
                    const B* v_src;
                    if (hist) {
                        const auto offset = cache.offset<sliding>(row0, h, p);
                        k_src             = cache.k + offset;
                        v_src             = reinterpret_cast<const B*>(cache.v + offset);
                    } else {
                        k_src = data + std::int64_t(first0 + p - past0) * stride + q + h * dim;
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
            if (active) {
                const int stage_base = min_begin + st * StepK;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int tile = begin + st * StepK + sub * 16;
                    if (tile >= end) break;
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

    if (!active) return;
#pragma unroll
    for (int y = 0; y < 2; ++y) {
        const int hh    = head + 8 * y;
        const auto base = std::int64_t(col) * queries + hh;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int d = 8 * (j / 2) + c + (j & 1);
            out[base * dim + d] =
                gated(acc[j / 2][2 * y + (j & 1)] / z[y], cur[gate + hh * dim + d]);
        }
    }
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

// Batch size must not perturb the online softmax or merge order. Packed chunks
// expose enough parallel queries to run one full reduction per KV head.
constexpr int decode_parts = 32;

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
    const int n = x.ne[1], parts = b.ragged ? 1 : decode_parts;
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
        attend<sliding, true, 1>
            <<<n * heads * parts, 32, 0, stream>>>(projected, batch, cache, parts, scratch, output);
        merge<<<n * queries, dim, 0, stream>>>(projected, batch, parts, scratch, output);
    } else {
        attend_prefill<sliding>
            <<<dim3((n + 7) / 8, heads), 256, 0, stream>>>(projected, batch, cache, output);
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
    constexpr int parts = decode_parts;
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
