#include "ninfer/ops/grouped_attention.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

using Bf16 = sycl::ext::oneapi::bfloat16;
using Fp16 = sycl::half;
namespace op        = common::operand;
namespace sycl_mat  = sycl::ext::oneapi::experimental::matrix;
namespace intel_mat = sycl::ext::intel::experimental::matrix;
namespace oneapi_ex = sycl::ext::oneapi::experimental;
namespace intel_ex  = sycl::ext::intel::experimental;

template <typename T>
using LocalPtr =
    sycl::multi_ptr<T, sycl::access::address_space::local_space, sycl::access::decorated::no>;

constexpr int kDim           = 128;
constexpr int kQueries       = 32;
constexpr int kHeads         = 2;
constexpr int kGroup         = kQueries / kHeads;  // 16
constexpr int kQDim          = kQueries * kDim;    // 4096
constexpr int kKvDim         = kHeads * kDim;      // 256
constexpr int kGateOff       = kQDim + 2 * kKvDim; // 4608
constexpr int kStride        = kGateOff + kQDim;   // 8704
constexpr int kWindow        = 2048;
constexpr int kPage          = kPagedKVPageSize;   // 64
constexpr int kPartialStride = kDim + 4;           // 132
constexpr float kScaleLog2E  = 1.4426950408889634074f * 0.08838834764831845f;
constexpr float kNegInf      = -std::numeric_limits<float>::infinity();
constexpr const char* kName  = "grouped_attention";

// Fixed per-layer max split counts keep decode reduction order independent of batch size.
// Sliding (W=2048): max 16 parts (<=128 keys/part; 32 WGs at C=1, 64 WGs = 1 wave at C=2).
// Global T>=2 (GRF-256, 2 WGs/core = 64 WGs/wave): max 32 parts (L2-resident scratch, 1 wave C=1).
// Global T=1 (GRF-128, 4 WGs/core = 128 WGs/wave): max 64 parts (hides GDDR6 latency at 16K-64K).
// Inside each kernel, active_parts adapts purely from each row's own visible token length so
// DecodeGraph replays stay optimal across context lengths with 0-bit batch invariance.
constexpr int kGlobalSingleDecodeParts  = 64;
constexpr int kGlobalGroupedDecodeParts = 32;
constexpr int kSlidingDecodeParts       = 16;
constexpr int kMaxDecodeParts           = 64;
static_assert(kGlobalSingleDecodeParts <= kMaxDecodeParts &&
              kGlobalGroupedDecodeParts <= kMaxDecodeParts &&
              kSlidingDecodeParts <= kMaxDecodeParts);

inline int decode_single_active_parts(int tiles, int max_parts) noexcept {
    int p = 64;
    if (tiles <= 4) {
        p = 1;
    } else if (tiles <= 16) {
        p = 4;
    } else if (tiles <= 64) {
        p = 8;
    } else if (tiles <= 256) {
        p = 16;
    } else if (tiles <= 512) {
        p = 32;
    }
    return sycl::min(p, max_parts);
}

inline int decode_grouped_active_parts(int row_tiles, int max_parts) noexcept {
    int p = 32;
    if (row_tiles <= 2) {
        p = 1;
    } else if (row_tiles <= 8) {
        p = sycl::min(row_tiles, 4);
    } else if (row_tiles <= 32) {
        p = 8;
    } else if (row_tiles <= 128) {
        p = 16;
    }
    return sycl::min(p, max_parts);
}

template <typename KernelFn>
struct Sg16Grf256Kernel {
    KernelFn fn;
    auto get(oneapi_ex::properties_tag) const {
        return oneapi_ex::properties{oneapi_ex::sub_group_size<16>, intel_ex::grf_size<256>};
    }
    template <typename Item>
    void operator()(Item item) const {
        fn(item);
    }
};
template <typename KernelFn>
Sg16Grf256Kernel(KernelFn) -> Sg16Grf256Kernel<KernelFn>;

struct Batch {
    const int* pos;
    const int* lengths;
    const int* cu;
    const int* segments;
    int width;
    int n;

    int row(int col) const noexcept { return segments ? segments[col] : col / width; }

    int start(int r) const noexcept { return cu ? cu[r] : r * width; }
};

template <bool Sliding>
inline int decode_single_col_active_parts(const Batch& batch, int col, int max_parts) noexcept {
    const int end   = batch.pos[col] + 1;
    const int begin = Sliding ? sycl::max(0, end - kWindow) : 0;
    const int tiles = (end - begin + 15) / 16;
    return decode_single_active_parts(tiles, max_parts);
}

template <bool Sliding>
inline int decode_grouped_row_active_parts(const Batch& batch, int r, int row_len_cols,
                                           int max_parts) noexcept {
    const int first      = r * batch.width;
    const int valid_cols = sycl::min(batch.width, row_len_cols);
    const int row_end    = batch.pos[first + valid_cols - 1] + 1;
    const int row_begin  = Sliding ? sycl::max(0, row_end - kWindow) : 0;
    const int row_tiles  = (row_end - row_begin + 15) / 16;
    return decode_grouped_active_parts(row_tiles, max_parts);
}

struct KvStore {
    Bf16* k;
    Fp16* v;
    const std::int64_t* offsets;
    const int* tables;
    int pitch;

    template <bool Sliding>
    std::int64_t offset(int r, int h, int p) const noexcept {
        if constexpr (Sliding) {
            return offsets[r] / 2 +
                   static_cast<std::int64_t>(h * kWindow + (p & (kWindow - 1))) * kDim;
        } else {
            const auto index = static_cast<std::int64_t>(tables[r]) * pitch + p / kPage;
            return offsets[index] / 2 + static_cast<std::int64_t>(h * kPage + p % kPage) * kDim;
        }
    }
};

inline float bf16_bits_to_f32(std::uint16_t bits) noexcept {
    return sycl::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

inline std::uint16_t f32_to_bf16_bits(float value) noexcept {
    std::uint32_t u = sycl::bit_cast<std::uint32_t>(value);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}

inline Bf16 f32_to_bf16(float value) noexcept {
    return sycl::bit_cast<Bf16>(f32_to_bf16_bits(value));
}

inline float bf16_to_f32(Bf16 value) noexcept {
    return bf16_bits_to_f32(sycl::bit_cast<std::uint16_t>(value));
}

inline float round_bf16(float value) noexcept { return bf16_bits_to_f32(f32_to_bf16_bits(value)); }

// Exact IEEE-754 float32 -> binary16 RNE conversion preserving subnormals regardless of FTZ mode.
inline std::uint16_t f32_to_fp16_bits_rne(float value) noexcept {
    const std::uint32_t u    = sycl::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = (u >> 16) & 0x8000u;
    const std::uint32_t abs  = u & 0x7fffffffu;
    if (abs >= 0x47800000u) {
        if (abs > 0x7f800000u) { return static_cast<std::uint16_t>(sign | 0x7e00u); }
        return static_cast<std::uint16_t>(sign | 0x7c00u);
    }
    if (abs < 0x38800000u) {
        if (abs < 0x33000000u) { return static_cast<std::uint16_t>(sign); }
        const std::uint32_t exp   = abs >> 23;
        const std::uint32_t mant  = (abs & 0x007fffffu) | 0x00800000u;
        const std::uint32_t shift = 126u - exp;
        const std::uint32_t half  = 1u << (shift - 1u);
        const std::uint32_t rem   = mant & ((1u << shift) - 1u);
        std::uint32_t rounded     = mant >> shift;
        if (rem > half || (rem == half && (rounded & 1u))) { ++rounded; }
        return static_cast<std::uint16_t>(sign | rounded);
    }
    const std::uint32_t exp   = (abs >> 23) - 112u;
    const std::uint32_t mant  = abs & 0x007fffffu;
    const std::uint32_t lsb   = (mant >> 13) & 1u;
    const std::uint32_t round = mant + 0x00000fffu + lsb;
    return static_cast<std::uint16_t>(sign | ((exp << 10) + (round >> 13)));
}

inline float fp16_bits_to_f32(std::uint16_t bits) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    const std::uint32_t exp  = (bits >> 10) & 0x1fu;
    const std::uint32_t mant = bits & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u) { return sycl::bit_cast<float>(sign); }
        const float mag = static_cast<float>(mant) * 5.9604644775390625e-8f;
        return sign ? -mag : mag;
    }
    if (exp == 31u) { return sycl::bit_cast<float>(sign | 0x7f800000u | (mant << 13)); }
    return sycl::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline Bf16 gated_bf16(float x, Bf16 g) noexcept {
    const float sig = round_bf16(1.0f / (1.0f + sycl::native::exp(-bf16_to_f32(g))));
    return f32_to_bf16(round_bf16(x) * sig);
}

inline sycl::uint4 bf16x8_to_fp16x8_rne_u4(sycl::uint4 packed) noexcept {
    const auto in = sycl::bit_cast<sycl::vec<std::uint16_t, 8>>(packed);
    sycl::vec<std::uint16_t, 8> out;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = f32_to_fp16_bits_rne(bf16_bits_to_f32(in[i]));
    }
    return sycl::bit_cast<sycl::uint4>(out);
}

// Coalesced 256B uint4 VNNI K staging into pure local_space Bf16 SLM (zero generic casts!).
template <bool Aligned16, int VnniStrideBf16>
inline void stage_k_vnni_row(LocalPtr<Bf16> k_vnni_slm, int kr, const Bf16* src_bf16,
                             int lane) noexcept {
    if constexpr (Aligned16) {
        const sycl::uint4 vec = *reinterpret_cast<const sycl::uint4*>(src_bf16 + lane * 8);
        const auto u16        = sycl::bit_cast<sycl::vec<std::uint16_t, 8>>(vec);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int p = lane * 4 + j;
            k_vnni_slm[p * VnniStrideBf16 + 2 * kr + 0] = sycl::bit_cast<Bf16>(u16[2 * j + 0]);
            k_vnni_slm[p * VnniStrideBf16 + 2 * kr + 1] = sycl::bit_cast<Bf16>(u16[2 * j + 1]);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int p = lane * 4 + j;
            k_vnni_slm[p * VnniStrideBf16 + 2 * kr + 0] = src_bf16[2 * p + 0];
            k_vnni_slm[p * VnniStrideBf16 + 2 * kr + 1] = src_bf16[2 * p + 1];
        }
    }
}

template <bool Aligned16>
inline sycl::vec<Fp16, 8> load_v_row_fp16(const Bf16* src_bf16, const Fp16* src_fp16, bool is_fp16,
                                          int lane) noexcept {
    sycl::vec<Fp16, 8> out;
    if (is_fp16) {
        if constexpr (Aligned16) {
            out = sycl::bit_cast<sycl::vec<Fp16, 8>>(
                *reinterpret_cast<const sycl::uint4*>(src_fp16 + lane * 8));
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) { out[i] = src_fp16[lane * 8 + i]; }
        }
    } else {
        if constexpr (Aligned16) {
            const auto u16 = sycl::bit_cast<sycl::vec<std::uint16_t, 8>>(
                *reinterpret_cast<const sycl::uint4*>(src_bf16 + lane * 8));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                out[i] = static_cast<Fp16>(bf16_bits_to_f32(u16[i]));
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                out[i] = static_cast<Fp16>(bf16_to_f32(src_bf16[lane * 8 + i]));
            }
        }
    }
    return out;
}

template <bool Aligned16>
inline void stage_v_row_slm(LocalPtr<Fp16> v_slm, int kr, const Bf16* vs, const Fp16* vf,
                            bool is_fp16, bool vnni, int lane) noexcept {
    const auto vals = load_v_row_fp16<Aligned16>(vs, vf, is_fp16, lane);
    if (vnni) {
        const int p   = kr >> 1;
        const int odd = kr & 1;
        auto dst      = v_slm + p * (2 * kDim) + lane * 16 + odd;
#pragma unroll
        for (int i = 0; i < 8; ++i) { dst[2 * i] = vals[i]; }
    } else {
        auto dst = v_slm + kr * kDim + lane * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) { dst[i] = vals[i]; }
    }
}

enum class NormPublish { None, Pending, CacheSliding, CachePaged };

template <bool Rotate, NormPublish Publish>
struct NormalizeKernel {};

template <bool Sliding, bool Aligned16>
struct AttendDecodeSingleKernel {};

template <bool Sliding, bool Aligned16>
struct AttendDecodeGroupedKernel {};

template <bool Sliding, bool Aligned16>
struct AttendPrefillKernel {};

template <bool Sliding, bool Grouped, bool Aligned16>
struct MergeKernel {};

template <bool Sliding, bool Commit, bool Aligned16>
struct PublishKernel {};

template <bool Rotate, NormPublish Publish>
void launch_normalize(sycl::queue& queue, Bf16* data, Batch batch, GroupedAttentionNorm norm,
                      KvStore cache, Bf16* pending_k, Bf16* pending_v) {
    constexpr int kSgsPerWg = 4;
    constexpr int kThreads  = kSgsPerWg * 16; // 64
    const int total_heads   = batch.n * (kQueries + kHeads);
    const int num_wgs       = (total_heads + kSgsPerWg - 1) / kSgsPerWg;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for<NormalizeKernel<Rotate, Publish>>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(num_wgs) * kThreads),
                              sycl::range<1>(kThreads)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg        = item.get_sub_group();
                const int sg_g = static_cast<int>(item.get_group(0)) * kSgsPerWg +
                                 static_cast<int>(sg.get_group_linear_id());
                if (sg_g >= total_heads) { return; }
                const int col = sg_g / (kQueries + kHeads);
                const int h_i = sg_g % (kQueries + kHeads);
                const int r   = batch.row(col);
                if (col - batch.start(r) >= batch.lengths[r]) { return; }

                const int lane = static_cast<int>(sg.get_local_linear_id());
                Bf16* ptr      = data + static_cast<std::int64_t>(col) * kStride + h_i * kDim;
                float x[8];
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    x[j] = bf16_to_f32(ptr[lane + j * 16]);
                    sum  = sycl::fma(x[j], x[j], sum);
                }
                sum             = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
                const float inv = sycl::rsqrt(sum / static_cast<float>(kDim) + norm.epsilon);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    x[j] = round_bf16(x[j] * inv);
                    if (h_i < kQueries) { x[j] = round_bf16(x[j] * norm.query_scale); }
                }
                if constexpr (Rotate) {
                    const float pos_f = static_cast<float>(batch.pos[col]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int idx    = lane + j * 16;
                        const float freq = 1.0f / sycl::pow(norm.theta, static_cast<float>(idx) / 64.0f);
                        float c          = 0.0f;
                        const float s    = sycl::sincos(pos_f * freq, &c);
                        const float cb   = round_bf16(c);
                        const float sb   = round_bf16(s);
                        const float a    = x[j];
                        const float b    = x[j + 4];
                        x[j]             = round_bf16(a * cb) - round_bf16(b * sb);
                        x[j + 4]         = round_bf16(b * cb) + round_bf16(a * sb);
                    }
                }
                if (h_i >= kQueries) {
                    const int kv_h        = h_i - kQueries;
                    std::int64_t dst_base = 0;
                    if constexpr (Publish == NormPublish::Pending) {
                        dst_base = static_cast<std::int64_t>(col) * kKvDim + kv_h * kDim;
                    } else if constexpr (Publish == NormPublish::CacheSliding) {
                        dst_base = cache.offset<true>(r, kv_h, batch.pos[col]);
                    } else if constexpr (Publish == NormPublish::CachePaged) {
                        dst_base = cache.offset<false>(r, kv_h, batch.pos[col]);
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int idx           = lane + j * 16;
                        const Bf16 k_out        = f32_to_bf16(x[j]);
                        ptr[idx]                = k_out;
                        Bf16& v_ref             = ptr[kKvDim + idx];
                        const std::uint16_t h16 = f32_to_fp16_bits_rne(bf16_to_f32(v_ref));
                        const Bf16 v_out        = f32_to_bf16(fp16_bits_to_f32(h16));
                        v_ref                   = v_out;
                        if constexpr (Publish == NormPublish::Pending) {
                            pending_k[dst_base + idx] = k_out;
                            pending_v[dst_base + idx] = v_out;
                        } else if constexpr (Publish == NormPublish::CacheSliding ||
                                             Publish == NormPublish::CachePaged) {
                            cache.k[dst_base + idx] = k_out;
                            cache.v[dst_base + idx] = sycl::bit_cast<Fp16>(h16);
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        ptr[lane + j * 16] = f32_to_bf16(x[j]);
                    }
                }
            });
    });
}

template <NormPublish Publish>
void dispatch_normalize(sycl::queue& queue, Bf16* data, Batch batch, GroupedAttentionNorm norm,
                        KvStore cache, Bf16* pending_k, Bf16* pending_v) {
    if (norm.theta > 0.0f) {
        launch_normalize<true, Publish>(queue, data, batch, norm, cache, pending_k, pending_v);
    } else {
        launch_normalize<false, Publish>(queue, data, batch, norm, cache, pending_k, pending_v);
    }
}

// High-bandwidth Single-Query Split-KV Decode (width == 1):
// 16 SG16s (256 threads) per WG = 1 SG16 per Q head (all 16 Q heads sharing 1 KV head).
// - 128-GRF mode (~32 GRFs -> 0 spills, max 64 SGs/Xe2-Core occupancy!).
// - Cooperative StepK=64 (1 full KV page!) 256B coalesced uint4 loads into native uint4 SLM (4x MLP
//   per SG, half the barriers, 16x SLM reuse).
// - Lane-distributed 1x exp2 + select_from_group cuts SFU exp2 count by 16x and saves 15 GRFs!
template <bool Sliding, bool Aligned16>
void launch_attend_decode_single(sycl::queue& queue, const Bf16* data, Batch batch, KvStore cache,
                                 int parts, float* scratch, Bf16* out) {
    constexpr int kSgs     = kGroup;    // 16 SG16s = 1 per Q head
    constexpr int kThreads = kSgs * 16; // 256
    constexpr int kStepK   = 64;        // 1 full page (4 rows per SG per barrier, 32 KiB SLM)

    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::uint4, 1> k_slm(sycl::range<1>(kStepK * 16), h);
        sycl::local_accessor<sycl::uint4, 1> v_slm(sycl::range<1>(kStepK * 16), h);

        h.parallel_for<AttendDecodeSingleKernel<Sliding, Aligned16>>(
            sycl::nd_range<3>(sycl::range<3>(static_cast<std::size_t>(batch.n),
                                             static_cast<std::size_t>(kHeads),
                                             static_cast<std::size_t>(parts) * kThreads),
                              sycl::range<3>(1, 1, kThreads)),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(16)]] {
                const int col   = static_cast<int>(item.get_group(0));
                const int kv_h  = static_cast<int>(item.get_group(1));
                const int part  = static_cast<int>(item.get_group(2));
                const int r     = batch.row(col);
                const int first = batch.start(r);
                if (col - first >= batch.lengths[r]) { return; }

                const int past         = batch.pos[first];
                const int end          = batch.pos[col] + 1;
                const int begin        = Sliding ? sycl::max(0, end - kWindow) : 0;
                const int tiles        = (end - begin + 15) / 16;
                const int active_parts = decode_single_active_parts(tiles, parts);
                if (part >= active_parts) { return; }

                auto sg              = item.get_sub_group();
                const int sg_id      = static_cast<int>(sg.get_group_linear_id());
                const int lane       = static_cast<int>(sg.get_local_linear_id());
                const int tile_begin = begin + 16 * (tiles * part / active_parts);
                const int tile_end   = begin + 16 * (tiles * (part + 1) / active_parts);

                const int hh    = kv_h * kGroup + sg_id;
                const auto base = static_cast<std::int64_t>(col) * kQueries + hh;
                float* dest     = scratch + (base * parts + part) * kPartialStride;

                if (tile_begin >= tile_end) {
                    if (active_parts > 1 && lane == 0) {
                        dest[kDim]     = kNegInf;
                        dest[kDim + 1] = 0.0f;
                    }
                    return;
                }

                const Bf16* q_ptr =
                    data + static_cast<std::int64_t>(col) * kStride + hh * kDim + lane * 8;
                float q_reg[8];
                if constexpr (Aligned16) {
                    const sycl::uint4 qv = *reinterpret_cast<const sycl::uint4*>(q_ptr);
                    const auto qu        = sycl::bit_cast<sycl::vec<std::uint16_t, 8>>(qv);
#pragma unroll
                    for (int i = 0; i < 8; ++i) { q_reg[i] = bf16_bits_to_f32(qu[i]); }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) { q_reg[i] = bf16_to_f32(q_ptr[i]); }
                }

                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float m      = kNegInf;
                float z      = 0.0f;

                auto load_kv_u4 = [&](int pos, sycl::uint4& k_out, sycl::uint4& v_out) {
                    if (pos < past) {
                        const auto off = cache.offset<Sliding>(r, kv_h, pos);
                        if constexpr (Aligned16) {
                            k_out = *reinterpret_cast<const sycl::uint4*>(cache.k + off + lane * 8);
                            v_out = *reinterpret_cast<const sycl::uint4*>(cache.v + off + lane * 8);
                        } else {
                            sycl::vec<std::uint16_t, 8> ku, vu;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                ku[i] = sycl::bit_cast<std::uint16_t>(cache.k[off + lane * 8 + i]);
                                vu[i] = sycl::bit_cast<std::uint16_t>(cache.v[off + lane * 8 + i]);
                            }
                            k_out = sycl::bit_cast<sycl::uint4>(ku);
                            v_out = sycl::bit_cast<sycl::uint4>(vu);
                        }
                    } else {
                        const Bf16* ks =
                            data + static_cast<std::int64_t>(first + pos - past) * kStride +
                            kQDim + kv_h * kDim + lane * 8;
                        const Bf16* vs = ks + kKvDim;
                        sycl::vec<std::uint16_t, 8> ku, vu;
                        if constexpr (Aligned16) {
                            k_out          = *reinterpret_cast<const sycl::uint4*>(ks);
                            const auto vbf = sycl::bit_cast<sycl::vec<std::uint16_t, 8>>(
                                *reinterpret_cast<const sycl::uint4*>(vs));
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                vu[i] = sycl::bit_cast<std::uint16_t>(
                                    static_cast<Fp16>(bf16_bits_to_f32(vbf[i])));
                            }
                        } else {
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                ku[i] = sycl::bit_cast<std::uint16_t>(ks[i]);
                                vu[i] = sycl::bit_cast<std::uint16_t>(
                                    static_cast<Fp16>(bf16_to_f32(vs[i])));
                            }
                            k_out = sycl::bit_cast<sycl::uint4>(ku);
                        }
                        v_out = sycl::bit_cast<sycl::uint4>(vu);
                    }
                };

                for (int tile = tile_begin; tile < tile_end; tile += kStepK) {
                    const int keys_this = sycl::min(kStepK, tile_end - tile);
                    const bool all_hist_contig =
                        Aligned16 && (tile + keys_this <= past) &&
                        (Sliding ? (((tile & (kWindow - 1)) + keys_this) <= kWindow)
                                 : (keys_this <= kPage && ((tile % kPage) + keys_this) <= kPage));

                    if (all_hist_contig) {
                        const auto base_off = cache.offset<Sliding>(r, kv_h, tile);
                        const Bf16* kb      = cache.k + base_off + lane * 8;
                        const Fp16* vb      = cache.v + base_off + lane * 8;
                        for (int kr = sg_id; kr < keys_this; kr += kSgs) {
                            k_slm[kr * 16 + lane] =
                                *reinterpret_cast<const sycl::uint4*>(kb + kr * kDim);
                            v_slm[kr * 16 + lane] =
                                *reinterpret_cast<const sycl::uint4*>(vb + kr * kDim);
                        }
                    } else {
                        for (int kr = sg_id; kr < keys_this; kr += kSgs) {
                            const int pos = sycl::min(end - 1, tile + kr);
                            sycl::uint4 kv_k, kv_v;
                            load_kv_u4(pos, kv_k, kv_v);
                            k_slm[kr * 16 + lane] = kv_k;
                            v_slm[kr * 16 + lane] = kv_v;
                        }
                    }
                    sycl::group_barrier(item.get_group());

                    for (int sub = 0; sub < keys_this; sub += 16) {
                        const bool full_sub = (sub + 16 <= keys_this) && (tile + sub + 16 <= end);
                        float my_score      = kNegInf;
                        float bmax          = kNegInf;

                        if (full_sub) {
                            // 4-way ILP unrolled QK dot products + 1-GRF lane-distributed scores!
#pragma unroll
                            for (int g = 0; g < 16; g += 4) {
                                const auto ku0 = sycl::bit_cast<sycl::vec<std::uint16_t, 8>>(
                                    k_slm[(sub + g + 0) * 16 + lane]);
                                const auto ku1 = sycl::bit_cast<sycl::vec<std::uint16_t, 8>>(
                                    k_slm[(sub + g + 1) * 16 + lane]);
                                const auto ku2 = sycl::bit_cast<sycl::vec<std::uint16_t, 8>>(
                                    k_slm[(sub + g + 2) * 16 + lane]);
                                const auto ku3 = sycl::bit_cast<sycl::vec<std::uint16_t, 8>>(
                                    k_slm[(sub + g + 3) * 16 + lane]);
                                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    const float qi = q_reg[i];
                                    d0             = sycl::fma(qi, bf16_bits_to_f32(ku0[i]), d0);
                                    d1             = sycl::fma(qi, bf16_bits_to_f32(ku1[i]), d1);
                                    d2             = sycl::fma(qi, bf16_bits_to_f32(ku2[i]), d2);
                                    d3             = sycl::fma(qi, bf16_bits_to_f32(ku3[i]), d3);
                                }
                                const float s0 =
                                    sycl::reduce_over_group(sg, d0, sycl::plus<float>()) *
                                    kScaleLog2E;
                                const float s1 =
                                    sycl::reduce_over_group(sg, d1, sycl::plus<float>()) *
                                    kScaleLog2E;
                                const float s2 =
                                    sycl::reduce_over_group(sg, d2, sycl::plus<float>()) *
                                    kScaleLog2E;
                                const float s3 =
                                    sycl::reduce_over_group(sg, d3, sycl::plus<float>()) *
                                    kScaleLog2E;
                                if (lane == g + 0) { my_score = s0; }
                                if (lane == g + 1) { my_score = s1; }
                                if (lane == g + 2) { my_score = s2; }
                                if (lane == g + 3) { my_score = s3; }
                                bmax = sycl::fmax(bmax, sycl::fmax(sycl::fmax(s0, s1),
                                                                   sycl::fmax(s2, s3)));
                            }
                        } else {
                            const int sub_n = sycl::min(16, keys_this - sub);
                            for (int k = 0; k < sub_n && (tile + sub + k) < end; ++k) {
                                const auto ku = sycl::bit_cast<sycl::vec<std::uint16_t, 8>>(
                                    k_slm[(sub + k) * 16 + lane]);
                                float dot = 0.0f;
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    dot = sycl::fma(q_reg[i], bf16_bits_to_f32(ku[i]), dot);
                                }
                                const float s =
                                    sycl::reduce_over_group(sg, dot, sycl::plus<float>()) *
                                    kScaleLog2E;
                                if (lane == k) { my_score = s; }
                                bmax = sycl::fmax(bmax, s);
                            }
                        }

                        const float prev   = m;
                        const float next_m = sycl::fmax(prev, bmax);
                        const float alpha  = (prev == kNegInf)
                                                 ? 0.0f
                                                 : (next_m > prev ? sycl::native::exp2(prev - next_m)
                                                                  : 1.0f);
                        m                  = next_m;
                        if (alpha != 1.0f) {
#pragma unroll
                            for (int i = 0; i < 8; ++i) { acc[i] *= alpha; }
                        }

                        // 1x exp2 per lane instead of 16x per lane!
                        const float p_lane =
                            (my_score > kNegInf) ? sycl::native::exp2(my_score - next_m) : 0.0f;
                        const float bsum = sycl::reduce_over_group(sg, p_lane, sycl::plus<float>());
                        if (full_sub) {
#pragma unroll
                            for (int g = 0; g < 16; g += 2) {
                                const float p0 = sycl::select_from_group(sg, p_lane, g + 0);
                                const float p1 = sycl::select_from_group(sg, p_lane, g + 1);
                                const auto vh0 = sycl::bit_cast<sycl::vec<Fp16, 8>>(
                                    v_slm[(sub + g + 0) * 16 + lane]);
                                const auto vh1 = sycl::bit_cast<sycl::vec<Fp16, 8>>(
                                    v_slm[(sub + g + 1) * 16 + lane]);
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    acc[i] = sycl::fma(p0, static_cast<float>(vh0[i]), acc[i]);
                                    acc[i] = sycl::fma(p1, static_cast<float>(vh1[i]), acc[i]);
                                }
                            }
                        } else {
                            const int sub_n = sycl::min(16, keys_this - sub);
                            for (int k = 0; k < sub_n && (tile + sub + k) < end; ++k) {
                                const float p = sycl::select_from_group(sg, p_lane, k);
                                const auto vh = sycl::bit_cast<sycl::vec<Fp16, 8>>(
                                    v_slm[(sub + k) * 16 + lane]);
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    acc[i] = sycl::fma(p, static_cast<float>(vh[i]), acc[i]);
                                }
                            }
                        }
                        z = sycl::fma(z, alpha, bsum);
                    }

                    if (tile + kStepK < tile_end) { sycl::group_barrier(item.get_group()); }
                }

                if (active_parts == 1) {
                    const float inv_z = z > 0.0f ? (1.0f / z) : 0.0f;
                    const Bf16* g_ptr = data + static_cast<std::int64_t>(col) * kStride + kGateOff +
                                        hh * kDim + lane * 8;
                    Bf16* out_ptr = out + base * kDim + lane * 8;
                    if constexpr (Aligned16) {
                        const auto gu = sycl::bit_cast<sycl::vec<std::uint16_t, 8>>(
                            *reinterpret_cast<const sycl::uint4*>(g_ptr));
                        sycl::vec<std::uint16_t, 8> ou;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            ou[i] = sycl::bit_cast<std::uint16_t>(
                                gated_bf16(acc[i] * inv_z, sycl::bit_cast<Bf16>(gu[i])));
                        }
                        *reinterpret_cast<sycl::uint4*>(out_ptr) = sycl::bit_cast<sycl::uint4>(ou);
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            out_ptr[i] = gated_bf16(acc[i] * inv_z, g_ptr[i]);
                        }
                    }
                    return;
                }

                if (lane == 0) {
                    dest[kDim]     = m;
                    dest[kDim + 1] = z;
                }
                if constexpr (Aligned16) {
                    *reinterpret_cast<sycl::float4*>(dest + lane * 8 + 0) =
                        sycl::float4(acc[0], acc[1], acc[2], acc[3]);
                    *reinterpret_cast<sycl::float4*>(dest + lane * 8 + 4) =
                        sycl::float4(acc[4], acc[5], acc[6], acc[7]);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) { dest[lane * 8 + i] = acc[i]; }
                }
            });
    });
}

// Multi-token shared-KV split decode (width >= 2, e.g., DFlash2 verify T=2..16):
// 16 SG16s (256 threads) per WG = Bq=8 verify tokens x 2 head-halves (M=8 Q heads per SG16).
// - Q[8,128] stays permanently resident in 256-GRF registers (0 spills, 0 RetryManager!).
// - Bank-conflict-free 32-bit VNNI K SLM + paired uint4 VNNI FP16 V SLM / direct 2D global V.
template <bool Sliding, bool Aligned16>
void launch_attend_decode_grouped(sycl::queue& queue, const Bf16* data, Batch batch, KvStore cache,
                                  int num_rows, int parts, float* scratch, Bf16* out) {
    constexpr int kBq          = 8;
    constexpr int kSgs         = kBq * 2;   // 16 SG16s (2 head-halves per token)
    constexpr int kThreads     = kSgs * 16; // 256
    constexpr int kStageKeys   = Sliding ? 40 : 32;
    constexpr int kKVnniStrU32 = kStageKeys; // 16B/64B-aligned stride for LSC block joint_matrix_load!
    constexpr int kKVnniStr    = 2 * kKVnniStrU32;
    constexpr int kVVnniStr    = 2 * kDim;
    constexpr int kDTiles      = kDim / 16; // 8
    const int width_groups     = (batch.width + kBq - 1) / kBq;

    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<Bf16, 1> k_vnni_slm(sycl::range<1>((kDim / 2) * kKVnniStr), h);
        sycl::local_accessor<Fp16, 1> v_slm(sycl::range<1>(kStageKeys * kDim), h);
        sycl::local_accessor<Fp16, 1> p_slm(sycl::range<1>(kSgs * 8 * 16), h);
        sycl::local_accessor<int, 1> meta_slm(sycl::range<1>(5 * kBq), h);

        h.parallel_for<AttendDecodeGroupedKernel<Sliding, Aligned16>>(
            sycl::nd_range<3>(sycl::range<3>(static_cast<std::size_t>(num_rows * width_groups),
                                             static_cast<std::size_t>(kHeads),
                                             static_cast<std::size_t>(parts) * kThreads),
                              sycl::range<3>(1, 1, kThreads)),
            Sg16Grf256Kernel{[=](sycl::nd_item<3> item) {
                const int wg_idx = static_cast<int>(item.get_group(0));
                const int r      = wg_idx / width_groups;
                const int wg     = wg_idx % width_groups;
                const int kv_h   = static_cast<int>(item.get_group(1));
                const int part   = static_cast<int>(item.get_group(2));

                const int row_len_cols = batch.lengths[r];
                if (row_len_cols <= 0) { return; }
                const int valid_cols = sycl::min(batch.width, row_len_cols);
                if (wg * kBq >= valid_cols) { return; }

                const int active_parts =
                    decode_grouped_row_active_parts<Sliding>(batch, r, row_len_cols, parts);
                if (part >= active_parts) { return; }

                auto sg         = item.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id()); // 0..15
                const int tok_w = sg_id >> 1;                                 // 0..7
                const int mh    = sg_id & 1;                                  // 0..1
                const int lane  = static_cast<int>(sg.get_local_linear_id());

                const int local = wg * kBq + tok_w;
                const int first = r * batch.width;
                const int col   = first + local;

                const bool active = local < valid_cols;
                bool has_work     = false;
                int past = 0, pos = 0, end = 0, tile_begin = 0, tile_end = 0;
                if (active) {
                    past            = batch.pos[first];
                    pos             = batch.pos[col];
                    end             = pos + 1;
                    const int begin = Sliding ? sycl::max(0, end - kWindow) : 0;
                    const int tiles = (end - begin + 15) / 16;
                    tile_begin      = begin + 16 * (tiles * part / active_parts);
                    tile_end        = begin + 16 * (tiles * (part + 1) / active_parts);
                    has_work        = tile_begin < tile_end;
                    if (!has_work && active_parts > 1 && lane < 8) {
                        const int hh    = kv_h * kGroup + mh * 8 + lane;
                        const auto base = static_cast<std::int64_t>(col) * kQueries + hh;
                        float* dest     = scratch + (base * parts + part) * kPartialStride;
                        dest[kDim]      = kNegInf;
                        dest[kDim + 1]  = 0.0f;
                    }
                }
                if (mh == 0 && lane == 0) {
                    meta_slm[0 * kBq + tok_w] = has_work ? 1 : 0;
                    meta_slm[1 * kBq + tok_w] = pos;
                    meta_slm[2 * kBq + tok_w] = end;
                    meta_slm[3 * kBq + tok_w] = tile_begin;
                    meta_slm[4 * kBq + tok_w] = tile_end;
                }
                sycl::group_barrier(item.get_group());

                int first_w = -1, last_w = -1;
                int min_tb = INT_MAX, max_tb = 0, max_te = 0, max_end = 0, max_span = 0;
#pragma unroll
                for (int i = 0; i < kBq; ++i) {
                    if (meta_slm[0 * kBq + i]) {
                        if (first_w < 0) { first_w = i; }
                        last_w       = i;
                        const int tb = meta_slm[3 * kBq + i];
                        const int te = meta_slm[4 * kBq + i];
                        min_tb       = sycl::min(min_tb, tb);
                        max_tb       = sycl::max(max_tb, tb);
                        max_te       = sycl::max(max_te, te);
                        max_span     = sycl::max(max_span, te - tb);
                        max_end      = sycl::max(max_end, meta_slm[2 * kBq + i]);
                    }
                }
                if (first_w < 0) { return; }

                const int pos0 = meta_slm[1 * kBq + first_w];
                bool fast      = (max_tb - min_tb) <= (Sliding ? 23 : 16);
                if (fast) {
                    for (int i = first_w; i <= last_w; ++i) {
                        if (!meta_slm[0 * kBq + i] || meta_slm[1 * kBq + i] != pos0 + (i - first_w)) {
                            fast = false;
                            break;
                        }
                    }
                }

                auto k_vnni_ptr = k_vnni_slm.template get_multi_ptr<sycl::access::decorated::no>();
                auto v_slm_fp16 = v_slm.template get_multi_ptr<sycl::access::decorated::no>();
                auto p_slm_ptr =
                    p_slm.template get_multi_ptr<sycl::access::decorated::no>() + sg_id * 128;

                // Keep Q[8, 128] permanently resident in GRF across all KV tiles!
                sycl_mat::joint_matrix<sycl::sub_group, Bf16, sycl_mat::use::a, 8, 16,
                                       sycl_mat::layout::row_major>
                    q_frag[kDTiles];
                if (has_work) {
                    const Bf16* q_gmem = data + static_cast<std::int64_t>(col) * kStride +
                                         (kv_h * kGroup + mh * 8) * kDim;
                    auto q_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                          sycl::access::decorated::no>(q_gmem);
#pragma unroll
                    for (int dt = 0; dt < kDTiles; ++dt) {
                        sycl_mat::joint_matrix_load(sg, q_frag[dt], q_ptr + dt * 16, kDim);
                    }
                }

                sycl_mat::joint_matrix<sycl::sub_group, float, sycl_mat::use::accumulator, 8, 16,
                                       sycl_mat::layout::dynamic>
                    acc[kDTiles];
#pragma unroll
                for (int dt = 0; dt < kDTiles; ++dt) {
                    sycl_mat::joint_matrix_fill(sg, acc[dt], 0.0f);
                }
                float m[8];
                float z[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    m[i] = kNegInf;
                    z[i] = 0.0f;
                }

                auto run_16key_vnni = [&](int tile, int srow, bool direct_v,
                                          const Fp16* v_gmem_row) {
                    sycl_mat::joint_matrix<sycl::sub_group, float, sycl_mat::use::accumulator, 8,
                                           16, sycl_mat::layout::dynamic>
                        sc;
                    sycl_mat::joint_matrix_fill(sg, sc, 0.0f);
#pragma unroll
                    for (int dt = 0; dt < kDTiles; ++dt) {
                        sycl_mat::joint_matrix<sycl::sub_group, Bf16, sycl_mat::use::b, 16, 16,
                                               sycl_mat::layout::ext_intel_packed>
                            k_frag;
                        sycl_mat::joint_matrix_load(
                            sg, k_frag, k_vnni_ptr + (dt * 8) * kKVnniStr + srow * 2, kKVnniStr);
                        sycl_mat::joint_matrix_mad(sg, sc, q_frag[dt], k_frag, sc);
                    }
                    float local_max[8];
                    float local_sum[8];
                    float rescale[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        local_max[i] = kNegInf;
                        local_sum[i] = 0.0f;
                    }
                    intel_mat::joint_matrix_apply(
                        sg, sc, [&](float& x, std::size_t ri, std::size_t ci) {
                            const int p_idx = tile + static_cast<int>(ci);
                            const float v   = (p_idx < end) ? (x * kScaleLog2E) : kNegInf;
                            x               = v;
                            local_max[ri]   = sycl::fmax(local_max[ri], v);
                        });
                    bool any_rescale = false;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float bmax =
                            sycl::reduce_over_group(sg, local_max[i], sycl::maximum<float>());
                        const float prev   = m[i];
                        const float next_m = sycl::fmax(prev, bmax);
                        float alpha        = 1.0f;
                        if (prev == kNegInf) {
                            alpha = 0.0f;
                        } else if (next_m > prev) {
                            alpha = sycl::native::exp2(prev - next_m);
                        }
                        m[i]        = next_m;
                        rescale[i]  = alpha;
                        any_rescale = any_rescale || (alpha != 1.0f);
                    }
                    if (any_rescale) {
#pragma unroll
                        for (int dt = 0; dt < kDTiles; ++dt) {
                            intel_mat::joint_matrix_apply(
                                sg, acc[dt], [&](float& x, std::size_t ri, std::size_t) {
                                    x *= rescale[ri];
                                });
                        }
                    }
                    intel_mat::joint_matrix_apply(
                        sg, sc, [&](float& x, std::size_t ri, std::size_t ci) {
                            const float p = (x > kNegInf) ? sycl::native::exp2(x - m[ri]) : 0.0f;
                            local_sum[ri] += p;
                            p_slm_ptr[ri * 16 + ci] = static_cast<Fp16>(p);
                        });
                    sycl::group_barrier(sg);
                    sycl_mat::joint_matrix<sycl::sub_group, Fp16, sycl_mat::use::a, 8, 16,
                                           sycl_mat::layout::row_major>
                        p_frag;
                    sycl_mat::joint_matrix_load(sg, p_frag, p_slm_ptr, 16);

                    if (direct_v) {
                        auto v_gptr =
                            sycl::address_space_cast<sycl::access::address_space::global_space,
                                                     sycl::access::decorated::no>(v_gmem_row);
#pragma unroll
                        for (int dt = 0; dt < kDTiles; ++dt) {
                            sycl_mat::joint_matrix<sycl::sub_group, Fp16, sycl_mat::use::b, 16, 16,
                                                   sycl_mat::layout::row_major>
                                v_frag;
                            sycl_mat::joint_matrix_load(sg, v_frag, v_gptr + dt * 16, kDim);
                            sycl_mat::joint_matrix_mad(sg, acc[dt], p_frag, v_frag, acc[dt]);
                        }
                    } else if constexpr (!Sliding) {
#pragma unroll
                        for (int dt = 0; dt < kDTiles; ++dt) {
                            sycl_mat::joint_matrix<sycl::sub_group, Fp16, sycl_mat::use::b, 16, 16,
                                                   sycl_mat::layout::ext_intel_packed>
                                v_frag;
                            sycl_mat::joint_matrix_load(
                                sg, v_frag, v_slm_fp16 + (srow >> 1) * kVVnniStr + dt * 32,
                                kVVnniStr);
                            sycl_mat::joint_matrix_mad(sg, acc[dt], p_frag, v_frag, acc[dt]);
                        }
                    } else {
#pragma unroll
                        for (int dt = 0; dt < kDTiles; ++dt) {
                            sycl_mat::joint_matrix<sycl::sub_group, Fp16, sycl_mat::use::b, 16, 16,
                                                   sycl_mat::layout::row_major>
                                v_frag;
                            sycl_mat::joint_matrix_load(sg, v_frag, v_slm_fp16 + srow * kDim + dt * 16,
                                                        kDim);
                            sycl_mat::joint_matrix_mad(sg, acc[dt], p_frag, v_frag, acc[dt]);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float bsum =
                            sycl::reduce_over_group(sg, local_sum[i], sycl::plus<float>());
                        z[i] = sycl::fma(z[i], rescale[i], bsum);
                    }
                };

                if (fast) {
                    const int past0 = batch.pos[first];
                    const int step_k =
                        Sliding ? ((max_tb - min_tb <= 7) ? 32 : 16) : ((max_tb == min_tb) ? 32 : 16);
                    const int subs       = step_k >> 4;
                    const int num_stages = (max_span + step_k - 1) / step_k;

                    for (int st = 0; st < num_stages; ++st) {
                        const int stage_base = min_tb + st * step_k;
                        const int max_needed =
                            sycl::min(max_te - stage_base, (max_tb - min_tb) + step_k);
                        const int stage_rows = sycl::min(kStageKeys, max_needed);
                        const bool direct_v =
                            Aligned16 && (stage_base + stage_rows <= past0) &&
                            (Sliding ? (((stage_base & (kWindow - 1)) + stage_rows) <= kWindow)
                                     : (stage_rows <= kPage &&
                                        ((stage_base % kPage) + stage_rows) <= kPage));

                        const Fp16* v_gbase =
                            direct_v ? (cache.v + cache.offset<Sliding>(r, kv_h, stage_base))
                                     : nullptr;

                        if (direct_v) {
                            const Bf16* k_gbase =
                                cache.k + cache.offset<Sliding>(r, kv_h, stage_base);
                            for (int kr = sg_id; kr < stage_rows; kr += kSgs) {
                                stage_k_vnni_row<Aligned16, kKVnniStr>(
                                    k_vnni_ptr, kr, k_gbase + kr * kDim, lane);
                            }
                        } else {
                            for (int kr = sg_id; kr < stage_rows; kr += kSgs) {
                                const int p = sycl::min(max_end - 1, stage_base + kr);
                                if (p < past0) {
                                    const auto off = cache.offset<Sliding>(r, kv_h, p);
                                    stage_k_vnni_row<Aligned16, kKVnniStr>(
                                        k_vnni_ptr, kr, cache.k + off, lane);
                                    stage_v_row_slm<Aligned16>(v_slm_fp16, kr, nullptr,
                                                               cache.v + off, true, !Sliding, lane);
                                } else {
                                    const Bf16* ks =
                                        data +
                                        static_cast<std::int64_t>(first + p - past0) * kStride +
                                        kQDim + kv_h * kDim;
                                    stage_k_vnni_row<Aligned16, kKVnniStr>(k_vnni_ptr, kr, ks,
                                                                           lane);
                                    stage_v_row_slm<Aligned16>(v_slm_fp16, kr, ks + kKvDim, nullptr,
                                                               false, !Sliding, lane);
                                }
                            }
                        }
                        sycl::group_barrier(item.get_group());

                        if (has_work) {
                            for (int sub = 0; sub < subs; ++sub) {
                                const int tile = tile_begin + st * step_k + sub * 16;
                                if (tile >= tile_end) { break; }
                                const int srow = tile - stage_base;
                                run_16key_vnni(tile, srow, direct_v,
                                               direct_v ? (v_gbase + srow * kDim) : nullptr);
                            }
                        }
                        if (st + 1 < num_stages) { sycl::group_barrier(item.get_group()); }
                    }
                } else {
                    for (int phase = 0; phase < 4; ++phase) {
                        const int my_slot   = tok_w - phase * 2;
                        const bool in_phase = has_work && (my_slot == 0 || my_slot == 1);
                        int max_tiles_phase = 0;
                        for (int s = 0; s < 2; ++s) {
                            const int w = phase * 2 + s;
                            if (meta_slm[0 * kBq + w]) {
                                const int nt =
                                    (meta_slm[4 * kBq + w] - meta_slm[3 * kBq + w] + 15) / 16;
                                max_tiles_phase = sycl::max(max_tiles_phase, nt);
                            }
                        }
                        for (int ti = 0; ti < max_tiles_phase; ++ti) {
                            if (in_phase) {
                                const int tile = tile_begin + ti * 16;
                                if (tile < tile_end) {
                                    for (int kr = mh; kr < 16; kr += 2) {
                                        const int p   = sycl::min(end - 1, tile + kr);
                                        const int dst = my_slot * 16 + kr;
                                        if (p < past) {
                                            const auto off = cache.offset<Sliding>(r, kv_h, p);
                                            stage_k_vnni_row<Aligned16, kKVnniStr>(
                                                k_vnni_ptr, dst, cache.k + off, lane);
                                            stage_v_row_slm<Aligned16>(v_slm_fp16, dst, nullptr,
                                                                       cache.v + off, true,
                                                                       !Sliding, lane);
                                        } else {
                                            const Bf16* ks =
                                                data +
                                                static_cast<std::int64_t>(first + p - past) *
                                                    kStride +
                                                kQDim + kv_h * kDim;
                                            stage_k_vnni_row<Aligned16, kKVnniStr>(
                                                k_vnni_ptr, dst, ks, lane);
                                            stage_v_row_slm<Aligned16>(v_slm_fp16, dst, ks + kKvDim,
                                                                       nullptr, false, !Sliding,
                                                                       lane);
                                        }
                                    }
                                }
                            }
                            sycl::group_barrier(item.get_group());
                            if (in_phase) {
                                const int tile = tile_begin + ti * 16;
                                if (tile < tile_end) {
                                    run_16key_vnni(tile, my_slot * 16, false, nullptr);
                                }
                            }
                            sycl::group_barrier(item.get_group());
                        }
                    }
                }

                if (!has_work) { return; }
                if (active_parts == 1) {
                    const Bf16* cur = data + static_cast<std::int64_t>(col) * kStride;
                    float inv_z[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) { inv_z[i] = z[i] > 0.0f ? (1.0f / z[i]) : 0.0f; }
#pragma unroll
                    for (int dt = 0; dt < kDTiles; ++dt) {
                        intel_mat::joint_matrix_apply(
                            sg, acc[dt], [&](float& x, std::size_t ri, std::size_t ci) {
                                const int hh    = kv_h * kGroup + mh * 8 + static_cast<int>(ri);
                                const int d_idx = dt * 16 + static_cast<int>(ci);
                                const auto base = static_cast<std::int64_t>(col) * kQueries + hh;
                                out[base * kDim + d_idx] =
                                    gated_bf16(x * inv_z[ri], cur[kGateOff + hh * kDim + d_idx]);
                            });
                    }
                    return;
                }
                if (lane < 8) {
                    const int hh    = kv_h * kGroup + mh * 8 + lane;
                    const auto base = static_cast<std::int64_t>(col) * kQueries + hh;
                    float* dest     = scratch + (base * parts + part) * kPartialStride;
                    dest[kDim]      = m[lane];
                    dest[kDim + 1]  = z[lane];
                }
#pragma unroll
                for (int dt = 0; dt < kDTiles; ++dt) {
                    intel_mat::joint_matrix_apply(
                        sg, acc[dt], [&](float& x, std::size_t ri, std::size_t ci) {
                            const int hh    = kv_h * kGroup + mh * 8 + static_cast<int>(ri);
                            const auto base = static_cast<std::int64_t>(col) * kQueries + hh;
                            float* dest     = scratch + (base * parts + part) * kPartialStride;
                            dest[dt * 16 + static_cast<int>(ci)] = x;
                        });
                }
            }});
    });
}

// Flash-GQA-16:1 Prefill (ragged single & multi-sequence):
// 16 SG16s (256 threads) = Bq=8 consecutive tokens x 2 head-halves (M=8 Q heads per SG16).
// - Q[8,128] stays permanently resident in 256-GRF registers (0 spills, 0 RetryManager!).
// - Bank-conflict-free 32-bit VNNI K SLM + paired uint4 VNNI FP16 V SLM / direct 2D global V.
// - Begin-aligned StepK=64 online softmax preserves 0-bit chunk invariance!
template <bool Sliding, bool Aligned16>
void launch_attend_prefill(sycl::queue& queue, const Bf16* data, Batch batch, KvStore cache,
                           Bf16* out) {
    constexpr int kBq          = 8;
    constexpr int kSgs         = kBq * 2;   // 16 SG16s (2 head-halves per token)
    constexpr int kThreads     = kSgs * 16; // 256
    constexpr int kStepK       = 64;
    constexpr int kKTiles      = kStepK / 16;                  // 4
    constexpr int kStageKeys   = kStepK + (Sliding ? kBq : 0); // 64 (global) or 72 (sliding)
    constexpr int kKVnniStrU32 = kStageKeys;                   // 32B/64B-aligned for LSC block load!
    constexpr int kKVnniStr    = 2 * kKVnniStrU32;             // 128 (global) or 144 (sliding)
    constexpr int kVVnniStr    = 2 * kDim;                     // 256
    constexpr int kDTiles      = kDim / 16;                    // 8
    const int num_q_blocks     = (batch.n + kBq - 1) / kBq;

    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<Bf16, 1> k_vnni_slm(sycl::range<1>((kDim / 2) * kKVnniStr), h);
        sycl::local_accessor<Fp16, 1> v_slm(sycl::range<1>(kStageKeys * kDim), h);
        sycl::local_accessor<Fp16, 1> p_slm(sycl::range<1>(kSgs * 8 * 16), h);
        sycl::local_accessor<int, 1> meta_slm(sycl::range<1>(5 * kBq), h);

        h.parallel_for<AttendPrefillKernel<Sliding, Aligned16>>(
            sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(kHeads),
                                             static_cast<std::size_t>(num_q_blocks) * kThreads),
                              sycl::range<2>(1, kThreads)),
            Sg16Grf256Kernel{[=](sycl::nd_item<2> item) {
                const int kv_h     = static_cast<int>(item.get_group(0));
                const int col_base = (num_q_blocks - 1 - static_cast<int>(item.get_group(1))) * kBq;
                auto sg            = item.get_sub_group();
                const int sg_id    = static_cast<int>(sg.get_group_linear_id()); // 0..15
                const int tok_w    = sg_id >> 1;                                 // 0..7
                const int mh       = sg_id & 1;                                  // 0..1
                const int lane     = static_cast<int>(sg.get_local_linear_id());
                const int col      = col_base + tok_w;

                bool active = false;
                int r = -1, first = 0, past = 0, pos = 0, end = 0, begin = 0;
                if (col < batch.n) {
                    r     = batch.row(col);
                    first = batch.start(r);
                    if (col - first < batch.lengths[r]) {
                        active = true;
                        past   = batch.pos[first];
                        pos    = batch.pos[col];
                        end    = pos + 1;
                        begin  = Sliding ? sycl::max(0, end - kWindow) : 0;
                    }
                }
                if (mh == 0 && lane == 0) {
                    meta_slm[0 * kBq + tok_w] = active ? 1 : 0;
                    meta_slm[1 * kBq + tok_w] = r;
                    meta_slm[2 * kBq + tok_w] = pos;
                    meta_slm[3 * kBq + tok_w] = first;
                    meta_slm[4 * kBq + tok_w] = past;
                }
                sycl::group_barrier(item.get_group());

                int first_a = -1, last_a = -1;
#pragma unroll
                for (int i = 0; i < kBq; ++i) {
                    if (meta_slm[0 * kBq + i]) {
                        if (first_a < 0) { first_a = i; }
                        last_a = i;
                    }
                }
                if (first_a < 0) { return; }

                const int row0     = meta_slm[1 * kBq + first_a];
                const int pos0     = meta_slm[2 * kBq + first_a];
                const int first0   = meta_slm[3 * kBq + first_a];
                const int past0    = meta_slm[4 * kBq + first_a];
                const int pos_last = meta_slm[2 * kBq + last_a];
                bool fast          = true;
                for (int i = first_a; i <= last_a; ++i) {
                    if (!meta_slm[0 * kBq + i] || meta_slm[1 * kBq + i] != row0 ||
                        meta_slm[2 * kBq + i] != pos0 + (i - first_a) ||
                        meta_slm[3 * kBq + i] != first0 || meta_slm[4 * kBq + i] != past0) {
                        fast = false;
                        break;
                    }
                }

                auto k_vnni_ptr = k_vnni_slm.template get_multi_ptr<sycl::access::decorated::no>();
                auto v_slm_fp16 = v_slm.template get_multi_ptr<sycl::access::decorated::no>();
                auto p_slm_ptr =
                    p_slm.template get_multi_ptr<sycl::access::decorated::no>() + sg_id * 128;

                const Bf16* cur = data + static_cast<std::int64_t>(col) * kStride;

                // Keep Q[8, 128] permanently resident in GRF across all stages!
                sycl_mat::joint_matrix<sycl::sub_group, Bf16, sycl_mat::use::a, 8, 16,
                                       sycl_mat::layout::row_major>
                    q_frag[kDTiles];
                if (active) {
                    const Bf16* q_gmem = cur + (kv_h * kGroup + mh * 8) * kDim;
                    auto q_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                          sycl::access::decorated::no>(q_gmem);
#pragma unroll
                    for (int dt = 0; dt < kDTiles; ++dt) {
                        sycl_mat::joint_matrix_load(sg, q_frag[dt], q_ptr + dt * 16, kDim);
                    }
                }

                sycl_mat::joint_matrix<sycl::sub_group, float, sycl_mat::use::accumulator, 8, 16,
                                       sycl_mat::layout::dynamic>
                    acc[kDTiles];
#pragma unroll
                for (int dt = 0; dt < kDTiles; ++dt) {
                    sycl_mat::joint_matrix_fill(sg, acc[dt], 0.0f);
                }
                float m[8];
                float z[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    m[i] = kNegInf;
                    z[i] = 0.0f;
                }

                if (fast) {
                    const int min_begin     = Sliding ? sycl::max(0, pos0 + 1 - kWindow) : 0;
                    const int max_end       = pos_last + 1;
                    const int num_stages    = (max_end - min_begin + kStepK - 1) / kStepK;
                    const int smem_row_base = Sliding ? (begin - min_begin) : 0;

                    for (int st = 0; st < num_stages; ++st) {
                        const int stage_base = min_begin + st * kStepK;
                        const bool direct_v =
                            Aligned16 && (stage_base + kStageKeys <= past0) &&
                            (Sliding ? (((stage_base & (kWindow - 1)) + kStageKeys) <= kWindow)
                                     : (kStageKeys <= kPage &&
                                        ((stage_base % kPage) + kStageKeys) <= kPage));

                        const Fp16* v_gbase =
                            direct_v ? (cache.v + cache.offset<Sliding>(row0, kv_h, stage_base))
                                     : nullptr;

                        if (direct_v) {
                            const Bf16* k_gbase =
                                cache.k + cache.offset<Sliding>(row0, kv_h, stage_base);
                            for (int kr = sg_id; kr < kStageKeys; kr += kSgs) {
                                stage_k_vnni_row<Aligned16, kKVnniStr>(
                                    k_vnni_ptr, kr, k_gbase + kr * kDim, lane);
                            }
                        } else {
                            for (int kr = sg_id; kr < kStageKeys; kr += kSgs) {
                                const int p = sycl::min(max_end - 1, stage_base + kr);
                                if (p < past0) {
                                    const auto off = cache.offset<Sliding>(row0, kv_h, p);
                                    stage_k_vnni_row<Aligned16, kKVnniStr>(
                                        k_vnni_ptr, kr, cache.k + off, lane);
                                    stage_v_row_slm<Aligned16>(v_slm_fp16, kr, nullptr,
                                                               cache.v + off, true, !Sliding, lane);
                                } else {
                                    const Bf16* ks =
                                        data +
                                        static_cast<std::int64_t>(first0 + p - past0) * kStride +
                                        kQDim + kv_h * kDim;
                                    stage_k_vnni_row<Aligned16, kKVnniStr>(k_vnni_ptr, kr, ks,
                                                                           lane);
                                    stage_v_row_slm<Aligned16>(v_slm_fp16, kr, ks + kKvDim, nullptr,
                                                               false, !Sliding, lane);
                                }
                            }
                        }
                        sycl::group_barrier(item.get_group());

                        const int tile = begin + st * kStepK;
                        if (active && tile < end) {
                            const bool full_tile = (tile + kStepK <= end);

                            sycl_mat::joint_matrix<sycl::sub_group, float,
                                                   sycl_mat::use::accumulator, 8, 16,
                                                   sycl_mat::layout::dynamic>
                                scores[kKTiles];
#pragma unroll
                            for (int kt = 0; kt < kKTiles; ++kt) {
                                sycl_mat::joint_matrix_fill(sg, scores[kt], 0.0f);
                            }
#pragma unroll
                            for (int dt = 0; dt < kDTiles; ++dt) {
#pragma unroll
                                for (int kt = 0; kt < kKTiles; ++kt) {
                                    sycl_mat::joint_matrix<sycl::sub_group, Bf16, sycl_mat::use::b,
                                                           16, 16,
                                                           sycl_mat::layout::ext_intel_packed>
                                        k_frag;
                                    const int srow = smem_row_base + kt * 16;
                                    sycl_mat::joint_matrix_load(
                                        sg, k_frag,
                                        k_vnni_ptr + (dt * 8) * kKVnniStr + srow * 2, kKVnniStr);
                                    sycl_mat::joint_matrix_mad(sg, scores[kt], q_frag[dt], k_frag,
                                                               scores[kt]);
                                }
                            }

                            // Begin-aligned StepK=64 online softmax (bit-exact chunk invariance!).
                            float local_max[8];
#pragma unroll
                            for (int i = 0; i < 8; ++i) { local_max[i] = kNegInf; }
#pragma unroll
                            for (int kt = 0; kt < kKTiles; ++kt) {
                                const int k_base = tile + kt * 16;
                                intel_mat::joint_matrix_apply(
                                    sg, scores[kt], [&](float& x, std::size_t ri, std::size_t ci) {
                                        float v = x;
                                        if (!full_tile && (k_base + static_cast<int>(ci) >= end)) {
                                            v = kNegInf;
                                        }
                                        x             = v;
                                        local_max[ri] = sycl::fmax(local_max[ri], v);
                                    });
                            }

                            float rescale[8];
                            float m_l2[8];
                            bool any_rescale = false;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const float bmax = sycl::reduce_over_group(
                                    sg, local_max[i], sycl::maximum<float>());
                                const float prev    = m[i];
                                const float next_m  = sycl::fmax(prev, bmax);
                                const float next_l2 = next_m * kScaleLog2E;
                                float alpha         = 1.0f;
                                if (prev == kNegInf) {
                                    alpha = 0.0f;
                                } else if (next_m > prev) {
                                    alpha =
                                        sycl::native::exp2(sycl::fma(prev, kScaleLog2E, -next_l2));
                                }
                                m[i]        = next_m;
                                m_l2[i]     = next_l2;
                                rescale[i]  = alpha;
                                any_rescale = any_rescale || (alpha != 1.0f);
                            }
                            if (any_rescale) {
#pragma unroll
                                for (int dt = 0; dt < kDTiles; ++dt) {
                                    intel_mat::joint_matrix_apply(
                                        sg, acc[dt], [&](float& x, std::size_t ri, std::size_t) {
                                            x *= rescale[ri];
                                        });
                                }
                            }

                            auto v_gptr =
                                sycl::address_space_cast<sycl::access::address_space::global_space,
                                                         sycl::access::decorated::no>(v_gbase);

                            float local_sum[8];
#pragma unroll
                            for (int i = 0; i < 8; ++i) { local_sum[i] = 0.0f; }

#pragma unroll
                            for (int kt = 0; kt < kKTiles; ++kt) {
                                intel_mat::joint_matrix_apply(
                                    sg, scores[kt],
                                    [&](float& x, std::size_t ri, std::size_t ci) {
                                        const float p =
                                            (x > kNegInf)
                                                ? sycl::native::exp2(
                                                      sycl::fma(x, kScaleLog2E, -m_l2[ri]))
                                                : 0.0f;
                                        local_sum[ri] += p;
                                        p_slm_ptr[ri * 16 + ci] = static_cast<Fp16>(p);
                                    });
                                sycl::group_barrier(sg);

                                sycl_mat::joint_matrix<sycl::sub_group, Fp16, sycl_mat::use::a, 8,
                                                       16, sycl_mat::layout::row_major>
                                    p_frag;
                                sycl_mat::joint_matrix_load(sg, p_frag, p_slm_ptr, 16);

                                const int srow = smem_row_base + kt * 16;
                                if (direct_v) {
#pragma unroll
                                    for (int dt = 0; dt < kDTiles; ++dt) {
                                        sycl_mat::joint_matrix<sycl::sub_group, Fp16,
                                                               sycl_mat::use::b, 16, 16,
                                                               sycl_mat::layout::row_major>
                                            v_frag;
                                        sycl_mat::joint_matrix_load(
                                            sg, v_frag, v_gptr + srow * kDim + dt * 16, kDim);
                                        sycl_mat::joint_matrix_mad(sg, acc[dt], p_frag, v_frag,
                                                                   acc[dt]);
                                    }
                                } else if constexpr (!Sliding) {
#pragma unroll
                                    for (int dt = 0; dt < kDTiles; ++dt) {
                                        sycl_mat::joint_matrix<sycl::sub_group, Fp16,
                                                               sycl_mat::use::b, 16, 16,
                                                               sycl_mat::layout::ext_intel_packed>
                                            v_frag;
                                        sycl_mat::joint_matrix_load(
                                            sg, v_frag,
                                            v_slm_fp16 + (srow >> 1) * kVVnniStr + dt * 32,
                                            kVVnniStr);
                                        sycl_mat::joint_matrix_mad(sg, acc[dt], p_frag, v_frag,
                                                                   acc[dt]);
                                    }
                                } else {
#pragma unroll
                                    for (int dt = 0; dt < kDTiles; ++dt) {
                                        sycl_mat::joint_matrix<sycl::sub_group, Fp16,
                                                               sycl_mat::use::b, 16, 16,
                                                               sycl_mat::layout::row_major>
                                            v_frag;
                                        sycl_mat::joint_matrix_load(
                                            sg, v_frag, v_slm_fp16 + srow * kDim + dt * 16, kDim);
                                        sycl_mat::joint_matrix_mad(sg, acc[dt], p_frag, v_frag,
                                                                   acc[dt]);
                                    }
                                }
                            }

#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const float bsum = sycl::reduce_over_group(
                                    sg, local_sum[i], sycl::plus<float>());
                                z[i] = sycl::fma(z[i], rescale[i], bsum);
                            }
                        }

                        if (st + 1 < num_stages) { sycl::group_barrier(item.get_group()); }
                    }
                } else {
                    // Ragged multi-sequence boundary fallback: 2 phases of 4 tokens (4 x 16 = 64 rows).
                    for (int phase = 0; phase < 2; ++phase) {
                        const int my_slot   = tok_w - phase * 4;
                        const bool in_phase = active && (my_slot >= 0 && my_slot < 4);
                        int max_tiles_phase = 0;
                        for (int s = 0; s < 4; ++s) {
                            const int w = phase * 4 + s;
                            if (meta_slm[0 * kBq + w]) {
                                const int we = meta_slm[2 * kBq + w] + 1;
                                const int wb = Sliding ? sycl::max(0, we - kWindow) : 0;
                                max_tiles_phase = sycl::max(max_tiles_phase, (we - wb + 15) / 16);
                            }
                        }
                        for (int ti = 0; ti < max_tiles_phase; ++ti) {
                            const int tile = begin + ti * 16;
                            if (in_phase && tile < end) {
                                for (int kr = mh; kr < 16; kr += 2) {
                                    const int p   = sycl::min(end - 1, tile + kr);
                                    const int dst = my_slot * 16 + kr;
                                    if (p < past) {
                                        const auto off = cache.offset<Sliding>(r, kv_h, p);
                                        stage_k_vnni_row<Aligned16, kKVnniStr>(
                                            k_vnni_ptr, dst, cache.k + off, lane);
                                        stage_v_row_slm<Aligned16>(v_slm_fp16, dst, nullptr,
                                                                   cache.v + off, true, !Sliding,
                                                                   lane);
                                    } else {
                                        const Bf16* ks =
                                            data +
                                            static_cast<std::int64_t>(first + p - past) * kStride +
                                            kQDim + kv_h * kDim;
                                        stage_k_vnni_row<Aligned16, kKVnniStr>(k_vnni_ptr, dst, ks,
                                                                               lane);
                                        stage_v_row_slm<Aligned16>(v_slm_fp16, dst, ks + kKvDim,
                                                                   nullptr, false, !Sliding, lane);
                                    }
                                }
                            }
                            sycl::group_barrier(item.get_group());

                            if (in_phase && tile < end) {
                                const int srow = my_slot * 16;
                                sycl_mat::joint_matrix<sycl::sub_group, float,
                                                       sycl_mat::use::accumulator, 8, 16,
                                                       sycl_mat::layout::dynamic>
                                    sc;
                                sycl_mat::joint_matrix_fill(sg, sc, 0.0f);
#pragma unroll
                                for (int dt = 0; dt < kDTiles; ++dt) {
                                    sycl_mat::joint_matrix<sycl::sub_group, Bf16, sycl_mat::use::b,
                                                           16, 16,
                                                           sycl_mat::layout::ext_intel_packed>
                                        k_frag;
                                    sycl_mat::joint_matrix_load(
                                        sg, k_frag,
                                        k_vnni_ptr + (dt * 8) * kKVnniStr + srow * 2, kKVnniStr);
                                    sycl_mat::joint_matrix_mad(sg, sc, q_frag[dt], k_frag, sc);
                                }
                                float local_max[8];
                                float local_sum[8];
                                float rescale[8];
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    local_max[i] = kNegInf;
                                    local_sum[i] = 0.0f;
                                }
                                intel_mat::joint_matrix_apply(
                                    sg, sc, [&](float& x, std::size_t ri, std::size_t ci) {
                                        const int p_idx = tile + static_cast<int>(ci);
                                        const float v =
                                            (p_idx < end) ? (x * kScaleLog2E) : kNegInf;
                                        x             = v;
                                        local_max[ri] = sycl::fmax(local_max[ri], v);
                                    });
                                bool any_rescale = false;
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    const float bmax = sycl::reduce_over_group(
                                        sg, local_max[i], sycl::maximum<float>());
                                    const float prev   = m[i];
                                    const float next_m = sycl::fmax(prev, bmax);
                                    float alpha        = 1.0f;
                                    if (prev == kNegInf) {
                                        alpha = 0.0f;
                                    } else if (next_m > prev) {
                                        alpha = sycl::native::exp2(prev - next_m);
                                    }
                                    m[i]        = next_m;
                                    rescale[i]  = alpha;
                                    any_rescale = any_rescale || (alpha != 1.0f);
                                }
                                if (any_rescale) {
#pragma unroll
                                    for (int dt = 0; dt < kDTiles; ++dt) {
                                        intel_mat::joint_matrix_apply(
                                            sg, acc[dt],
                                            [&](float& x, std::size_t ri, std::size_t) {
                                                x *= rescale[ri];
                                            });
                                    }
                                }
                                intel_mat::joint_matrix_apply(
                                    sg, sc, [&](float& x, std::size_t ri, std::size_t ci) {
                                        const float p =
                                            (x > kNegInf) ? sycl::native::exp2(x - m[ri]) : 0.0f;
                                        local_sum[ri] += p;
                                        p_slm_ptr[ri * 16 + ci] = static_cast<Fp16>(p);
                                    });
                                sycl::group_barrier(sg);
                                sycl_mat::joint_matrix<sycl::sub_group, Fp16, sycl_mat::use::a, 8,
                                                       16, sycl_mat::layout::row_major>
                                    p_frag;
                                sycl_mat::joint_matrix_load(sg, p_frag, p_slm_ptr, 16);
                                if constexpr (!Sliding) {
#pragma unroll
                                    for (int dt = 0; dt < kDTiles; ++dt) {
                                        sycl_mat::joint_matrix<sycl::sub_group, Fp16,
                                                               sycl_mat::use::b, 16, 16,
                                                               sycl_mat::layout::ext_intel_packed>
                                            v_frag;
                                        sycl_mat::joint_matrix_load(
                                            sg, v_frag,
                                            v_slm_fp16 + (srow >> 1) * kVVnniStr + dt * 32,
                                            kVVnniStr);
                                        sycl_mat::joint_matrix_mad(sg, acc[dt], p_frag, v_frag,
                                                                   acc[dt]);
                                    }
                                } else {
#pragma unroll
                                    for (int dt = 0; dt < kDTiles; ++dt) {
                                        sycl_mat::joint_matrix<sycl::sub_group, Fp16,
                                                               sycl_mat::use::b, 16, 16,
                                                               sycl_mat::layout::row_major>
                                            v_frag;
                                        sycl_mat::joint_matrix_load(
                                            sg, v_frag, v_slm_fp16 + srow * kDim + dt * 16, kDim);
                                        sycl_mat::joint_matrix_mad(sg, acc[dt], p_frag, v_frag,
                                                                   acc[dt]);
                                    }
                                }
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    const float bsum = sycl::reduce_over_group(
                                        sg, local_sum[i], sycl::plus<float>());
                                    z[i] = sycl::fma(z[i], rescale[i], bsum);
                                }
                            }
                            sycl::group_barrier(item.get_group());
                        }
                    }
                }

                if (!active) { return; }
                float inv_z[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) { inv_z[i] = z[i] > 0.0f ? (1.0f / z[i]) : 0.0f; }
#pragma unroll
                for (int dt = 0; dt < kDTiles; ++dt) {
                    intel_mat::joint_matrix_apply(
                        sg, acc[dt], [&](float& x, std::size_t ri, std::size_t ci) {
                            const int hh    = kv_h * kGroup + mh * 8 + static_cast<int>(ri);
                            const int d_idx = dt * 16 + static_cast<int>(ci);
                            const auto base = static_cast<std::int64_t>(col) * kQueries + hh;
                            out[base * kDim + d_idx] =
                                gated_bf16(x * inv_z[ri], cur[kGateOff + hh * kDim + d_idx]);
                        });
                }
            }});
    });
}

template <bool Sliding, bool Grouped, bool Aligned16>
void launch_merge(sycl::queue& queue, const Bf16* data, Batch batch, int parts,
                  const float* scratch, Bf16* out) {
    constexpr int kSgsPerWg = 4;
    constexpr int kThreads  = kSgsPerWg * 16; // 64
    const int total_heads   = batch.n * kQueries;
    const int num_wgs       = (total_heads + kSgsPerWg - 1) / kSgsPerWg;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for<MergeKernel<Sliding, Grouped, Aligned16>>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(num_wgs) * kThreads),
                              sycl::range<1>(kThreads)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg        = item.get_sub_group();
                const int head = static_cast<int>(item.get_group(0)) * kSgsPerWg +
                                 static_cast<int>(sg.get_group_linear_id());
                if (head >= total_heads) { return; }

                const int col          = head / kQueries;
                const int r            = batch.row(col);
                const int first        = batch.start(r);
                const int row_len_cols = batch.lengths[r];
                if (col - first >= row_len_cols) { return; }

                int active_parts = parts;
                if constexpr (Grouped) {
                    active_parts =
                        decode_grouped_row_active_parts<Sliding>(batch, r, row_len_cols, parts);
                } else {
                    active_parts = decode_single_col_active_parts<Sliding>(batch, col, parts);
                }
                if (active_parts <= 1) { return; }

                const int lane = static_cast<int>(sg.get_local_linear_id());
                const float* src =
                    scratch + static_cast<std::int64_t>(head) * parts * kPartialStride;

                float m    = kNegInf;
                float p_m0 = kNegInf;
                if (active_parts <= 16) {
                    p_m0 = (lane < active_parts) ? src[lane * kPartialStride + kDim] : kNegInf;
                    m    = sycl::reduce_over_group(sg, p_m0, sycl::maximum<float>());
                } else {
                    for (int i = lane; i < active_parts; i += 16) {
                        m = sycl::fmax(m, src[i * kPartialStride + kDim]);
                    }
                    m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
                }

                float z_lane = 0.0f;
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int base = 0; base < active_parts; base += 16) {
                    const int idx   = base + lane;
                    const float p_m = (base == 0 && active_parts <= 16)
                                          ? p_m0
                                          : ((idx < active_parts) ? src[idx * kPartialStride + kDim]
                                                                  : kNegInf);
                    const float a   = (p_m > kNegInf && m > kNegInf)
                                          ? sycl::native::exp2(p_m - m)
                                          : 0.0f;
                    if (a != 0.0f) {
                        z_lane = sycl::fma(a, src[idx * kPartialStride + kDim + 1], z_lane);
                    }
                    const int chunk = sycl::min(16, active_parts - base);
                    for (int k = 0; k < chunk; ++k) {
                        const float w = sycl::select_from_group(sg, a, k);
                        if (w != 0.0f) {
                            const float* p_src = src + (base + k) * kPartialStride + lane * 8;
                            if constexpr (Aligned16) {
                                const sycl::float4 v0 = *reinterpret_cast<const sycl::float4*>(p_src);
                                const sycl::float4 v1 =
                                    *reinterpret_cast<const sycl::float4*>(p_src + 4);
                                acc[0] = sycl::fma(w, v0.x(), acc[0]);
                                acc[1] = sycl::fma(w, v0.y(), acc[1]);
                                acc[2] = sycl::fma(w, v0.z(), acc[2]);
                                acc[3] = sycl::fma(w, v0.w(), acc[3]);
                                acc[4] = sycl::fma(w, v1.x(), acc[4]);
                                acc[5] = sycl::fma(w, v1.y(), acc[5]);
                                acc[6] = sycl::fma(w, v1.z(), acc[6]);
                                acc[7] = sycl::fma(w, v1.w(), acc[7]);
                            } else {
#pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    acc[j] = sycl::fma(w, p_src[j], acc[j]);
                                }
                            }
                        }
                    }
                }

                const float z     = sycl::reduce_over_group(sg, z_lane, sycl::plus<float>());
                const float inv_z = z > 0.0f ? (1.0f / z) : 0.0f;
                const Bf16* g_ptr = data + static_cast<std::int64_t>(col) * kStride + kGateOff +
                                    (head % kQueries) * kDim + lane * 8;
                Bf16* out_ptr = out + static_cast<std::int64_t>(head) * kDim + lane * 8;
                if constexpr (Aligned16) {
                    const auto gu = sycl::bit_cast<sycl::vec<std::uint16_t, 8>>(
                        *reinterpret_cast<const sycl::uint4*>(g_ptr));
                    sycl::vec<std::uint16_t, 8> ou;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        ou[j] = sycl::bit_cast<std::uint16_t>(
                            gated_bf16(acc[j] * inv_z, sycl::bit_cast<Bf16>(gu[j])));
                    }
                    *reinterpret_cast<sycl::uint4*>(out_ptr) = sycl::bit_cast<sycl::uint4>(ou);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        out_ptr[j] = gated_bf16(acc[j] * inv_z, g_ptr[j]);
                    }
                }
            });
    });
}

template <bool Sliding, bool Commit, bool Aligned16>
void launch_publish(sycl::queue& queue, const Bf16* data, Batch batch, KvStore cache,
                    const Bf16* keys, const Bf16* values) {
    constexpr int kThreads = kHeads * 16; // 32 threads = 2 SG16s = 1 token (8 elems/lane)
    queue.submit([&](sycl::handler& h) {
        h.parallel_for<PublishKernel<Sliding, Commit, Aligned16>>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(batch.n) * kThreads),
                              sycl::range<1>(kThreads)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int col   = static_cast<int>(item.get_group(0));
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int kv_h  = tid >> 4; // 0..1
                const int lane  = tid & 15; // 0..15
                const int r     = batch.row(col);
                const int local = col - batch.start(r);
                if (local >= batch.lengths[r]) { return; }
                if constexpr (Sliding) {
                    if (local + kWindow < batch.lengths[r]) { return; }
                }
                const int elem_off = lane * 8;
                const Bf16* src_k  = nullptr;
                const Bf16* src_v  = nullptr;
                if constexpr (Commit) {
                    const auto base =
                        static_cast<std::int64_t>(col) * kKvDim + kv_h * kDim + elem_off;
                    src_k = keys + base;
                    src_v = values + base;
                } else {
                    const auto base = static_cast<std::int64_t>(col) * kStride + kQDim +
                                      kv_h * kDim + elem_off;
                    src_k = data + base;
                    src_v = data + base + kKvDim;
                }
                const auto off = cache.offset<Sliding>(r, kv_h, batch.pos[col]) + elem_off;
                if constexpr (Aligned16) {
                    *reinterpret_cast<sycl::uint4*>(cache.k + off) =
                        *reinterpret_cast<const sycl::uint4*>(src_k);
                    *reinterpret_cast<sycl::uint4*>(cache.v + off) =
                        bf16x8_to_fp16x8_rne_u4(*reinterpret_cast<const sycl::uint4*>(src_v));
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        cache.k[off + i] = src_k[i];
                        cache.v[off + i] =
                            sycl::bit_cast<Fp16>(f32_to_fp16_bits_rne(bf16_to_f32(src_v[i])));
                    }
                }
            });
    });
}

KvStore make_ring(const CyclicKVCacheLayerView& c, int num_rows, Device device) {
    if (c.capacity != kWindow || c.padded_capacity != kWindow || c.head_dim != kDim ||
        c.num_kv_heads != kHeads || c.storage != KvCacheStorage::BFloat16 ||
        c.k.records.byte_offsets.data != c.v.records.byte_offsets.data ||
        c.k.records.byte_offsets.ne[0] != num_rows) {
        throw std::invalid_argument("grouped_attention: invalid ring");
    }
    op::state_field(c.k, DType::BF16, {kDim, kWindow, kHeads}, 4, kName, "keys", device);
    op::state_field(c.v, DType::FP16, {kDim, kWindow, kHeads}, 4, kName, "values", device);
    return {op::state_field_base<Bf16>(c.k), op::state_field_base<Fp16>(c.v),
            static_cast<const std::int64_t*>(c.k.records.byte_offsets.data), nullptr, 0};
}

int batch_rows(const GroupedAttentionBatch& b) {
    return b.ragged ? b.ragged->num_seqs() : b.valid_columns.ne[0];
}

Batch check_batch(const GroupedAttentionBatch& b, int n, Device device) {
    const int r = batch_rows(b);
    if (r <= 0 || b.width <= 0 ||
        (b.ragged ? b.ragged->total_tokens() != n : static_cast<std::int64_t>(b.width) * r != n)) {
        throw std::invalid_argument("grouped_attention: row extents differ");
    }
    const auto i32 = [&](const Tensor& t, int count) {
        op::tensor(t, DType::I32, {count}, 4, kName, "batch metadata", device);
        return static_cast<const int*>(t.data);
    };
    return {i32(b.positions, n),
            i32(b.ragged ? b.ragged->seq_lengths : b.valid_columns, r),
            b.ragged ? i32(b.ragged->cu_seqlens, r + 1) : nullptr,
            b.ragged ? i32(b.ragged->token_to_seq, n) : nullptr,
            b.width,
            n};
}

void check_pending(const Tensor& k, const Tensor& v, int width, int num_rows, Device device) {
    if (width < 1 || width > 16) {
        throw std::invalid_argument("grouped_attention: invalid width");
    }
    op::tensor(k, DType::BF16, {kDim, kHeads, width, num_rows}, 4, kName, "pending keys", device);
    op::tensor(v, DType::BF16, {kDim, kHeads, width, num_rows}, 4, kName, "pending values", device);
    op::disjoint(op::range(k, kName), op::range(v, kName), kName);
}

template <bool Sliding>
void run_grouped(Tensor& x, const GroupedAttentionBatch& b, GroupedAttentionNorm norm,
                 KvStore cache, Tensor& y, MemoryArena& workspace, CudaExecutionView execution,
                 Tensor pk = {}, Tensor pv = {}) {
    const auto device = execution.device();
    auto& queue       = sycl_detail::queue_from(execution);
    const int n       = x.ne[1];
    const int parts   = b.ragged ? 1
                                 : (Sliding ? kSlidingDecodeParts
                                            : (b.width >= 2 ? kGlobalGroupedDecodeParts
                                                            : kGlobalSingleDecodeParts));
    const auto batch  = check_batch(b, n, device);
    op::tensor(x, DType::BF16, {kStride, n}, 4, kName, "QKVG", device);
    op::tensor(y, DType::BF16, {kQDim, n}, 4, kName, "output", device);
    op::disjoint(op::range(x, kName), op::range(y, kName), kName);
    if (!(norm.epsilon > 0.0f && norm.query_scale > 0.0f && norm.theta >= 0.0f) ||
        !std::isfinite(norm.epsilon) || !std::isfinite(norm.query_scale) ||
        !std::isfinite(norm.theta)) {
        throw std::invalid_argument("grouped_attention: invalid norm or rotation");
    }
    if (pk.data || pv.data) {
        if (b.ragged) { throw std::invalid_argument("grouped_attention: cannot defer prefill"); }
        check_pending(pk, pv, b.width, batch_rows(b), device);
    }

    auto scope = workspace.scope();
    const std::size_t scratch_bytes =
        parts == 1 ? 0
                   : static_cast<std::size_t>(n) * kQueries * parts * kPartialStride * sizeof(float);
    auto* scratch =
        parts == 1 ? nullptr : static_cast<float*>(workspace.alloc_bytes(scratch_bytes).data);
    auto* projected = static_cast<Bf16*>(x.data);
    auto* output    = static_cast<Bf16*>(y.data);

    // Fuse KV publish into normalize whenever hazard-free:
    // - Global paged: live positions are strictly >= past, while attend reads cache only for < past.
    // - Sliding deferred (DFlash2 verify): writes only disjoint pending_k/pending_v buffers.
    // - Sliding single-token decode (width == 1): live slot (past & 2047) never aliases history
    //   [max(0, past - 2047), past - 1].
    // Non-deferred multi-token sliding (prefill / width > 1) keeps post-attend publish to preserve
    // ring-read-before-overwrite semantics.
    bool published_in_norm = false;
    if constexpr (!Sliding) {
        dispatch_normalize<NormPublish::CachePaged>(queue, projected, batch, norm, cache, nullptr,
                                                    nullptr);
        published_in_norm = true;
    } else if (pk.data) {
        dispatch_normalize<NormPublish::Pending>(queue, projected, batch, norm, cache,
                                                 static_cast<Bf16*>(pk.data),
                                                 static_cast<Bf16*>(pv.data));
        published_in_norm = true;
    } else if (!b.ragged && b.width == 1) {
        dispatch_normalize<NormPublish::CacheSliding>(queue, projected, batch, norm, cache, nullptr,
                                                      nullptr);
        published_in_norm = true;
    } else {
        dispatch_normalize<NormPublish::None>(queue, projected, batch, norm, cache, nullptr,
                                              nullptr);
    }

    const bool aligned16 = (((reinterpret_cast<std::uintptr_t>(projected) |
                              reinterpret_cast<std::uintptr_t>(output) |
                              reinterpret_cast<std::uintptr_t>(scratch) |
                              reinterpret_cast<std::uintptr_t>(cache.k) |
                              reinterpret_cast<std::uintptr_t>(cache.v)) &
                             15U) == 0);

    if (parts > 1) {
        if (b.width >= 2) {
            if (aligned16) {
                launch_attend_decode_grouped<Sliding, true>(queue, projected, batch, cache,
                                                            batch_rows(b), parts, scratch, output);
                launch_merge<Sliding, true, true>(queue, projected, batch, parts, scratch, output);
            } else {
                launch_attend_decode_grouped<Sliding, false>(queue, projected, batch, cache,
                                                             batch_rows(b), parts, scratch, output);
                launch_merge<Sliding, true, false>(queue, projected, batch, parts, scratch, output);
            }
        } else {
            if (aligned16) {
                launch_attend_decode_single<Sliding, true>(queue, projected, batch, cache, parts,
                                                           scratch, output);
                launch_merge<Sliding, false, true>(queue, projected, batch, parts, scratch, output);
            } else {
                launch_attend_decode_single<Sliding, false>(queue, projected, batch, cache, parts,
                                                            scratch, output);
                launch_merge<Sliding, false, false>(queue, projected, batch, parts, scratch, output);
            }
        }
    } else {
        if (aligned16) {
            launch_attend_prefill<Sliding, true>(queue, projected, batch, cache, output);
        } else {
            launch_attend_prefill<Sliding, false>(queue, projected, batch, cache, output);
        }
    }

    if (!published_in_norm) {
        if (aligned16) {
            launch_publish<Sliding, false, true>(queue, projected, batch, cache, nullptr, nullptr);
        } else {
            launch_publish<Sliding, false, false>(queue, projected, batch, cache, nullptr, nullptr);
        }
    }
}

} // namespace

std::size_t grouped_attention_decode_workspace_bytes(int n) {
    if (n < 1 || n > 128) {
        throw std::invalid_argument("grouped_attention: invalid decode columns");
    }
    return static_cast<std::size_t>(n) * kQueries * kMaxDecodeParts * kPartialStride * sizeof(float);
}

void grouped_paged_attention(Tensor& projected, const GroupedAttentionBatch& batch,
                             GroupedAttentionNorm norm, const PagedKVBatchLayerView& cache,
                             const Tensor& tables, Tensor& out, MemoryArena& workspace,
                             CudaExecutionView execution) {
    const auto& k       = cache.k_pages;
    const auto& v       = cache.v_pages;
    const auto& offsets = k.records.page_offsets;
    if (cache.storage != KvCacheStorage::BFloat16 || cache.num_kv_heads != kHeads ||
        cache.head_dim != kDim || k.records.page_tokens != kPage) {
        throw std::invalid_argument("grouped_attention: invalid paged storage");
    }
    const auto device = execution.device();
    op::paged_plane(k, DType::BF16, {kDim, kPage, kHeads}, 4, kName, "keys", device);
    op::paged_plane(v, DType::FP16, {kDim, kPage, kHeads}, 4, kName, "values", device);
    op::same_paged_records(k, v, kName, "KV pages");
    op::tensor(tables, DType::I32, {batch_rows(batch)}, 4, kName, "table rows", device);
    const auto base = [](const PagedPlaneView& p) {
        return reinterpret_cast<Bf16*>(static_cast<std::byte*>(p.records.storage.data) +
                                       p.plane.tensor.region.offset);
    };
    run_grouped<false>(projected, batch, norm,
                       {base(k), reinterpret_cast<Fp16*>(base(v)),
                        static_cast<const std::int64_t*>(offsets.data),
                        static_cast<const int*>(tables.data), offsets.ne[0]},
                       out, workspace, execution);
}

void grouped_sliding_attention(Tensor& projected, const GroupedAttentionBatch& batch,
                               GroupedAttentionNorm norm, const CyclicKVCacheLayerView& cache,
                               Tensor& out, MemoryArena& workspace, CudaExecutionView execution,
                               Tensor pending_k, Tensor pending_v) {
    run_grouped<true>(projected, batch, norm, make_ring(cache, batch_rows(batch), execution.device()),
                      out, workspace, execution, pending_k, pending_v);
}

void commit_sliding_kv(const Tensor& k, const Tensor& v, const Tensor& positions,
                       const Tensor& counts, const CyclicKVCacheLayerView& cache,
                       CudaExecutionView execution) {
    const int width = k.ne[2];
    const int n     = k.ne[3];
    check_pending(k, v, width, n, execution.device());
    const auto batch = check_batch({positions, counts, width, nullptr}, n * width,
                                   execution.device());
    const auto dest  = make_ring(cache, n, execution.device());
    const auto* k_p  = static_cast<const Bf16*>(k.data);
    const auto* v_p  = static_cast<const Bf16*>(v.data);
    const bool aligned16 =
        (((reinterpret_cast<std::uintptr_t>(k_p) | reinterpret_cast<std::uintptr_t>(v_p) |
           reinterpret_cast<std::uintptr_t>(dest.k) | reinterpret_cast<std::uintptr_t>(dest.v)) &
          15U) == 0);
    if (aligned16) {
        launch_publish<true, true, true>(sycl_detail::queue_from(execution), nullptr, batch, dest,
                                         k_p, v_p);
    } else {
        launch_publish<true, true, false>(sycl_detail::queue_from(execution), nullptr, batch, dest,
                                          k_p, v_p);
    }
}

} // namespace ninfer::ops
