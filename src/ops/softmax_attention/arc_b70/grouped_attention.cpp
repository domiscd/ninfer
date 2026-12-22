#include "ninfer/ops/grouped_attention.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>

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
namespace esimd     = sycl::ext::intel::esimd;
namespace esimd_xmx = sycl::ext::intel::esimd::xmx;
namespace esimd_lsc = sycl::ext::intel::experimental::esimd;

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
// Sliding (W=2048): max 32 parts (<=64 keys/part; 64 WGs at C=1, 128 WGs at C=2 -> full 256-GRF).
// Global T>=2 (ESIMD XMX GRF-256, 4 WGs/core = 128 WGs/wave): max 64 parts (hides GDDR6 at 16K-21K).
// Global T=1 (GRF-128, 4 WGs/core = 128 WGs/wave): max 64 parts (hides GDDR6 latency at 16K-64K).
// Inside each kernel, active_parts adapts purely from each row's own past length so
// DecodeGraph replays stay optimal across context lengths with 0-bit batch & chunk-prefix invariance.
constexpr int kGlobalSingleDecodeParts  = 64;
constexpr int kGlobalGroupedDecodeParts = 64;
constexpr int kSlidingSingleDecodeParts = 16;
constexpr int kSlidingGroupedDecodeParts = 16;
constexpr int kMaxDecodeParts           = 64;
static_assert(kGlobalSingleDecodeParts <= kMaxDecodeParts &&
              kGlobalGroupedDecodeParts <= kMaxDecodeParts &&
              kSlidingSingleDecodeParts <= kMaxDecodeParts &&
              kSlidingGroupedDecodeParts <= kMaxDecodeParts);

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

inline int decode_grouped_active_parts(int tiles32, int max_parts) noexcept {
    int p = 64;
    if (tiles32 <= 2) {
        p = 1;
    } else if (tiles32 <= 4) {
        p = tiles32;
    } else if (tiles32 <= 16) {
        p = 8;
    } else if (tiles32 <= 32) {
        p = 16;
    } else if (tiles32 <= 128) {
        p = 32;
    }
    return p < max_parts ? p : max_parts;
}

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
inline int decode_grouped_row_active_parts(const Batch& batch, int r, int max_parts) noexcept {
    const int first        = r * batch.width;
    const int past         = batch.pos[first];
    const int visible_base = Sliding ? (past + 1 < kWindow ? past + 1 : kWindow) : (past + 1);
    const int tiles32      = (visible_base + 31) / 32;
    return decode_grouped_active_parts(tiles32, max_parts);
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

inline SYCL_ESIMD_FUNCTION int esimd_decode_grouped_active_parts(int tiles32,
                                                                 int max_parts) noexcept {
    int p = 64;
    if (tiles32 <= 2) {
        p = 1;
    } else if (tiles32 <= 4) {
        p = tiles32;
    } else if (tiles32 <= 16) {
        p = 8;
    } else if (tiles32 <= 32) {
        p = 16;
    } else if (tiles32 <= 128) {
        p = 32;
    }
    return p < max_parts ? p : max_parts;
}

template <bool Sliding>
inline SYCL_ESIMD_FUNCTION int esimd_decode_grouped_row_active_parts(const Batch& batch, int r,
                                                                     int max_parts) noexcept {
    const int first        = r * batch.width;
    const int past         = batch.pos[first];
    const int visible_base = Sliding ? (past + 1 < kWindow ? past + 1 : kWindow) : (past + 1);
    const int tiles32      = (visible_base + 31) / 32;
    return esimd_decode_grouped_active_parts(tiles32, max_parts);
}

template <bool Sliding>
inline SYCL_ESIMD_FUNCTION std::int64_t esimd_kv_offset(const KvStore& cache, int r, int h,
                                                        int p) noexcept {
    if constexpr (Sliding) {
        return cache.offsets[r] / 2 +
               static_cast<std::int64_t>(h * kWindow + (p & (kWindow - 1))) * kDim;
    } else {
        const auto index = static_cast<std::int64_t>(cache.tables[r]) * cache.pitch + (p >> 6);
        return cache.offsets[index] / 2 + static_cast<std::int64_t>(h * kPage + (p & 63)) * kDim;
    }
}

template <int N>
inline SYCL_ESIMD_FUNCTION esimd::simd<float, N> esimd_bf16_bits_to_f32(
    esimd::simd<std::uint16_t, N> bits) noexcept {
    esimd::simd<std::uint32_t, N> u = esimd::convert<std::uint32_t>(bits) << 16;
    return u.template bit_cast_view<float>().read();
}

template <int N>
inline SYCL_ESIMD_FUNCTION esimd::simd<std::uint16_t, N> esimd_f32_to_bf16_bits(
    esimd::simd<float, N> v) noexcept {
    esimd::simd<std::uint32_t, N> u       = v.template bit_cast_view<std::uint32_t>().read();
    esimd::simd_mask<N> is_nan            = (u & 0x7fffffffu) > 0x7f800000u;
    esimd::simd<std::uint32_t, N> rounded = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    esimd::simd<std::uint32_t, N> qnan    = (u >> 16) | 0x0040u;
    rounded.merge(qnan, is_nan);
    return esimd::convert<std::uint16_t>(rounded);
}

template <int N>
inline SYCL_ESIMD_FUNCTION esimd::simd<float, N> esimd_round_bf16(
    esimd::simd<float, N> v) noexcept {
    return esimd_bf16_bits_to_f32<N>(esimd_f32_to_bf16_bits<N>(v));
}

template <int N>
inline SYCL_ESIMD_FUNCTION esimd::simd<std::uint16_t, N> esimd_gated_bf16(
    esimd::simd<float, N> x, esimd::simd<std::uint16_t, N> g_bits) noexcept {
    constexpr float kLog2E = 1.4426950408889634074f;
    const auto g           = esimd_bf16_bits_to_f32<N>(g_bits);
    const auto sig         = esimd_round_bf16<N>(1.0f / (1.0f + esimd::exp2(-g * kLog2E)));
    return esimd_f32_to_bf16_bits<N>(esimd_round_bf16<N>(x) * sig);
}

inline SYCL_ESIMD_FUNCTION esimd::simd<std::uint32_t, 128> esimd_vnni_bf16_to_fp16(
    esimd::simd<std::uint16_t, 256> v_bf16_u16) noexcept {
    esimd::simd<sycl::half, 256> v_fp16;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        auto f = esimd_bf16_bits_to_f32<32>(v_bf16_u16.template select<32, 1>(c * 32).read());
        v_fp16.template select<32, 1>(c * 32) = esimd::convert<sycl::half>(f);
    }
    return v_fp16.template bit_cast_view<std::uint32_t>().read();
}

template <bool Sliding>
inline SYCL_ESIMD_FUNCTION esimd::simd<std::uint32_t, 128> esimd_load_k_tile_fallback(
    const Bf16* data, const KvStore& cache, int r, int first, int past, int kv_h, int k0, int end,
    int dt) noexcept {
    esimd::simd<std::uint32_t, 128> out(0u);
    auto out2d = out.template bit_cast_view<std::uint32_t, 8, 16>();
    for (int j = 0; j < 16; ++j) {
        const int p = k0 + j;
        if (p >= end) { break; }
        const Bf16* row_ptr = nullptr;
        if (p < past || !Sliding) {
            row_ptr = cache.k + esimd_kv_offset<Sliding>(cache, r, kv_h, p);
        } else {
            row_ptr =
                data + static_cast<std::int64_t>(first + p - past) * kStride + kQDim + kv_h * kDim;
        }
        esimd::simd<std::uint32_t, 8> v = esimd::block_load<std::uint32_t, 8>(
            reinterpret_cast<const std::uint32_t*>(row_ptr + dt * 16),
            esimd::properties{esimd::alignment<4>});
        out2d.template select<8, 1, 1, 1>(0, j) = v;
    }
    return out;
}

template <bool Sliding>
inline SYCL_ESIMD_FUNCTION esimd::simd<std::uint32_t, 128> esimd_load_v_tile_fallback(
    const Bf16* data, const KvStore& cache, int r, int first, int past, int kv_h, int k0, int end,
    int dt) noexcept {
    auto load_v_half16 = [&](int p) SYCL_ESIMD_FUNCTION -> esimd::simd<std::uint16_t, 16> {
        if (p >= end) { return esimd::simd<std::uint16_t, 16>(0u); }
        if (p < past || !Sliding) {
            return esimd::block_load<std::uint16_t, 16>(
                reinterpret_cast<const std::uint16_t*>(
                    cache.v + esimd_kv_offset<Sliding>(cache, r, kv_h, p) + dt * 16),
                esimd::properties{esimd::alignment<4>});
        }
        const Bf16* vs = data + static_cast<std::int64_t>(first + p - past) * kStride + kQDim +
                         kKvDim + kv_h * kDim + dt * 16;
        const auto v_bf16 = esimd::block_load<std::uint16_t, 16>(
            reinterpret_cast<const std::uint16_t*>(vs), esimd::properties{esimd::alignment<4>});
        const auto v_f32  = esimd_bf16_bits_to_f32<16>(v_bf16);
        auto v_fp16 = esimd::convert<sycl::half>(v_f32);
        return v_fp16.template bit_cast_view<std::uint16_t>().read();
    };

    esimd::simd<std::uint16_t, 256> out_u16(0u);
    auto out2d = out_u16.template bit_cast_view<std::uint16_t, 8, 32>();
#pragma unroll
    for (int kp = 0; kp < 8; ++kp) {
        const auto v_even                         = load_v_half16(k0 + 2 * kp + 0);
        const auto v_odd                          = load_v_half16(k0 + 2 * kp + 1);
        out2d.template select<1, 1, 16, 2>(kp, 0) = v_even;
        out2d.template select<1, 1, 16, 2>(kp, 1) = v_odd;
    }
    return out_u16.template bit_cast_view<std::uint32_t>().read();
}

template <bool Aligned64>
inline SYCL_ESIMD_FUNCTION void esimd_load_q_m8(const Bf16* q_gmem,
                                                esimd::simd<std::uint32_t, 64> (&q_reg)[8]) noexcept {
    if constexpr (Aligned64) {
        esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 8, 2> cfg_q(
            reinterpret_cast<const std::uint32_t*>(q_gmem), 255u, 7u, 255u, 0, 0);
#pragma unroll
        for (int dt2 = 0; dt2 < 4; ++dt2) {
            cfg_q.set_x(dt2 * 16);
            auto qr            = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 8, 2, false, false>(cfg_q);
            q_reg[dt2 * 2 + 0] = qr.template select<64, 1>(0).read();
            q_reg[dt2 * 2 + 1] = qr.template select<64, 1>(64).read();
        }
    } else {
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const auto* row_u32 = reinterpret_cast<const std::uint32_t*>(q_gmem + rr * kDim);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                q_reg[dt].template select<8, 1>(rr * 8) = esimd::block_load<std::uint32_t, 8>(
                    row_u32 + dt * 8, esimd::properties{esimd::alignment<4>});
            }
        }
    }
}

template <bool Aligned64>
inline SYCL_ESIMD_FUNCTION void esimd_write_gated_out_m8(
    const Bf16* data, Bf16* out, int col, int kv_h, int m_half,
    esimd::simd<float, 128> (&o_reg)[8], const esimd::simd<float, 8>& z_vec) noexcept {
    const int head_base = kv_h * kGroup + m_half * 8;
    const std::uint16_t* g_base =
        reinterpret_cast<const std::uint16_t*>(data + static_cast<std::int64_t>(col) * kStride +
                                               kGateOff + head_base * kDim);
    std::uint16_t* o_base = reinterpret_cast<std::uint16_t*>(
        out + (static_cast<std::int64_t>(col) * kQueries + head_base) * kDim);

#pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        const float zv            = z_vec[rr];
        const float inv_z         = zv > 0.0f ? (1.0f / zv) : 0.0f;
        const std::size_t row_off = static_cast<std::size_t>(rr) * kDim;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const auto o_row =
                o_reg[dt].template bit_cast_view<float, 8, 16>().row(rr).read();
            const auto g_u16 = esimd::block_load<std::uint16_t, 16>(
                g_base + row_off + dt * 16,
                esimd::properties{esimd::alignment<Aligned64 ? 32 : 4>});
            const auto out_u16 = esimd_gated_bf16<16>(o_row * inv_z, g_u16);
            esimd::block_store<std::uint16_t, 16>(
                o_base + row_off + dt * 16, out_u16,
                esimd::properties{esimd::alignment<Aligned64 ? 32 : 4>});
        }
    }
}

// Core Xe2 ESIMD XMX FlashAttention inner engine (M=8 per HW thread -> 0 spills in GRF-256!):
// - 1 ESIMD HW thread = 1 token x 8 Q heads (1 DPAS M=8 row tile); 2 threads/token cover all 16 Q heads.
// - Live state = q_reg[8] (32 GRF) + o_reg[8] (64 GRF) + s0/s1 (16 GRF) + p0/p1 (8 GRF) = ~140 GRF (0 spills!).
// - Zero SLM, zero workgroup barriers -> entire 256 KiB/Xe2-Core SRAM acts as L1 cache shared by all
//   16 HW threads in the Bq=8 workgroup!
// - Hardware 2D transposed K loads (d32t) + 2-block VNNI V loads (d16v2) + cooperative lsc_prefetch_2d.
template <bool Sliding, bool Aligned64, esimd_lsc::cache_hint L1H, esimd_lsc::cache_hint L2H>
inline SYCL_ESIMD_FUNCTION void esimd_attend_range_m8(
    const Bf16* data, const KvStore& cache, int r, int first, int past, int kv_h, int begin,
    int tile_begin, int tile_end, int end, int wg_lane,
    const esimd::simd<std::uint32_t, 64> (&q_reg)[8], esimd::simd<float, 128> (&o_reg)[8],
    esimd::simd<float, 8>& m_vec, esimd::simd<float, 8>& z_vec) noexcept {
    const std::int64_t ring_off_bytes = Sliding ? cache.offsets[r] : 0;
    const bool ring_2d_ok             = Sliding && Aligned64 && ((ring_off_bytes & 63) == 0);
    const std::uint32_t* k_ring_base  = Sliding
                                            ? reinterpret_cast<const std::uint32_t*>(
                                                  cache.k + (ring_off_bytes >> 1) +
                                                  static_cast<std::int64_t>(kv_h) * kWindow * kDim)
                                            : nullptr;
    const std::uint16_t* v_ring_base  = Sliding
                                            ? reinterpret_cast<const std::uint16_t*>(
                                                  cache.v + (ring_off_bytes >> 1) +
                                                  static_cast<std::int64_t>(kv_h) * kWindow * kDim)
                                            : nullptr;
    const std::uint32_t* k_live_base  = Sliding
                                            ? reinterpret_cast<const std::uint32_t*>(
                                                  data + static_cast<std::int64_t>(first) * kStride +
                                                  kQDim + kv_h * kDim)
                                            : nullptr;
    const std::uint16_t* v_live_base  = Sliding
                                            ? reinterpret_cast<const std::uint16_t*>(
                                                  data + static_cast<std::int64_t>(first) * kStride +
                                                  kQDim + kKvDim + kv_h * kDim)
                                            : nullptr;
    const std::uint32_t live_pitch_m1 = static_cast<std::uint32_t>(kStride * 2 - 1);
    const std::uint32_t live_h_m1 =
        static_cast<std::uint32_t>((end > past ? (end - past) : 1) - 1);

    const std::int64_t table_base =
        Sliding ? 0 : static_cast<std::int64_t>(cache.tables[r]) * cache.pitch;

    for (int tile = tile_begin; tile < tile_end; tile += 32) {
        if (tile >= end) { break; }
        const bool has_kt1    = (tile + 16) < end;
        const bool full_block = (tile >= begin) && ((tile + 32) <= end);

        esimd::simd<float, 128> s0(0.0f);
        esimd::simd<float, 128> s1(0.0f);

        int mode0 = 2, mode1 = 2;
        const std::uint16_t* v_page_ptr = nullptr;
        std::uint32_t page_h_m1         = 63u;
        int row_in_page                 = 0;

        if constexpr (!Sliding) {
            const int page_idx           = tile >> 6;
            row_in_page                  = tile & 63;
            const std::int64_t off_bytes = cache.offsets[table_base + page_idx];
            const int valid_rows         = end - (page_idx << 6);
            page_h_m1 = static_cast<std::uint32_t>((valid_rows < kPage ? valid_rows : kPage) - 1);
            const std::uint32_t* k_page_ptr = reinterpret_cast<const std::uint32_t*>(
                cache.k + (off_bytes >> 1) + static_cast<std::int64_t>(kv_h) * kPage * kDim);
            v_page_ptr = reinterpret_cast<const std::uint16_t*>(
                cache.v + (off_bytes >> 1) + static_cast<std::int64_t>(kv_h) * kPage * kDim);

            if (Aligned64 && ((off_bytes & 63) == 0)) {
                mode0 = 0;
                mode1 = has_kt1 ? 0 : 2;
                // Cooperative L1/L2 prefetch of this 32-key block's V while QK^T runs!
                {
                    const int pf_x = (wg_lane & 3) * 32;
                    const int pf_y = row_in_page + (((wg_lane >> 2) & 1) && has_kt1 ? 16 : 0);
                    esimd_lsc::config_2d_mem_access<std::uint16_t, 16, 16, 2> cfg_vpf(
                        v_page_ptr, 255u, page_h_m1, 255u, pf_x, pf_y);
                    esimd_lsc::lsc_prefetch_2d<std::uint16_t, 16, 16, 2, false, false, L1H, L2H>(
                        cfg_vpf);
                }
                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 16, 1> cfg_k(
                    k_page_ptr, 255u, page_h_m1, 255u, 0, row_in_page);
                if (has_kt1) {
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        cfg_k.set_x(dt * 8);
                        cfg_k.set_y(row_in_page);
                        auto k0 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false, L1H,
                                                         L2H>(cfg_k);
                        cfg_k.set_y(row_in_page + 16);
                        auto k1 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false, L1H,
                                                         L2H>(cfg_k);
                        if (dt == 0) {
                            s0 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                                 esimd_xmx::dpas_argument_type::bf16,
                                                 esimd_xmx::dpas_argument_type::bf16>(k0, q_reg[0]);
                            s1 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                                 esimd_xmx::dpas_argument_type::bf16,
                                                 esimd_xmx::dpas_argument_type::bf16>(k1, q_reg[0]);
                        } else {
                            s0 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                                 esimd_xmx::dpas_argument_type::bf16,
                                                 esimd_xmx::dpas_argument_type::bf16>(s0, k0,
                                                                                      q_reg[dt]);
                            s1 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                                 esimd_xmx::dpas_argument_type::bf16,
                                                 esimd_xmx::dpas_argument_type::bf16>(s1, k1,
                                                                                      q_reg[dt]);
                        }
                    }
                } else {
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        cfg_k.set_x(dt * 8);
                        auto k0 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false, L1H,
                                                         L2H>(cfg_k);
                        if (dt == 0) {
                            s0 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                                 esimd_xmx::dpas_argument_type::bf16,
                                                 esimd_xmx::dpas_argument_type::bf16>(k0, q_reg[0]);
                        } else {
                            s0 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                                 esimd_xmx::dpas_argument_type::bf16,
                                                 esimd_xmx::dpas_argument_type::bf16>(s0, k0,
                                                                                      q_reg[dt]);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    auto k0 = esimd_load_k_tile_fallback<false>(data, cache, r, first, past, kv_h,
                                                                tile, end, dt);
                    if (dt == 0) {
                        s0 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                             esimd_xmx::dpas_argument_type::bf16,
                                             esimd_xmx::dpas_argument_type::bf16>(k0, q_reg[0]);
                    } else {
                        s0 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                             esimd_xmx::dpas_argument_type::bf16,
                                             esimd_xmx::dpas_argument_type::bf16>(s0, k0, q_reg[dt]);
                    }
                    if (has_kt1) {
                        auto k1 = esimd_load_k_tile_fallback<false>(data, cache, r, first, past,
                                                                    kv_h, tile + 16, end, dt);
                        if (dt == 0) {
                            s1 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                                 esimd_xmx::dpas_argument_type::bf16,
                                                 esimd_xmx::dpas_argument_type::bf16>(k1, q_reg[0]);
                        } else {
                            s1 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                                 esimd_xmx::dpas_argument_type::bf16,
                                                 esimd_xmx::dpas_argument_type::bf16>(s1, k1,
                                                                                      q_reg[dt]);
                        }
                    }
                }
            }
        } else {
            const int r0        = tile & (kWindow - 1);
            const bool hist0_ok = ring_2d_ok && (tile + 16 <= past) && (r0 + 16 <= kWindow);
            const bool live0_ok = Aligned64 && (tile >= past);
            const int r1        = (tile + 16) & (kWindow - 1);
            const bool hist1_ok =
                has_kt1 && ring_2d_ok && (tile + 32 <= past) && (r1 + 16 <= kWindow);
            const bool live1_ok = has_kt1 && Aligned64 && (tile + 16 >= past);
            mode0               = hist0_ok ? 0 : (live0_ok ? 1 : 2);
            mode1               = hist1_ok ? 0 : (live1_ok ? 1 : 2);

            if (mode0 == 0 && mode1 == 0) {
                {
                    const int pf_x = (wg_lane & 3) * 32;
                    const int pf_y = ((wg_lane >> 2) & 1) ? r1 : r0;
                    esimd_lsc::config_2d_mem_access<std::uint16_t, 16, 16, 2> cfg_vpf(
                        v_ring_base, 255u, static_cast<std::uint32_t>(kWindow - 1), 255u, pf_x,
                        pf_y);
                    esimd_lsc::lsc_prefetch_2d<std::uint16_t, 16, 16, 2, false, false, L1H, L2H>(
                        cfg_vpf);
                }
                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 16, 1> cfg_k(
                    k_ring_base, 255u, static_cast<std::uint32_t>(kWindow - 1), 255u, 0, r0);
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    cfg_k.set_x(dt * 8);
                    cfg_k.set_y(r0);
                    auto k0 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false, L1H,
                                                     L2H>(cfg_k);
                    cfg_k.set_y(r1);
                    auto k1 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false, L1H,
                                                     L2H>(cfg_k);
                    if (dt == 0) {
                        s0 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                             esimd_xmx::dpas_argument_type::bf16,
                                             esimd_xmx::dpas_argument_type::bf16>(k0, q_reg[0]);
                        s1 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                             esimd_xmx::dpas_argument_type::bf16,
                                             esimd_xmx::dpas_argument_type::bf16>(k1, q_reg[0]);
                    } else {
                        s0 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                             esimd_xmx::dpas_argument_type::bf16,
                                             esimd_xmx::dpas_argument_type::bf16>(s0, k0, q_reg[dt]);
                        s1 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                             esimd_xmx::dpas_argument_type::bf16,
                                             esimd_xmx::dpas_argument_type::bf16>(s1, k1, q_reg[dt]);
                    }
                }
            } else if (mode0 == 1 && (!has_kt1 || mode1 == 1)) {
                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 16, 1> cfg_kl(
                    k_live_base, 255u, live_h_m1, live_pitch_m1, 0, tile - past);
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    cfg_kl.set_x(dt * 8);
                    cfg_kl.set_y(tile - past);
                    auto k0 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false, L1H,
                                                     L2H>(cfg_kl);
                    if (dt == 0) {
                        s0 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                             esimd_xmx::dpas_argument_type::bf16,
                                             esimd_xmx::dpas_argument_type::bf16>(k0, q_reg[0]);
                    } else {
                        s0 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                             esimd_xmx::dpas_argument_type::bf16,
                                             esimd_xmx::dpas_argument_type::bf16>(s0, k0, q_reg[dt]);
                    }
                    if (has_kt1) {
                        cfg_kl.set_y(tile + 16 - past);
                        auto k1 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false, L1H,
                                                         L2H>(cfg_kl);
                        if (dt == 0) {
                            s1 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                                 esimd_xmx::dpas_argument_type::bf16,
                                                 esimd_xmx::dpas_argument_type::bf16>(k1, q_reg[0]);
                        } else {
                            s1 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                                 esimd_xmx::dpas_argument_type::bf16,
                                                 esimd_xmx::dpas_argument_type::bf16>(s1, k1,
                                                                                      q_reg[dt]);
                        }
                    }
                }
            } else {
                mode0 = 2;
                mode1 = 2;
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    auto k0 = esimd_load_k_tile_fallback<true>(data, cache, r, first, past, kv_h,
                                                               tile, end, dt);
                    if (dt == 0) {
                        s0 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                             esimd_xmx::dpas_argument_type::bf16,
                                             esimd_xmx::dpas_argument_type::bf16>(k0, q_reg[0]);
                    } else {
                        s0 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                             esimd_xmx::dpas_argument_type::bf16,
                                             esimd_xmx::dpas_argument_type::bf16>(s0, k0, q_reg[dt]);
                    }
                    if (has_kt1) {
                        auto k1 = esimd_load_k_tile_fallback<true>(data, cache, r, first, past,
                                                                   kv_h, tile + 16, end, dt);
                        if (dt == 0) {
                            s1 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                                 esimd_xmx::dpas_argument_type::bf16,
                                                 esimd_xmx::dpas_argument_type::bf16>(k1, q_reg[0]);
                        } else {
                            s1 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                                 esimd_xmx::dpas_argument_type::bf16,
                                                 esimd_xmx::dpas_argument_type::bf16>(s1, k1,
                                                                                      q_reg[dt]);
                        }
                    }
                }
            }
        }

        // Stage 2: Pure in-register Online Softmax across Bc=32 keys (8 Q heads).
        esimd::simd<std::uint32_t, 64> p0(0u);
        esimd::simd<std::uint32_t, 64> p1(0u);

        esimd::simd<float, 8> bmax_vec;
        esimd::simd_mask<16> mask0(0), mask1(0);
        if (!full_block) {
            esimd::simd<int, 16> k_idx0(tile, 1);
            mask0 = (k_idx0 < begin) | (k_idx0 >= end);
            if (has_kt1) {
                esimd::simd<int, 16> k_idx1(tile + 16, 1);
                mask1 = (k_idx1 < begin) | (k_idx1 >= end);
            }
        }

        auto s0_2d = s0.template bit_cast_view<float, 8, 16>();
        auto s1_2d = s1.template bit_cast_view<float, 8, 16>();
        if (full_block) {
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                bmax_vec[rr] =
                    esimd::hmax<float>(esimd::max(s0_2d.row(rr).read(), s1_2d.row(rr).read()));
            }
        } else {
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                esimd::simd<float, 16> r0 = s0_2d.row(rr).read();
                r0.merge(kNegInf, mask0);
                s0_2d.row(rr) = r0;
                if (has_kt1) {
                    esimd::simd<float, 16> r1 = s1_2d.row(rr).read();
                    r1.merge(kNegInf, mask1);
                    s1_2d.row(rr) = r1;
                    bmax_vec[rr]  = esimd::hmax<float>(esimd::max(r0, r1));
                } else {
                    bmax_vec[rr] = esimd::hmax<float>(r0);
                }
            }
        }

        esimd::simd<float, 8> bmax_l2 = bmax_vec * kScaleLog2E;
        bmax_l2.merge(kNegInf, bmax_vec <= kNegInf);
        const esimd::simd<float, 8> prev_m = m_vec;
        const esimd::simd<float, 8> next_m = esimd::max(prev_m, bmax_l2);
        const esimd::simd_mask<8> is_first = (prev_m == kNegInf);
        const esimd::simd_mask<8> grew     = (next_m > prev_m) & (~is_first);
        esimd::simd<float, 8> alpha_vec(1.0f);
        alpha_vec.merge(0.0f, is_first);
        if (grew.any()) {
            const esimd::simd<float, 8> exp_diff = esimd::exp2(prev_m - next_m);
            alpha_vec.merge(exp_diff, grew);
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const float a = alpha_vec[rr];
                if (a != 1.0f && prev_m[rr] != kNegInf) {
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        auto o2d    = o_reg[dt].template bit_cast_view<float, 8, 16>();
                        o2d.row(rr) = o2d.row(rr).read() * a;
                    }
                }
            }
        }
        m_vec = next_m;

        const esimd::simd<float, 16> scale_v(kScaleLog2E);
        esimd::simd<float, 8> bsum_vec;
        auto p0_h = p0.template bit_cast_view<sycl::half, 8, 16>();
        auto p1_h = p1.template bit_cast_view<sycl::half, 8, 16>();
        if (full_block) {
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const esimd::simd<float, 16> neg_nm(-next_m[rr]);
                esimd::simd<float, 16> e0 =
                    esimd::exp2(esimd_lsc::fma(s0_2d.row(rr).read(), scale_v, neg_nm));
                esimd::simd<float, 16> e1 =
                    esimd::exp2(esimd_lsc::fma(s1_2d.row(rr).read(), scale_v, neg_nm));
                p0_h.row(rr) = esimd::convert<sycl::half>(e0);
                p1_h.row(rr) = esimd::convert<sycl::half>(e1);
                bsum_vec[rr] = esimd::reduce<float>(e0 + e1, std::plus<>{});
            }
        } else {
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const esimd::simd<float, 16> neg_nm(-next_m[rr]);
                esimd::simd<float, 16> e0 =
                    esimd::exp2(esimd_lsc::fma(s0_2d.row(rr).read(), scale_v, neg_nm));
                e0.merge(0.0f, mask0);
                p0_h.row(rr) = esimd::convert<sycl::half>(e0);
                if (has_kt1) {
                    esimd::simd<float, 16> e1 =
                        esimd::exp2(esimd_lsc::fma(s1_2d.row(rr).read(), scale_v, neg_nm));
                    e1.merge(0.0f, mask1);
                    p1_h.row(rr) = esimd::convert<sycl::half>(e1);
                    bsum_vec[rr] = esimd::reduce<float>(e0 + e1, std::plus<>{});
                } else {
                    bsum_vec[rr] = esimd::reduce<float>(e0, std::plus<>{});
                }
            }
        }
        z_vec = esimd_lsc::fma(z_vec, alpha_vec, bsum_vec);

        // Cooperative prefetch of NEXT 32-key block's K while P@V runs!
        const int next_tile = tile + 32;
        if (Aligned64 && next_tile < tile_end && next_tile < end) {
            if constexpr (!Sliding) {
                const int np_idx        = next_tile >> 6;
                const int nrow          = next_tile & 63;
                const std::int64_t noff = cache.offsets[table_base + np_idx];
                if ((noff & 63) == 0) {
                    const int nvalid = end - (np_idx << 6);
                    const std::uint32_t nh_m1 =
                        static_cast<std::uint32_t>((nvalid < kPage ? nvalid : kPage) - 1);
                    const std::uint32_t* nk_ptr = reinterpret_cast<const std::uint32_t*>(
                        cache.k + (noff >> 1) + static_cast<std::int64_t>(kv_h) * kPage * kDim);
                    const int pf_x = (wg_lane & 3) * 16;
                    esimd_lsc::config_2d_mem_access<std::uint32_t, 16, 32, 1> cfg_kpf(
                        nk_ptr, 255u, nh_m1, 255u, pf_x, nrow);
                    esimd_lsc::lsc_prefetch_2d<std::uint32_t, 16, 32, 1, false, false, L1H, L2H>(
                        cfg_kpf);
                }
            } else if (ring_2d_ok && (next_tile + 32 <= past)) {
                const int nr0 = next_tile & (kWindow - 1);
                if (nr0 + 32 <= kWindow) {
                    const int pf_x = (wg_lane & 3) * 16;
                    esimd_lsc::config_2d_mem_access<std::uint32_t, 16, 32, 1> cfg_kpf(
                        k_ring_base, 255u, static_cast<std::uint32_t>(kWindow - 1), 255u, pf_x,
                        nr0);
                    esimd_lsc::lsc_prefetch_2d<std::uint32_t, 16, 32, 1, false, false, L1H, L2H>(
                        cfg_kpf);
                }
            }
        }

        // Stage 3: P @ V -> o_reg[8] (hardware VNNI d16v2 2-block loads).
        if (mode0 == 0 && (!has_kt1 || mode1 == 0)) {
            const std::uint16_t* v_base = Sliding ? v_ring_base : v_page_ptr;
            const std::uint32_t v_h_m1 =
                Sliding ? static_cast<std::uint32_t>(kWindow - 1) : page_h_m1;
            const int vy0 = Sliding ? (tile & (kWindow - 1)) : row_in_page;
            const int vy1 = Sliding ? ((tile + 16) & (kWindow - 1)) : (row_in_page + 16);
            esimd_lsc::config_2d_mem_access<std::uint16_t, 16, 16, 2> cfg_v(
                v_base, 255u, v_h_m1, 255u, 0, vy0);
#pragma unroll
            for (int dt2 = 0; dt2 < 4; ++dt2) {
                cfg_v.set_x(dt2 * 32);
                cfg_v.set_y(vy0);
                auto v0_raw =
                    esimd_lsc::lsc_load_2d<std::uint16_t, 16, 16, 2, false, true, L1H, L2H>(cfg_v);
                auto v0_u32 = v0_raw.template bit_cast_view<std::uint32_t>();
                auto v0_a   = v0_u32.template select<128, 1>(0).read();
                auto v0_b   = v0_u32.template select<128, 1>(128).read();
                o_reg[dt2 * 2 + 0] =
                    esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                    esimd_xmx::dpas_argument_type::fp16,
                                    esimd_xmx::dpas_argument_type::fp16>(o_reg[dt2 * 2 + 0], v0_a,
                                                                         p0);
                o_reg[dt2 * 2 + 1] =
                    esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                    esimd_xmx::dpas_argument_type::fp16,
                                    esimd_xmx::dpas_argument_type::fp16>(o_reg[dt2 * 2 + 1], v0_b,
                                                                         p0);
                if (has_kt1) {
                    cfg_v.set_y(vy1);
                    auto v1_raw =
                        esimd_lsc::lsc_load_2d<std::uint16_t, 16, 16, 2, false, true, L1H, L2H>(
                            cfg_v);
                    auto v1_u32 = v1_raw.template bit_cast_view<std::uint32_t>();
                    auto v1_a   = v1_u32.template select<128, 1>(0).read();
                    auto v1_b   = v1_u32.template select<128, 1>(128).read();
                    o_reg[dt2 * 2 + 0] =
                        esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                        esimd_xmx::dpas_argument_type::fp16,
                                        esimd_xmx::dpas_argument_type::fp16>(o_reg[dt2 * 2 + 0],
                                                                             v1_a, p1);
                    o_reg[dt2 * 2 + 1] =
                        esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                        esimd_xmx::dpas_argument_type::fp16,
                                        esimd_xmx::dpas_argument_type::fp16>(o_reg[dt2 * 2 + 1],
                                                                             v1_b, p1);
                }
            }
        } else if constexpr (Sliding) {
            if (mode0 == 1 && (!has_kt1 || mode1 == 1)) {
                esimd_lsc::config_2d_mem_access<std::uint16_t, 16, 16, 1> cfg_vl(
                    v_live_base, 255u, live_h_m1, live_pitch_m1, 0, tile - past);
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    cfg_vl.set_x(dt * 16);
                    cfg_vl.set_y(tile - past);
                    auto v0_bf =
                        esimd_lsc::lsc_load_2d<std::uint16_t, 16, 16, 1, false, true, L1H, L2H>(
                            cfg_vl);
                    auto v0_fp = esimd_vnni_bf16_to_fp16(v0_bf);
                    o_reg[dt] =
                        esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                        esimd_xmx::dpas_argument_type::fp16,
                                        esimd_xmx::dpas_argument_type::fp16>(o_reg[dt], v0_fp, p0);
                    if (has_kt1) {
                        cfg_vl.set_y(tile + 16 - past);
                        auto v1_bf =
                            esimd_lsc::lsc_load_2d<std::uint16_t, 16, 16, 1, false, true, L1H, L2H>(
                                cfg_vl);
                        auto v1_fp = esimd_vnni_bf16_to_fp16(v1_bf);
                        o_reg[dt] =
                            esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                            esimd_xmx::dpas_argument_type::fp16,
                                            esimd_xmx::dpas_argument_type::fp16>(o_reg[dt], v1_fp,
                                                                                 p1);
                    }
                }
            } else {
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    auto v0 = esimd_load_v_tile_fallback<true>(data, cache, r, first, past, kv_h,
                                                               tile, end, dt);
                    o_reg[dt] =
                        esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                        esimd_xmx::dpas_argument_type::fp16,
                                        esimd_xmx::dpas_argument_type::fp16>(o_reg[dt], v0, p0);
                    if (has_kt1) {
                        auto v1 = esimd_load_v_tile_fallback<true>(data, cache, r, first, past,
                                                                   kv_h, tile + 16, end, dt);
                        o_reg[dt] =
                            esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                            esimd_xmx::dpas_argument_type::fp16,
                                            esimd_xmx::dpas_argument_type::fp16>(o_reg[dt], v1, p1);
                    }
                }
            }
        } else {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                auto v0 = esimd_load_v_tile_fallback<false>(data, cache, r, first, past, kv_h, tile,
                                                            end, dt);
                o_reg[dt] = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                            esimd_xmx::dpas_argument_type::fp16,
                                            esimd_xmx::dpas_argument_type::fp16>(o_reg[dt], v0, p0);
                if (has_kt1) {
                    auto v1 = esimd_load_v_tile_fallback<false>(data, cache, r, first, past, kv_h,
                                                                tile + 16, end, dt);
                    o_reg[dt] =
                        esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                        esimd_xmx::dpas_argument_type::fp16,
                                        esimd_xmx::dpas_argument_type::fp16>(o_reg[dt], v1, p1);
                }
            }
        }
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
// Pure Xe2 ESIMD XMX kernel (M=8 per thread -> GRF-256, 0 spills, 0 SLM, 0 barriers):
// - 2 ESIMD HW threads per token cover all 16 Q heads; wg_toks (up to 8) tokens = up to 16 threads
//   sharing 1 KV head & 1 split-KV part in 256 KiB L1 cache.
// - 0-bit batch invariance, 0-bit chunk-prefix invariance, 100% SYCL DecodeGraph-safe.
template <bool Sliding, bool Aligned64>
void launch_attend_decode_grouped(sycl::queue& queue, const Bf16* data, Batch batch, KvStore cache,
                                  int num_rows, int parts, float* scratch, Bf16* out) {
    constexpr int kBq      = 8;
    const int wg_toks      = batch.width < kBq ? batch.width : kBq;
    const int wg_threads   = wg_toks * 2;
    const int width_groups = (batch.width + wg_toks - 1) / wg_toks;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for<AttendDecodeGroupedKernel<Sliding, Aligned64>>(
            sycl::nd_range<3>(sycl::range<3>(static_cast<std::size_t>(num_rows * width_groups),
                                             static_cast<std::size_t>(kHeads),
                                             static_cast<std::size_t>(parts) *
                                                 static_cast<std::size_t>(wg_threads)),
                              sycl::range<3>(1, 1, static_cast<std::size_t>(wg_threads))),
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
                const int wg_idx  = static_cast<int>(item.get_group(0));
                const int r       = wg_idx / width_groups;
                const int wg      = wg_idx % width_groups;
                const int kv_h    = static_cast<int>(item.get_group(1));
                const int part    = static_cast<int>(item.get_group(2));
                const int wg_lane = static_cast<int>(item.get_local_id(2));
                const int tok_w   = wg_lane >> 1;
                const int m_half  = wg_lane & 1;

                const int row_len_cols = batch.lengths[r];
                if (row_len_cols <= 0) { return; }
                const int valid_cols = batch.width < row_len_cols ? batch.width : row_len_cols;
                const int local      = wg * wg_toks + tok_w;
                if (local >= valid_cols) { return; }

                const int active_parts =
                    esimd_decode_grouped_row_active_parts<Sliding>(batch, r, parts);
                if (part >= active_parts) { return; }

                const int first      = r * batch.width;
                const int col        = first + local;
                const int past       = batch.pos[first];
                const int pos        = batch.pos[col];
                const int end        = pos + 1;
                const int begin      = Sliding ? (end > kWindow ? (end - kWindow) : 0) : 0;
                const int align_beg  = Sliding ? (begin & ~31) : 0;
                const int tiles32    = (end - align_beg + 31) / 32;
                const int tile_begin = align_beg + 32 * (tiles32 * part / active_parts);
                const int tile_end   = align_beg + 32 * (tiles32 * (part + 1) / active_parts);

                if (tile_begin >= tile_end || tile_begin >= end) {
                    if (active_parts > 1) {
#pragma unroll
                        for (int rr = 0; rr < 8; ++rr) {
                            const int hh    = kv_h * kGroup + m_half * 8 + rr;
                            const auto base = static_cast<std::int64_t>(col) * kQueries + hh;
                            float* dest     = scratch + (base * parts + part) * kPartialStride;
                            dest[kDim]      = kNegInf;
                            dest[kDim + 1]  = 0.0f;
                        }
                    }
                    return;
                }

                esimd::simd<std::uint32_t, 64> q_reg[8];
                const Bf16* q_gmem = data + static_cast<std::int64_t>(col) * kStride +
                                     (kv_h * kGroup + m_half * 8) * kDim;
                esimd_load_q_m8<Aligned64>(q_gmem, q_reg);

                esimd::simd<float, 128> o_reg[8];
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) { o_reg[dt] = 0.0f; }
                esimd::simd<float, 8> m_vec(kNegInf);
                esimd::simd<float, 8> z_vec(0.0f);

                esimd_attend_range_m8<Sliding, Aligned64, esimd_lsc::cache_hint::cached,
                                      esimd_lsc::cache_hint::cached>(
                    data, cache, r, first, past, kv_h, begin, tile_begin, tile_end, end, wg_lane,
                    q_reg, o_reg, m_vec, z_vec);

                if (active_parts == 1) {
                    esimd_write_gated_out_m8<Aligned64>(data, out, col, kv_h, m_half, o_reg, z_vec);
                    return;
                }

#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int hh    = kv_h * kGroup + m_half * 8 + rr;
                    const auto base = static_cast<std::int64_t>(col) * kQueries + hh;
                    float* dest     = scratch + (base * parts + part) * kPartialStride;
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        const auto o_row =
                            o_reg[dt].template bit_cast_view<float, 8, 16>().row(rr).read();
                        esimd::block_store<float, 16>(
                            dest + dt * 16, o_row,
                            esimd::properties{esimd::alignment<Aligned64 ? 16 : 4>});
                    }
                    dest[kDim]     = m_vec[rr];
                    dest[kDim + 1] = z_vec[rr];
                }
            });
    });
}

// Flash-GQA-16:1 Prefill (ragged single & multi-sequence):
// Pure Xe2 ESIMD XMX kernel (M=8 per thread -> GRF-256, 0 spills, 0 SLM, 0 barriers):
// - Reverse-ordered Bq=8 token workgroups (16 HW threads = 8 tokens x 2 M-halves) eliminate
//   causal stragglers and share KV pages 16x in L1/L2.
template <bool Sliding, bool Aligned64>
void launch_attend_prefill(sycl::queue& queue, const Bf16* data, Batch batch, KvStore cache,
                           Bf16* out) {
    constexpr int kBq        = 8;
    constexpr int kWgThreads = kBq * 2;
    const int num_q_blocks   = (batch.n + kBq - 1) / kBq;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for<AttendPrefillKernel<Sliding, Aligned64>>(
            sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(kHeads),
                                             static_cast<std::size_t>(num_q_blocks) * kWgThreads),
                              sycl::range<2>(1, kWgThreads)),
            [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                const int kv_h     = static_cast<int>(item.get_group(0));
                const int wg_lane  = static_cast<int>(item.get_local_id(1));
                const int tok_w    = wg_lane >> 1;
                const int m_half   = wg_lane & 1;
                const int col_base = (num_q_blocks - 1 - static_cast<int>(item.get_group(1))) * kBq;
                const int col      = col_base + tok_w;
                if (col >= batch.n) { return; }

                const int r     = batch.segments ? batch.segments[col] : (col / batch.width);
                const int first = batch.cu ? batch.cu[r] : (r * batch.width);
                if (col - first >= batch.lengths[r]) { return; }

                const int past  = batch.pos[first];
                const int pos   = batch.pos[col];
                const int end       = pos + 1;
                const int begin     = Sliding ? (end > kWindow ? (end - kWindow) : 0) : 0;
                const int align_beg = Sliding ? (begin & ~31) : 0;

                esimd::simd<std::uint32_t, 64> q_reg[8];
                const Bf16* q_gmem = data + static_cast<std::int64_t>(col) * kStride +
                                     (kv_h * kGroup + m_half * 8) * kDim;
                esimd_load_q_m8<Aligned64>(q_gmem, q_reg);

                esimd::simd<float, 128> o_reg[8];
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) { o_reg[dt] = 0.0f; }
                esimd::simd<float, 8> m_vec(kNegInf);
                esimd::simd<float, 8> z_vec(0.0f);

                esimd_attend_range_m8<Sliding, Aligned64, esimd_lsc::cache_hint::cached,
                                      esimd_lsc::cache_hint::cached>(
                    data, cache, r, first, past, kv_h, begin, align_beg, end, end, wg_lane, q_reg,
                    o_reg, m_vec, z_vec);

                esimd_write_gated_out_m8<Aligned64>(data, out, col, kv_h, m_half, o_reg, z_vec);
            });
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
                        decode_grouped_row_active_parts<Sliding>(batch, r, parts);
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
    const int parts   = b.ragged
                            ? 1
                            : (b.width >= 2
                                   ? (Sliding ? kSlidingGroupedDecodeParts
                                              : kGlobalGroupedDecodeParts)
                                   : (Sliding ? kSlidingSingleDecodeParts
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

    const std::uintptr_t ptr_bits =
        reinterpret_cast<std::uintptr_t>(projected) | reinterpret_cast<std::uintptr_t>(output) |
        reinterpret_cast<std::uintptr_t>(scratch) | reinterpret_cast<std::uintptr_t>(cache.k) |
        reinterpret_cast<std::uintptr_t>(cache.v);
    const bool aligned16 = (ptr_bits & 15U) == 0;
    const bool aligned64 = (ptr_bits & 63U) == 0;

    if (parts > 1) {
        if (b.width >= 2) {
            if (aligned64) {
                launch_attend_decode_grouped<Sliding, true>(queue, projected, batch, cache,
                                                            batch_rows(b), parts, scratch, output);
            } else {
                launch_attend_decode_grouped<Sliding, false>(queue, projected, batch, cache,
                                                             batch_rows(b), parts, scratch, output);
            }
            if (aligned16) {
                launch_merge<Sliding, true, true>(queue, projected, batch, parts, scratch, output);
            } else {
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
        if (aligned64) {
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
