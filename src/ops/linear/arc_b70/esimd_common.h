#pragma once

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::arc_b70_linear {

namespace esimd     = sycl::ext::intel::esimd;
namespace esimd_xmx = sycl::ext::intel::esimd::xmx;
namespace esimd_lsc = sycl::ext::intel::experimental::esimd;

// IEEE-754 Round-to-Nearest-Even FP32 -> BF16 bits with NaN-quieting (sets quiet bit 0x0040).
inline SYCL_ESIMD_FUNCTION esimd::simd<std::uint16_t, 16> esimd_f32_to_bf16_bits(
    esimd::simd<float, 16> v) noexcept {
    esimd::simd<std::uint32_t, 16> u       = v.template bit_cast_view<std::uint32_t>();
    esimd::simd_mask<16> is_nan            = (u & 0x7fffffffu) > 0x7f800000u;
    esimd::simd<std::uint32_t, 16> rounded = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    esimd::simd<std::uint32_t, 16> qnan    = (u >> 16) | 0x0040u;
    rounded.merge(qnan, is_nan);
    return esimd::convert<std::uint16_t>(rounded);
}

// Coalesced store of 16 contiguous BF16 output rows [m0..m0+15] for one token column.
// Uses a single 32-byte LSC block store when full-tile and 4B-aligned; falls back to
// predicated contiguous scatter for odd N or the final partial row tile.
inline SYCL_ESIMD_FUNCTION void esimd_store_bf16_row16(std::uint16_t* out,
                                                       std::size_t col_elem_off, int m0, int n,
                                                       esimd::simd<std::uint16_t, 16> b16) noexcept {
    if (m0 + 16 <= n && (n & 1) == 0) {
        esimd::block_store<std::uint16_t, 16>(out + col_elem_off + static_cast<std::size_t>(m0),
                                              b16, esimd::properties{esimd::alignment<4>});
    } else {
        esimd::simd<std::uint32_t, 16> row_idx(static_cast<std::uint32_t>(m0), 1u);
        esimd::simd_mask<16> pred = row_idx < static_cast<std::uint32_t>(n);
        esimd::simd<std::uint64_t, 16> byte_off =
            (static_cast<std::uint64_t>(col_elem_off) + esimd::convert<std::uint64_t>(row_idx)) *
            2ull;
        esimd::scatter<std::uint16_t, 16>(out, byte_off, b16, pred);
    }
}

// Single-instruction gather of 16 FP16 weight scales for rows [m0..m0+15] at group g.
// Used for tail groups (< 8 remaining) and non-2D-eligible scale pitches.
inline SYCL_ESIMD_FUNCTION esimd::simd<float, 16> esimd_gather_w_scales16(
    const sycl::half* w_scales, std::size_t k_groups_stride, int m0, int n, int g) noexcept {
    esimd::simd<std::uint32_t, 16> row_idx(static_cast<std::uint32_t>(m0), 1u);
    esimd::simd_mask<16> pred = row_idx < static_cast<std::uint32_t>(n);
    esimd::simd<std::uint64_t, 16> byte_off =
        (esimd::convert<std::uint64_t>(row_idx) * static_cast<std::uint64_t>(k_groups_stride) +
         static_cast<std::uint64_t>(g)) *
        2ull;
    esimd::simd<std::uint16_t, 16> zero(0u);
    esimd::simd<std::uint16_t, 16> raw = esimd_lsc::lsc_gather<std::uint16_t, 1>(
        reinterpret_cast<const std::uint16_t*>(w_scales), byte_off, pred, zero);
    return esimd::convert<float>(raw.template bit_cast_view<sycl::half>().read());
}

} // namespace ninfer::ops::arc_b70_linear
