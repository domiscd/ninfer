#pragma once

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

#include <cstdint>

namespace ninfer::ops::arc_b70_linear {

namespace esimd     = sycl::ext::intel::esimd;
namespace esimd_xmx = sycl::ext::intel::esimd::xmx;
namespace esimd_lsc = sycl::ext::intel::experimental::esimd;

// IEEE-754 Round-to-Nearest-Even FP32 -> BF16 bits with NaN-quieting (sets quiet bit 0x0040).
inline esimd::simd<std::uint16_t, 16> esimd_f32_to_bf16_bits(esimd::simd<float, 16> v) noexcept {
    esimd::simd<std::uint32_t, 16> u       = v.template bit_cast_view<std::uint32_t>();
    esimd::simd_mask<16> is_nan            = (u & 0x7fffffffu) > 0x7f800000u;
    esimd::simd<std::uint32_t, 16> rounded = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    esimd::simd<std::uint32_t, 16> qnan    = (u >> 16) | 0x0040u;
    rounded.merge(qnan, is_nan);
    return esimd::convert<std::uint16_t>(rounded);
}

} // namespace ninfer::ops::arc_b70_linear
