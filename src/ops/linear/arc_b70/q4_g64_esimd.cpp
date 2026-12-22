#include "ops/linear/arc_b70/common.h"
#include "ops/linear/arc_b70/esimd_common.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::arc_b70_linear {
namespace {

template <int TgM, int TgN, int Mt, int Nt>
struct ArcB70Q4G64W4A8EsimdKernel;

// Intel ESIMD Native s4 x s8 W4A8 XMX GEMM (93.5 TOPS measured @ T=256).
template <int TgM, int TgN, int Mt, int Nt>
void launch_q4_g64_w4a8_esimd(sycl::queue& q, const std::uint8_t* w_codes,
                              const sycl::half* w_scales, const std::int8_t* x_i8,
                              const float* x_scale, std::uint16_t* out, int n, int k, int padded_k,
                              int t, int t_stride) {
    static constexpr int kBm    = TgM * Mt * 8;
    static constexpr int kBn    = TgN * Nt * 16;
    const std::size_t grid_m    = static_cast<std::size_t>((n + kBm - 1) / kBm);
    const std::size_t grid_n    = static_cast<std::size_t>((t + kBn - 1) / kBn);
    const int logical_groups    = (k + 63) / 64;
    const int k_groups_stride   = padded_k / 64;
    const int x_height          = logical_groups * 64;
    const std::uint32_t a_pitch = static_cast<std::uint32_t>(padded_k / 2);
    const std::uint32_t b_pitch = static_cast<std::uint32_t>(t_stride);

    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ArcB70Q4G64W4A8EsimdKernel<TgM, TgN, Mt, Nt>>(
            sycl::nd_range<2>{
                sycl::range<2>{grid_m * static_cast<std::size_t>(TgM),
                               grid_n * static_cast<std::size_t>(TgN)},
                sycl::range<2>{static_cast<std::size_t>(TgM), static_cast<std::size_t>(TgN)}},
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                const int m0 = static_cast<int>(it.get_global_id(0)) * (Mt * 8);
                const int n0 = static_cast<int>(it.get_global_id(1)) * (Nt * 16);
                if (m0 >= n || n0 >= t) return;

                esimd::simd<float, 128> acc[Mt][Nt];
#pragma unroll
                for (int mi = 0; mi < Mt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < Nt; ++ni) acc[mi][ni] = 0.0f;
                }

                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 8, 1> cfg_a(
                    reinterpret_cast<const std::uint32_t*>(w_codes), a_pitch - 1,
                    static_cast<std::uint32_t>(n) - 1, a_pitch - 1, 0, 0);
                esimd_lsc::config_2d_mem_access<std::int8_t, 16, 32, 1> cfg_b(
                    x_i8, b_pitch - 1, static_cast<std::uint32_t>(x_height) - 1, b_pitch - 1, 0, 0);

                std::size_t ws_row_off[Mt][8];
#pragma unroll
                for (int mi = 0; mi < Mt; ++mi) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int row    = m0 + mi * 8 + r;
                        const int safe_r = (row < n) ? row : (n - 1);
                        ws_row_off[mi][r] =
                            static_cast<std::size_t>(safe_r) *
                            static_cast<std::size_t>(k_groups_stride);
                    }
                }

                for (int g = 0; g < logical_groups; ++g) {
                    const int kk0 = g * 64;
                    esimd::simd<std::uint32_t, 32> a0[Mt], a1[Mt];
                    float ws[Mt][8];
#pragma unroll
                    for (int mi = 0; mi < Mt; ++mi) {
                        cfg_a.set_x(static_cast<std::uint32_t>(g * 8));
                        cfg_a.set_y(static_cast<std::uint32_t>(m0 + mi * 8));
                        auto a_full = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 8, 1, false, false>(
                            cfg_a);
                        auto a2d = a_full.template bit_cast_view<std::uint32_t, 8, 8>();
                        a0[mi].template bit_cast_view<std::uint32_t, 8, 4>() =
                            a2d.template select<8, 1, 4, 1>(0, 0);
                        a1[mi].template bit_cast_view<std::uint32_t, 8, 4>() =
                            a2d.template select<8, 1, 4, 1>(0, 4);
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            ws[mi][r] = static_cast<float>(
                                w_scales[ws_row_off[mi][r] + static_cast<std::size_t>(g)]);
                        }
                    }

#pragma unroll
                    for (int ni = 0; ni < Nt; ++ni) {
                        const int col_base = n0 + ni * 16;
                        cfg_b.set_x(static_cast<std::uint32_t>(col_base));
                        cfg_b.set_y(static_cast<std::uint32_t>(kk0));
                        auto b0_raw =
                            esimd_lsc::lsc_load_2d<std::int8_t, 16, 32, 1, false, true>(cfg_b);
                        esimd::simd<std::uint32_t, 128> b0 =
                            b0_raw.template bit_cast_view<std::uint32_t>();
                        cfg_b.set_y(static_cast<std::uint32_t>(kk0 + 32));
                        auto b1_raw =
                            esimd_lsc::lsc_load_2d<std::int8_t, 16, 32, 1, false, true>(cfg_b);
                        esimd::simd<std::uint32_t, 128> b1 =
                            b1_raw.template bit_cast_view<std::uint32_t>();
                        esimd::simd<float, 16> xs = esimd::block_load<float, 16>(
                            x_scale + static_cast<std::size_t>(g) * static_cast<std::size_t>(t_stride) +
                            static_cast<std::size_t>(col_base));
#pragma unroll
                        for (int mi = 0; mi < Mt; ++mi) {
                            esimd::simd<std::int32_t, 128> tmp(0);
                            tmp = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                                  std::uint32_t, esimd_xmx::dpas_argument_type::s8,
                                                  esimd_xmx::dpas_argument_type::s4>(tmp, b0, a0[mi]);
                            tmp = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                                  std::uint32_t, esimd_xmx::dpas_argument_type::s8,
                                                  esimd_xmx::dpas_argument_type::s4>(tmp, b1, a1[mi]);
                            auto tmp_f = esimd::convert<float>(tmp);
                            auto acc2d = acc[mi][ni].template bit_cast_view<float, 8, 16>();
                            auto tmp2d = tmp_f.template bit_cast_view<float, 8, 16>();
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                acc2d.row(r) += tmp2d.row(r) * (xs * ws[mi][r]);
                            }
                        }
                    }
                }

#pragma unroll
                for (int mi = 0; mi < Mt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < Nt; ++ni) {
                        const int col_base = n0 + ni * 16;
                        if (col_base >= t) continue;
                        auto acc2d = acc[mi][ni].template bit_cast_view<float, 8, 16>();
                        esimd::simd<std::uint32_t, 16> col_idx(static_cast<std::uint32_t>(col_base),
                                                               1u);
                        esimd::simd_mask<16> pred = col_idx < static_cast<std::uint32_t>(t);
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int out_row = m0 + mi * 8 + r;
                            if (out_row < n) {
                                esimd::simd<std::uint16_t, 16> b16 =
                                    esimd_f32_to_bf16_bits(acc2d.row(r));
                                esimd::simd<std::uint64_t, 16> byte_off =
                                    (esimd::convert<std::uint64_t>(col_idx) *
                                         static_cast<std::uint64_t>(n) +
                                     static_cast<std::uint64_t>(out_row)) *
                                    2ull;
                                esimd::scatter<std::uint16_t, 16>(out, byte_off, b16, pred);
                            }
                        }
                    }
                }
            });
    });
}

} // namespace

void launch_q4_g64_w4a8_esimd_dispatch(sycl::queue& q, const std::uint8_t* w_codes,
                                       const sycl::half* w_scales, const std::int8_t* x_i8,
                                       const float* x_scale, std::uint16_t* out, int n, int k,
                                       int padded_k, int t, int t_stride) {
    if (t <= 16) {
        launch_q4_g64_w4a8_esimd<8, 1, 2, 1>(q, w_codes, w_scales, x_i8, x_scale, out, n, k,
                                             padded_k, t, t_stride);
    } else if (t <= 64) {
        launch_q4_g64_w4a8_esimd<4, 4, 2, 1>(q, w_codes, w_scales, x_i8, x_scale, out, n, k,
                                             padded_k, t, t_stride);
    } else {
        launch_q4_g64_w4a8_esimd<2, 8, 2, 2>(q, w_codes, w_scales, x_i8, x_scale, out, n, k,
                                             padded_k, t, t_stride);
    }
}

} // namespace ninfer::ops::arc_b70_linear
