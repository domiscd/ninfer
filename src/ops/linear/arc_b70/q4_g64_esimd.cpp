#include "ops/linear/arc_b70/common.h"
#include "ops/linear/arc_b70/esimd_common.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::arc_b70_linear {
namespace {

template <int TgM, int NtBlocks, bool SplitKActive, bool Ws2D>
struct ArcB70Q4G64W4A8SmallTEsimdKernel;

template <int TgM, int TgN, int Mt, int Nt, bool HasSplitK, bool Ws2D>
struct ArcB70Q4G64W4A8EsimdKernel;

// ---------------------------------------------------------------------------
// 1. Small-T (5..16) Transposed ESIMD W4A8 Kernel: C^T = X^T * W^T
//    - Each HW thread computes 16 contiguous output rows x (NtBlocks * 8) tokens:
//      NtBlocks=1 (kBn=8) for T <= 8, NtBlocks=2 (kBn=16) for 9 <= T <= 16.
//    - Single 512B 2D transposed load of w_codes yields exact DPAS src1 (s4) layout
//      with zero register shuffling (SRC1_OPERANDS_PER_CHAN = 2 for s4 x s8).
//    - Batched 8-group 2D transposed load of w_scales + lsc_prefetch_2d pipelining.
//    - Deterministic Split-K into FP32 partial-sum buffer (SplitKActive) or direct
//      coalesced 32B BF16 block stores (zero scatter).
// ---------------------------------------------------------------------------
template <int TgM, int NtBlocks, bool SplitKActive, bool Ws2D>
void launch_q4_g64_w4a8_esimd_small_t_impl(sycl::queue& q, const std::uint8_t* w_codes,
                                           const sycl::half* w_scales, const std::int8_t* x_i8,
                                           const float* x_scale, float* partial,
                                           std::uint16_t* out, int n, int n_pad16, int k,
                                           int padded_k, int k_stride, int t, int t_scale_stride,
                                           int split_k) {
    static constexpr int kBm          = TgM * 16;
    static constexpr int kPrefetchDist = 3;
    const std::size_t grid_m          = static_cast<std::size_t>((n + kBm - 1) / kBm);
    const std::size_t grid_s          = SplitKActive ? static_cast<std::size_t>(split_k) : 1u;
    const int logical_groups          = (k + 63) / 64;
    const int k_groups_stride         = padded_k / 64;
    const std::uint32_t a_pitch       = static_cast<std::uint32_t>(padded_k / 2);
    const std::uint32_t ws_pitch      = static_cast<std::uint32_t>(k_groups_stride * 2);

    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ArcB70Q4G64W4A8SmallTEsimdKernel<TgM, NtBlocks, SplitKActive, Ws2D>>(
            sycl::nd_range<2>{
                sycl::range<2>{grid_m * static_cast<std::size_t>(TgM), grid_s},
                sycl::range<2>{static_cast<std::size_t>(TgM), std::size_t{1}}},
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                const int m0 = static_cast<int>(it.get_global_id(0)) * 16;
                if (m0 >= n) return;
                const int s = SplitKActive ? static_cast<int>(it.get_global_id(1)) : 0;

                int g_begin = 0;
                int g_end   = logical_groups;
                if constexpr (SplitKActive) {
                    split_k_group_range(logical_groups, split_k, s, g_begin, g_end);
                }

                esimd::simd<float, 128> acc[NtBlocks];
#pragma unroll
                for (int ni = 0; ni < NtBlocks; ++ni) acc[ni] = 0.0f;

                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 16, 1> cfg_w(
                    reinterpret_cast<const std::uint32_t*>(w_codes), a_pitch - 1,
                    static_cast<std::uint32_t>(n) - 1, a_pitch - 1, 0, m0);
                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 16, 1> cfg_w_pf(cfg_w);

                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 8, 2> cfg_x(
                    reinterpret_cast<const std::uint32_t*>(x_i8),
                    static_cast<std::uint32_t>(k_stride) - 1, static_cast<std::uint32_t>(t) - 1,
                    static_cast<std::uint32_t>(k_stride) - 1, 0, 0);

                // Prologue software prefetches into L1/L2.
#pragma unroll
                for (int p = 0; p < kPrefetchDist; ++p) {
                    if (g_begin + p < g_end) {
                        cfg_w_pf.set_x((g_begin + p) * 8);
                        esimd_lsc::lsc_prefetch_2d<std::uint32_t, 8, 16, 1, false, false,
                                                   esimd_lsc::cache_hint::cached,
                                                   esimd_lsc::cache_hint::cached>(cfg_w_pf);
                    }
                }

                const auto process_group = [&](int g, esimd::simd<float, 16> ws) SYCL_ESIMD_FUNCTION {
                    if (g + kPrefetchDist < g_end) {
                        cfg_w_pf.set_x((g + kPrefetchDist) * 8);
                        esimd_lsc::lsc_prefetch_2d<std::uint32_t, 8, 16, 1, false, false,
                                                   esimd_lsc::cache_hint::cached,
                                                   esimd_lsc::cache_hint::cached>(cfg_w_pf);
                    }
                    cfg_w.set_x(g * 8);
                    auto w_raw =
                        esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false>(cfg_w);
                    esimd::simd<std::uint32_t, 64> b0 = w_raw.template select<64, 1>(0);
                    esimd::simd<std::uint32_t, 64> b1 = w_raw.template select<64, 1>(64);

                    esimd::simd<float, NtBlocks * 8> xs = esimd::block_load<float, NtBlocks * 8>(
                        x_scale + static_cast<std::size_t>(g) *
                                      static_cast<std::size_t>(t_scale_stride));

                    cfg_x.set_x(g * 16);
#pragma unroll
                    for (int ni = 0; ni < NtBlocks; ++ni) {
                        cfg_x.set_y(ni * 8);
                        auto x_raw =
                            esimd_lsc::lsc_load_2d<std::uint32_t, 8, 8, 2, false, false>(cfg_x);
                        esimd::simd<std::uint32_t, 64> a0 = x_raw.template select<64, 1>(0);
                        esimd::simd<std::uint32_t, 64> a1 = x_raw.template select<64, 1>(64);

                        esimd::simd<std::int32_t, 128> tmp =
                            esimd_xmx::dpas<8, 8, std::int32_t, std::uint32_t, std::uint32_t,
                                            esimd_xmx::dpas_argument_type::s4,
                                            esimd_xmx::dpas_argument_type::s8>(b0, a0);
                        tmp = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                              std::uint32_t, esimd_xmx::dpas_argument_type::s4,
                                              esimd_xmx::dpas_argument_type::s8>(tmp, b1, a1);
                        auto tmp_f = esimd::convert<float>(tmp);
                        auto acc2d = acc[ni].template bit_cast_view<float, 8, 16>();
                        auto tmp2d = tmp_f.template bit_cast_view<float, 8, 16>();
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float xs_r = xs[ni * 8 + r];
                            acc2d.row(r) =
                                esimd_lsc::fma(tmp2d.row(r).read(), ws * xs_r, acc2d.row(r).read());
                        }
                    }
                };

                if constexpr (Ws2D) {
                    esimd_lsc::config_2d_mem_access<std::uint32_t, 4, 16, 1> cfg_ws(
                        reinterpret_cast<const std::uint32_t*>(w_scales), ws_pitch - 1,
                        static_cast<std::uint32_t>(n) - 1, ws_pitch - 1, g_begin >> 1, m0);
                    esimd_lsc::config_2d_mem_access<std::uint32_t, 4, 16, 1> cfg_ws_pf(cfg_ws);
                    if (g_begin + 8 <= g_end) {
                        esimd_lsc::lsc_prefetch_2d<std::uint32_t, 4, 16, 1, false, false,
                                                   esimd_lsc::cache_hint::cached,
                                                   esimd_lsc::cache_hint::cached>(cfg_ws_pf);
                    }

                    int g0 = g_begin;
                    for (; g0 + 8 <= g_end; g0 += 8) {
                        cfg_ws.set_x(g0 >> 1);
                        auto ws_u32 =
                            esimd_lsc::lsc_load_2d<std::uint32_t, 4, 16, 1, true, false>(cfg_ws);
                        if (g0 + 16 <= g_end) {
                            cfg_ws_pf.set_x((g0 + 8) >> 1);
                            esimd_lsc::lsc_prefetch_2d<std::uint32_t, 4, 16, 1, false, false,
                                                       esimd_lsc::cache_hint::cached,
                                                       esimd_lsc::cache_hint::cached>(cfg_ws_pf);
                        }
                        auto ws_h = ws_u32.template bit_cast_view<sycl::half>();
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            auto pair_h = ws_h.template select<32, 1>(p * 32);
                            esimd::simd<float, 16> ws_even =
                                esimd::convert<float>(pair_h.template select<16, 2>(0).read());
                            esimd::simd<float, 16> ws_odd =
                                esimd::convert<float>(pair_h.template select<16, 2>(1).read());
                            process_group(g0 + p * 2 + 0, ws_even);
                            process_group(g0 + p * 2 + 1, ws_odd);
                        }
                    }
                    for (int g = g0; g < g_end; ++g) {
                        process_group(
                            g, esimd_gather_w_scales16(w_scales,
                                                       static_cast<std::size_t>(k_groups_stride),
                                                       m0, n, g));
                    }
                } else {
                    for (int g = g_begin; g < g_end; ++g) {
                        process_group(
                            g, esimd_gather_w_scales16(w_scales,
                                                       static_cast<std::size_t>(k_groups_stride),
                                                       m0, n, g));
                    }
                }

                if constexpr (SplitKActive) {
                    const std::size_t s_base =
                        static_cast<std::size_t>(s) * static_cast<std::size_t>(t) *
                        static_cast<std::size_t>(n_pad16);
#pragma unroll
                    for (int ni = 0; ni < NtBlocks; ++ni) {
                        auto acc2d = acc[ni].template bit_cast_view<float, 8, 16>();
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int tok = ni * 8 + r;
                            if (tok < t) {
                                esimd::block_store<float, 16>(
                                    partial + s_base +
                                        static_cast<std::size_t>(tok) *
                                            static_cast<std::size_t>(n_pad16) +
                                        static_cast<std::size_t>(m0),
                                    acc2d.row(r).read());
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int ni = 0; ni < NtBlocks; ++ni) {
                        auto acc2d = acc[ni].template bit_cast_view<float, 8, 16>();
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int tok = ni * 8 + r;
                            if (tok < t) {
                                esimd_store_bf16_row16(
                                    out, static_cast<std::size_t>(tok) * static_cast<std::size_t>(n),
                                    m0, n, esimd_f32_to_bf16_bits(acc2d.row(r).read()));
                            }
                        }
                    }
                }
            });
    });
}

// ---------------------------------------------------------------------------
// 2. Large-T (>= 17) Prefill ESIMD W4A8 XMX GEMM (89.9+ TOPS)
//    - Upgraded with batched 8-group 2D w_scales loads, lsc_prefetch_2d pipelining,
//      in-register epilogue transpose + coalesced 32B stores, and deterministic
//      hierarchical Split-K accumulation (HasSplitK) for exact 0-bit col-0 invariance
//      with the Small-T Split-K kernel.
// ---------------------------------------------------------------------------
template <int TgM, int TgN, int Mt, int Nt, bool HasSplitK, bool Ws2D>
void launch_q4_g64_w4a8_esimd(sycl::queue& q, const std::uint8_t* w_codes,
                              const sycl::half* w_scales, const std::int8_t* x_i8,
                              const float* x_scale, std::uint16_t* out, int n, int k, int padded_k,
                              int t, int t_stride, int split_k) {
    static_assert(Mt == 2);
    static constexpr int kBm           = TgM * Mt * 8;
    static constexpr int kBn           = TgN * Nt * 16;
    static constexpr int kPrefetchDist = 2;
    const std::size_t grid_m           = static_cast<std::size_t>((n + kBm - 1) / kBm);
    const std::size_t grid_n           = static_cast<std::size_t>((t + kBn - 1) / kBn);
    const int logical_groups           = (k + 63) / 64;
    const int k_groups_stride          = padded_k / 64;
    const int x_height                 = logical_groups * 64;
    const std::uint32_t a_pitch        = static_cast<std::uint32_t>(padded_k / 2);
    const std::uint32_t b_pitch        = static_cast<std::uint32_t>(t_stride);
    const std::uint32_t ws_pitch       = static_cast<std::uint32_t>(k_groups_stride * 2);

    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ArcB70Q4G64W4A8EsimdKernel<TgM, TgN, Mt, Nt, HasSplitK, Ws2D>>(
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

                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 16, 1> cfg_a(
                    reinterpret_cast<const std::uint32_t*>(w_codes), a_pitch - 1,
                    static_cast<std::uint32_t>(n) - 1, a_pitch - 1, 0, m0);
                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 16, 1> cfg_a_pf(cfg_a);
                esimd_lsc::config_2d_mem_access<std::int8_t, 16, 32, 1> cfg_b(
                    x_i8, b_pitch - 1, static_cast<std::uint32_t>(x_height) - 1, b_pitch - 1, 0, 0);

                const auto run_range = [&](int g_begin, int g_end,
                                           esimd::simd<float, 128> (&dst)[Mt][Nt]) SYCL_ESIMD_FUNCTION {
#pragma unroll
                    for (int p = 0; p < kPrefetchDist; ++p) {
                        if (g_begin + p < g_end) {
                            cfg_a_pf.set_x((g_begin + p) * 8);
                            esimd_lsc::lsc_prefetch_2d<std::uint32_t, 8, 16, 1, false, false,
                                                       esimd_lsc::cache_hint::cached,
                                                       esimd_lsc::cache_hint::cached>(cfg_a_pf);
                        }
                    }

                    const auto step_group = [&](int g, esimd::simd<float, 16> ws) SYCL_ESIMD_FUNCTION {
                        if (g + kPrefetchDist < g_end) {
                            cfg_a_pf.set_x((g + kPrefetchDist) * 8);
                            esimd_lsc::lsc_prefetch_2d<std::uint32_t, 8, 16, 1, false, false,
                                                       esimd_lsc::cache_hint::cached,
                                                       esimd_lsc::cache_hint::cached>(cfg_a_pf);
                        }
                        cfg_a.set_x(g * 8);
                        auto a_all =
                            esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, false, false>(cfg_a);
                        auto a_2d = a_all.template bit_cast_view<std::uint32_t, 16, 8>();
                        esimd::simd<std::uint32_t, 32> a0[Mt], a1[Mt];
#pragma unroll
                        for (int mi = 0; mi < Mt; ++mi) {
                            a0[mi].template bit_cast_view<std::uint32_t, 8, 4>() =
                                a_2d.template select<8, 1, 4, 1>(mi * 8, 0);
                            a1[mi].template bit_cast_view<std::uint32_t, 8, 4>() =
                                a_2d.template select<8, 1, 4, 1>(mi * 8, 4);
                        }

                        const int kk0 = g * 64;
#pragma unroll
                        for (int ni = 0; ni < Nt; ++ni) {
                            const int col_base = n0 + ni * 16;
                            if (col_base >= t) continue;
                            cfg_b.set_x(col_base);
                            cfg_b.set_y(kk0);
                            auto b0_raw =
                                esimd_lsc::lsc_load_2d<std::int8_t, 16, 32, 1, false, true>(cfg_b);
                            esimd::simd<std::uint32_t, 128> b0 =
                                b0_raw.template bit_cast_view<std::uint32_t>();
                            cfg_b.set_y(kk0 + 32);
                            auto b1_raw =
                                esimd_lsc::lsc_load_2d<std::int8_t, 16, 32, 1, false, true>(cfg_b);
                            esimd::simd<std::uint32_t, 128> b1 =
                                b1_raw.template bit_cast_view<std::uint32_t>();
                            esimd::simd<float, 16> xs = esimd::block_load<float, 16>(
                                x_scale +
                                static_cast<std::size_t>(g) * static_cast<std::size_t>(t_stride) +
                                static_cast<std::size_t>(col_base));
#pragma unroll
                            for (int mi = 0; mi < Mt; ++mi) {
                                esimd::simd<std::int32_t, 128> tmp =
                                    esimd_xmx::dpas<8, 8, std::int32_t, std::uint32_t,
                                                    std::uint32_t,
                                                    esimd_xmx::dpas_argument_type::s8,
                                                    esimd_xmx::dpas_argument_type::s4>(b0, a0[mi]);
                                tmp = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t,
                                                      std::uint32_t, std::uint32_t,
                                                      esimd_xmx::dpas_argument_type::s8,
                                                      esimd_xmx::dpas_argument_type::s4>(
                                    tmp, b1, a1[mi]);
                                auto tmp_f = esimd::convert<float>(tmp);
                                auto acc2d = dst[mi][ni].template bit_cast_view<float, 8, 16>();
                                auto tmp2d = tmp_f.template bit_cast_view<float, 8, 16>();
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float ws_r = ws[mi * 8 + r];
                                    acc2d.row(r) = esimd_lsc::fma(tmp2d.row(r).read(), xs * ws_r,
                                                                  acc2d.row(r).read());
                                }
                            }
                        }
                    };

                    if constexpr (Ws2D) {
                        esimd_lsc::config_2d_mem_access<std::uint32_t, 4, 16, 1> cfg_ws(
                            reinterpret_cast<const std::uint32_t*>(w_scales), ws_pitch - 1,
                            static_cast<std::uint32_t>(n) - 1, ws_pitch - 1, g_begin >> 1, m0);
                        int g0 = g_begin;
                        for (; g0 + 8 <= g_end; g0 += 8) {
                            cfg_ws.set_x(g0 >> 1);
                            auto ws_u32 =
                                esimd_lsc::lsc_load_2d<std::uint32_t, 4, 16, 1, true, false>(
                                    cfg_ws);
                            auto ws_h = ws_u32.template bit_cast_view<sycl::half>();
#pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                auto pair_h = ws_h.template select<32, 1>(p * 32);
                                esimd::simd<float, 16> ws_even =
                                    esimd::convert<float>(pair_h.template select<16, 2>(0).read());
                                esimd::simd<float, 16> ws_odd =
                                    esimd::convert<float>(pair_h.template select<16, 2>(1).read());
                                step_group(g0 + p * 2 + 0, ws_even);
                                step_group(g0 + p * 2 + 1, ws_odd);
                            }
                        }
                        for (int g = g0; g < g_end; ++g) {
                            step_group(
                                g, esimd_gather_w_scales16(
                                       w_scales, static_cast<std::size_t>(k_groups_stride), m0, n,
                                       g));
                        }
                    } else {
                        for (int g = g_begin; g < g_end; ++g) {
                            step_group(
                                g, esimd_gather_w_scales16(
                                       w_scales, static_cast<std::size_t>(k_groups_stride), m0, n,
                                       g));
                        }
                    }
                };

                if constexpr (!HasSplitK) {
                    run_range(0, logical_groups, acc);
                } else {
                    for (int s = 0; s < split_k; ++s) {
                        int g_begin = 0;
                        int g_end   = 0;
                        split_k_group_range(logical_groups, split_k, s, g_begin, g_end);
                        esimd::simd<float, 128> part[Mt][Nt];
#pragma unroll
                        for (int mi = 0; mi < Mt; ++mi) {
#pragma unroll
                            for (int ni = 0; ni < Nt; ++ni) part[mi][ni] = 0.0f;
                        }
                        run_range(g_begin, g_end, part);
                        if (s == 0) {
#pragma unroll
                            for (int mi = 0; mi < Mt; ++mi) {
#pragma unroll
                                for (int ni = 0; ni < Nt; ++ni) acc[mi][ni] = part[mi][ni];
                            }
                        } else {
#pragma unroll
                            for (int mi = 0; mi < Mt; ++mi) {
#pragma unroll
                                for (int ni = 0; ni < Nt; ++ni) acc[mi][ni] += part[mi][ni];
                            }
                        }
                    }
                }

                // In-register transpose + coalesced contiguous 16-row BF16 stores per active token.
#pragma unroll
                for (int ni = 0; ni < Nt; ++ni) {
                    const int col_base = n0 + ni * 16;
                    if (col_base >= t) continue;
                    esimd::simd<std::uint16_t, 128> b0, b1;
                    auto b0_2d = b0.template bit_cast_view<std::uint16_t, 8, 16>();
                    auto b1_2d = b1.template bit_cast_view<std::uint16_t, 8, 16>();
                    auto a0_2d = acc[0][ni].template bit_cast_view<float, 8, 16>();
                    auto a1_2d = acc[1][ni].template bit_cast_view<float, 8, 16>();
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        b0_2d.row(r) = esimd_f32_to_bf16_bits(a0_2d.row(r).read());
                        b1_2d.row(r) = esimd_f32_to_bf16_bits(a1_2d.row(r).read());
                    }
#pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        const int out_col = col_base + c;
                        if (out_col < t) {
                            esimd::simd<std::uint16_t, 16> col_vec;
                            col_vec.template select<8, 1>(0) = b0.template select<8, 16>(c);
                            col_vec.template select<8, 1>(8) = b1.template select<8, 16>(c);
                            esimd_store_bf16_row16(
                                out, static_cast<std::size_t>(out_col) * static_cast<std::size_t>(n),
                                m0, n, col_vec);
                        }
                    }
                }
            });
    });
}

} // namespace

void launch_q4_g64_w4a8_esimd_small_t(sycl::queue& q, const std::uint8_t* w_codes,
                                      const sycl::half* w_scales, const std::int8_t* x_i8,
                                      const float* x_scale, float* partial, std::uint16_t* out,
                                      int n, int n_pad16, int k, int padded_k, int k_stride, int t,
                                      int t_scale_stride, int split_k) {
    const std::uint32_t ws_pitch = static_cast<std::uint32_t>((padded_k / 64) * 2);
    const bool ws_2d_ok = ((reinterpret_cast<std::uintptr_t>(w_scales) & 63u) == 0u) &&
                          (ws_pitch >= 64u) && ((ws_pitch & 15u) == 0u);
    const bool use_sk = (split_k > 1);

    if (t <= 8) {
        if (use_sk && ws_2d_ok) {
            launch_q4_g64_w4a8_esimd_small_t_impl<4, 1, true, true>(
                q, w_codes, w_scales, x_i8, x_scale, partial, out, n, n_pad16, k, padded_k,
                k_stride, t, t_scale_stride, split_k);
        } else if (use_sk) {
            launch_q4_g64_w4a8_esimd_small_t_impl<4, 1, true, false>(
                q, w_codes, w_scales, x_i8, x_scale, partial, out, n, n_pad16, k, padded_k,
                k_stride, t, t_scale_stride, split_k);
        } else if (ws_2d_ok) {
            launch_q4_g64_w4a8_esimd_small_t_impl<4, 1, false, true>(
                q, w_codes, w_scales, x_i8, x_scale, partial, out, n, n_pad16, k, padded_k,
                k_stride, t, t_scale_stride, split_k);
        } else {
            launch_q4_g64_w4a8_esimd_small_t_impl<4, 1, false, false>(
                q, w_codes, w_scales, x_i8, x_scale, partial, out, n, n_pad16, k, padded_k,
                k_stride, t, t_scale_stride, split_k);
        }
    } else {
        if (use_sk && ws_2d_ok) {
            launch_q4_g64_w4a8_esimd_small_t_impl<4, 2, true, true>(
                q, w_codes, w_scales, x_i8, x_scale, partial, out, n, n_pad16, k, padded_k,
                k_stride, t, t_scale_stride, split_k);
        } else if (use_sk) {
            launch_q4_g64_w4a8_esimd_small_t_impl<4, 2, true, false>(
                q, w_codes, w_scales, x_i8, x_scale, partial, out, n, n_pad16, k, padded_k,
                k_stride, t, t_scale_stride, split_k);
        } else if (ws_2d_ok) {
            launch_q4_g64_w4a8_esimd_small_t_impl<4, 2, false, true>(
                q, w_codes, w_scales, x_i8, x_scale, partial, out, n, n_pad16, k, padded_k,
                k_stride, t, t_scale_stride, split_k);
        } else {
            launch_q4_g64_w4a8_esimd_small_t_impl<4, 2, false, false>(
                q, w_codes, w_scales, x_i8, x_scale, partial, out, n, n_pad16, k, padded_k,
                k_stride, t, t_scale_stride, split_k);
        }
    }
}

void launch_q4_g64_w4a8_esimd_dispatch(sycl::queue& q, const std::uint8_t* w_codes,
                                       const sycl::half* w_scales, const std::int8_t* x_i8,
                                       const float* x_scale, std::uint16_t* out, int n, int k,
                                       int padded_k, int t, int t_stride, int split_k) {
    const std::uint32_t ws_pitch = static_cast<std::uint32_t>((padded_k / 64) * 2);
    const bool ws_2d_ok = ((reinterpret_cast<std::uintptr_t>(w_scales) & 63u) == 0u) &&
                          (ws_pitch >= 64u) && ((ws_pitch & 15u) == 0u);
    const bool has_sk = (split_k > 1);

    if (t <= 64) {
        if (has_sk && ws_2d_ok) {
            launch_q4_g64_w4a8_esimd<4, 4, 2, 1, true, true>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, t, t_stride, split_k);
        } else if (has_sk) {
            launch_q4_g64_w4a8_esimd<4, 4, 2, 1, true, false>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, t, t_stride, split_k);
        } else if (ws_2d_ok) {
            launch_q4_g64_w4a8_esimd<4, 4, 2, 1, false, true>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, t, t_stride, split_k);
        } else {
            launch_q4_g64_w4a8_esimd<4, 4, 2, 1, false, false>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, t, t_stride, split_k);
        }
    } else if (!has_sk) {
        if (ws_2d_ok) {
            launch_q4_g64_w4a8_esimd<2, 8, 2, 2, false, true>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, t, t_stride, split_k);
        } else {
            launch_q4_g64_w4a8_esimd<2, 8, 2, 2, false, false>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, t, t_stride, split_k);
        }
    } else {
        // When HasSplitK is active (small N <= 16384), keep Nt=1 (<4,4,2,1>) so acc + part
        // stay at 32 GRFs total (0 spills, high occupancy).
        if (ws_2d_ok) {
            launch_q4_g64_w4a8_esimd<4, 4, 2, 1, true, true>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, t, t_stride, split_k);
        } else {
            launch_q4_g64_w4a8_esimd<4, 4, 2, 1, true, false>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, t, t_stride, split_k);
        }
    }
}

} // namespace ninfer::ops::arc_b70_linear
