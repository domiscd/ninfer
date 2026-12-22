#include "ops/linear/arc_b70/common.h"
#include "ops/linear/arc_b70/esimd_common.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::arc_b70_linear {
namespace {

template <int TgM, int NtBlocks, bool SplitKActive, bool Ws2D>
struct ArcB70Q4G64W4A8SmallTEsimdKernel;

template <int TgM, int TgN, int Mw, int Nt, bool HasSplitK, bool Ws2D>
struct ArcB70Q4G64W4A8OriBEsimdKernel;

// ---------------------------------------------------------------------------
// 1. Small-T (5..16) Transposed ESIMD W4A8 Kernel: C^T = X^T * W^T
//    - 2-group (64B full-cacheline) paired back-to-back transposed W loads
//      with L1/L2 cached hints, zero software prefetch branches (zero sync.allrd),
//      and batched 8-group w_scales + x_scale loads.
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
    static constexpr int kBm     = TgM * 16;
    const std::size_t grid_m     = static_cast<std::size_t>((n + kBm - 1) / kBm);
    const std::size_t grid_s     = SplitKActive ? static_cast<std::size_t>(split_k) : 1u;
    const int logical_groups     = (k + 63) / 64;
    const int k_groups_stride    = padded_k / 64;
    const std::uint32_t a_pitch  = static_cast<std::uint32_t>(padded_k / 2);
    const std::uint32_t ws_pitch = static_cast<std::uint32_t>(k_groups_stride * 2);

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

                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 8, 2> cfg_x(
                    reinterpret_cast<const std::uint32_t*>(x_i8),
                    static_cast<std::uint32_t>(k_stride) - 1, static_cast<std::uint32_t>(t) - 1,
                    static_cast<std::uint32_t>(k_stride) - 1, 0, 0);

                const auto compute_single = [&](int g, esimd::simd<float, 16> ws,
                                                esimd::simd<float, NtBlocks * 8> xs)
                                                SYCL_ESIMD_FUNCTION {
                    cfg_w.set_x(g * 8);
                    auto w_raw = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false,
                                                        esimd_lsc::cache_hint::cached,
                                                        esimd_lsc::cache_hint::cached>(cfg_w);
                    cfg_x.set_x(g * 16);
#pragma unroll
                    for (int ni = 0; ni < NtBlocks; ++ni) {
                        cfg_x.set_y(ni * 8);
                        auto x_raw = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 8, 2, false, false,
                                                            esimd_lsc::cache_hint::cached,
                                                            esimd_lsc::cache_hint::cached>(cfg_x);
                        auto tmp = esimd_xmx::dpas<8, 8, std::int32_t, std::uint32_t,
                                                   std::uint32_t,
                                                   esimd_xmx::dpas_argument_type::s4,
                                                   esimd_xmx::dpas_argument_type::s8>(
                            w_raw.template select<64, 1>(0).read(),
                            x_raw.template select<64, 1>(0).read());
                        tmp = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                              std::uint32_t, esimd_xmx::dpas_argument_type::s4,
                                              esimd_xmx::dpas_argument_type::s8>(
                            tmp, w_raw.template select<64, 1>(64).read(),
                            x_raw.template select<64, 1>(64).read());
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

                const auto compute_pair = [&](int g_even, esimd::simd<float, 16> ws0,
                                              esimd::simd<float, 16> ws1,
                                              esimd::simd<float, NtBlocks * 8> xs0,
                                              esimd::simd<float, NtBlocks * 8> xs1)
                                              SYCL_ESIMD_FUNCTION {
                    esimd::simd<std::uint32_t, 128> x0[NtBlocks], x1[NtBlocks];
                    cfg_x.set_x(g_even * 16);
#pragma unroll
                    for (int ni = 0; ni < NtBlocks; ++ni) {
                        cfg_x.set_y(ni * 8);
                        x0[ni] = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 8, 2, false, false,
                                                        esimd_lsc::cache_hint::cached,
                                                        esimd_lsc::cache_hint::cached>(cfg_x);
                    }
                    cfg_x.set_x((g_even + 1) * 16);
#pragma unroll
                    for (int ni = 0; ni < NtBlocks; ++ni) {
                        cfg_x.set_y(ni * 8);
                        x1[ni] = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 8, 2, false, false,
                                                        esimd_lsc::cache_hint::cached,
                                                        esimd_lsc::cache_hint::cached>(cfg_x);
                    }
                    // Issue BOTH halves of the 64B cacheline back-to-back!
                    cfg_w.set_x(g_even * 8);
                    auto w0 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false,
                                                     esimd_lsc::cache_hint::cached,
                                                     esimd_lsc::cache_hint::cached>(cfg_w);
                    cfg_w.set_x((g_even + 1) * 8);
                    auto w1 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false,
                                                     esimd_lsc::cache_hint::cached,
                                                     esimd_lsc::cache_hint::cached>(cfg_w);
#pragma unroll
                    for (int ni = 0; ni < NtBlocks; ++ni) {
                        auto tmp0 = esimd_xmx::dpas<8, 8, std::int32_t, std::uint32_t,
                                                    std::uint32_t,
                                                    esimd_xmx::dpas_argument_type::s4,
                                                    esimd_xmx::dpas_argument_type::s8>(
                            w0.template select<64, 1>(0).read(),
                            x0[ni].template select<64, 1>(0).read());
                        tmp0 = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                               std::uint32_t, esimd_xmx::dpas_argument_type::s4,
                                               esimd_xmx::dpas_argument_type::s8>(
                            tmp0, w0.template select<64, 1>(64).read(),
                            x0[ni].template select<64, 1>(64).read());
                        auto f0    = esimd::convert<float>(tmp0);
                        auto acc2d = acc[ni].template bit_cast_view<float, 8, 16>();
                        auto f0_2d = f0.template bit_cast_view<float, 8, 16>();
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float xs_r = xs0[ni * 8 + r];
                            acc2d.row(r) =
                                esimd_lsc::fma(f0_2d.row(r).read(), ws0 * xs_r, acc2d.row(r).read());
                        }
                    }
#pragma unroll
                    for (int ni = 0; ni < NtBlocks; ++ni) {
                        auto tmp1 = esimd_xmx::dpas<8, 8, std::int32_t, std::uint32_t,
                                                    std::uint32_t,
                                                    esimd_xmx::dpas_argument_type::s4,
                                                    esimd_xmx::dpas_argument_type::s8>(
                            w1.template select<64, 1>(0).read(),
                            x1[ni].template select<64, 1>(0).read());
                        tmp1 = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                               std::uint32_t, esimd_xmx::dpas_argument_type::s4,
                                               esimd_xmx::dpas_argument_type::s8>(
                            tmp1, w1.template select<64, 1>(64).read(),
                            x1[ni].template select<64, 1>(64).read());
                        auto f1    = esimd::convert<float>(tmp1);
                        auto acc2d = acc[ni].template bit_cast_view<float, 8, 16>();
                        auto f1_2d = f1.template bit_cast_view<float, 8, 16>();
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float xs_r = xs1[ni * 8 + r];
                            acc2d.row(r) =
                                esimd_lsc::fma(f1_2d.row(r).read(), ws1 * xs_r, acc2d.row(r).read());
                        }
                    }
                };

                int g0 = g_begin;
                if constexpr (Ws2D) {
                    esimd_lsc::config_2d_mem_access<std::uint32_t, 4, 16, 1> cfg_ws(
                        reinterpret_cast<const std::uint32_t*>(w_scales), ws_pitch - 1,
                        static_cast<std::uint32_t>(n) - 1, ws_pitch - 1, g_begin >> 1, m0);
                    for (; g0 + 8 <= g_end; g0 += 8) {
                        cfg_ws.set_x(g0 >> 1);
                        auto ws_u32 = esimd_lsc::lsc_load_2d<std::uint32_t, 4, 16, 1, true, false,
                                                             esimd_lsc::cache_hint::cached,
                                                             esimd_lsc::cache_hint::cached>(cfg_ws);
                        esimd::simd<float, NtBlocks * 64> xs_batch;
                        const float* xs_ptr =
                            x_scale +
                            static_cast<std::size_t>(g0) * static_cast<std::size_t>(t_scale_stride);
                        if constexpr (NtBlocks == 1) {
                            xs_batch = esimd::block_load<float, 64>(xs_ptr);
                        } else {
                            xs_batch.template select<64, 1>(0) =
                                esimd::block_load<float, 64>(xs_ptr);
                            xs_batch.template select<64, 1>(64) =
                                esimd::block_load<float, 64>(xs_ptr + 64);
                        }
                        auto ws_h = ws_u32.template bit_cast_view<sycl::half>();
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            auto pair_h = ws_h.template select<32, 1>(p * 32);
                            esimd::simd<float, 16> ws0 =
                                esimd::convert<float>(pair_h.template select<16, 2>(0).read());
                            esimd::simd<float, 16> ws1 =
                                esimd::convert<float>(pair_h.template select<16, 2>(1).read());
                            auto xs0 = xs_batch
                                           .template select<NtBlocks * 8, 1>(
                                               (p * 2 + 0) * t_scale_stride)
                                           .read();
                            auto xs1 = xs_batch
                                           .template select<NtBlocks * 8, 1>(
                                               (p * 2 + 1) * t_scale_stride)
                                           .read();
                            compute_pair(g0 + p * 2, ws0, ws1, xs0, xs1);
                        }
                    }
                }
                for (; g0 + 2 <= g_end; g0 += 2) {
                    auto ws0 = esimd_gather_w_scales16(
                        w_scales, static_cast<std::size_t>(k_groups_stride), m0, n, g0);
                    auto ws1 = esimd_gather_w_scales16(
                        w_scales, static_cast<std::size_t>(k_groups_stride), m0, n, g0 + 1);
                    auto xs0 = esimd::block_load<float, NtBlocks * 8>(
                        x_scale +
                        static_cast<std::size_t>(g0) * static_cast<std::size_t>(t_scale_stride));
                    auto xs1 = esimd::block_load<float, NtBlocks * 8>(
                        x_scale + static_cast<std::size_t>(g0 + 1) *
                                      static_cast<std::size_t>(t_scale_stride));
                    compute_pair(g0, ws0, ws1, xs0, xs1);
                }
                if (g0 < g_end) {
                    auto ws0 = esimd_gather_w_scales16(
                        w_scales, static_cast<std::size_t>(k_groups_stride), m0, n, g0);
                    auto xs0 = esimd::block_load<float, NtBlocks * 8>(
                        x_scale +
                        static_cast<std::size_t>(g0) * static_cast<std::size_t>(t_scale_stride));
                    compute_single(g0, ws0, xs0);
                }

                if constexpr (SplitKActive) {
                    const std::size_t s_base = static_cast<std::size_t>(s) *
                                               static_cast<std::size_t>(t) *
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
// 2. Large-T (>= 17) Prefill Orientation-B ESIMD W4A8 XMX GEMM (C^T = X^T * W^T)
//    - Zero activation_prep SLM transpose, zero epilogue transpose!
//    - 2D M-stripe L2 swizzle (GroupM=8), ping-pong tmp[2] XMX+FPU dual-issue,
//      compile-time tile indexing (0 spills in GRF-256), and deterministic
//      in-register Split-K accumulation (HasSplitK) for exact 0-bit col-0
//      invariance with Small-T (5..16).
// ---------------------------------------------------------------------------
template <int TgM, int TgN, int Mw, int Nt, bool HasSplitK, bool Ws2D>
void launch_q4_g64_w4a8_esimd_orib(sycl::queue& q, const std::uint8_t* w_codes,
                                   const sycl::half* w_scales, const std::int8_t* x_tok,
                                   const float* x_scale_tok, std::uint16_t* out, int n, int k,
                                   int padded_k, int k_stride, int t, int t_scale_stride,
                                   int split_k) {
    static_assert(Mw == 2 || Mw == 4);
    static_assert(Nt == 2 || Nt == 4);
    static constexpr int kRows   = Mw * 16;
    static constexpr int kCols   = Nt * 8;
    static constexpr int kBm     = TgM * kRows;
    static constexpr int kBn     = TgN * kCols;
    const int grid_m             = (n + kBm - 1) / kBm;
    const int grid_n             = (t + kBn - 1) / kBn;
    const int logical_groups     = (k + 63) / 64;
    const int k_groups_stride    = padded_k / 64;
    const std::uint32_t a_pitch  = static_cast<std::uint32_t>(padded_k / 2);
    const std::uint32_t x_pitch  = static_cast<std::uint32_t>(k_stride);
    const std::uint32_t ws_pitch = static_cast<std::uint32_t>(k_groups_stride * 2);

    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ArcB70Q4G64W4A8OriBEsimdKernel<TgM, TgN, Mw, Nt, HasSplitK, Ws2D>>(
            sycl::nd_range<2>{
                sycl::range<2>{static_cast<std::size_t>(grid_m) * static_cast<std::size_t>(TgM),
                               static_cast<std::size_t>(grid_n) * static_cast<std::size_t>(TgN)},
                sycl::range<2>{static_cast<std::size_t>(TgM), static_cast<std::size_t>(TgN)}},
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                const int raw_gm      = static_cast<int>(it.get_group(0));
                const int raw_gn      = static_cast<int>(it.get_group(1));
                const int linear_wg   = raw_gm * grid_n + raw_gn;
                const int stripe_size = 8 * grid_n;
                const int stripe_id   = linear_wg / stripe_size;
                const int in_stripe   = linear_wg % stripe_size;
                const int m_start     = stripe_id * 8;
                const int m_width     = (m_start + 8 <= grid_m) ? 8 : (grid_m - m_start);
                const int gm          = m_start + (in_stripe % m_width);
                const int gn          = in_stripe / m_width;

                const int m0 = gm * kBm + static_cast<int>(it.get_local_id(0)) * kRows;
                const int n0 = gn * kBn + static_cast<int>(it.get_local_id(1)) * kCols;
                if (m0 >= n || n0 >= t) return;

                esimd::simd<float, 128> acc[Mw][Nt];
                esimd::simd<float, 128> total_acc[HasSplitK ? Mw : 1][HasSplitK ? Nt : 1];

                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 16, 1> cfg_w(
                    reinterpret_cast<const std::uint32_t*>(w_codes), a_pitch - 1,
                    static_cast<std::uint32_t>(n) - 1, a_pitch - 1, 0, m0);
                esimd_lsc::config_2d_mem_access<std::uint32_t, 16, 32, 1> cfg_w_pf(
                    reinterpret_cast<const std::uint32_t*>(w_codes), a_pitch - 1,
                    static_cast<std::uint32_t>(n) - 1, a_pitch - 1, 0, m0);
                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 16, 2> cfg_x(
                    reinterpret_cast<const std::uint32_t*>(x_tok), x_pitch - 1,
                    static_cast<std::uint32_t>(t) - 1, x_pitch - 1, 0, n0);

                const auto drain_tile = [&](esimd::simd<std::int32_t, 128>& tmp_i32,
                                            esimd::simd<float, 128>& dst_acc,
                                            esimd::simd<float, 16>& ws_v,
                                            esimd::simd<float, 8> xs8) SYCL_ESIMD_FUNCTION {
                    auto acc2d = dst_acc.template bit_cast_view<float, 8, 16>();
#pragma unroll
                    for (int r = 0; r < 8; r += 2) {
                        esimd::simd<float, 32> f2 =
                            esimd::convert<float>(tmp_i32.template select<32, 1>(r * 16).read());
                        const float s0   = xs8[r + 0];
                        const float s1   = xs8[r + 1];
                        acc2d.row(r + 0) = esimd_lsc::fma(f2.template select<16, 1>(0).read(),
                                                          ws_v * s0, acc2d.row(r + 0).read());
                        acc2d.row(r + 1) = esimd_lsc::fma(f2.template select<16, 1>(16).read(),
                                                          ws_v * s1, acc2d.row(r + 1).read());
                    }
                };

                const int num_slices = HasSplitK ? split_k : 1;
                for (int s = 0; s < num_slices; ++s) {
                    int g_begin = 0;
                    int g_end   = logical_groups;
                    if constexpr (HasSplitK) {
                        split_k_group_range(logical_groups, split_k, s, g_begin, g_end);
                    }
#pragma unroll
                    for (int mi = 0; mi < Mw; ++mi) {
#pragma unroll
                        for (int ni = 0; ni < Nt; ++ni) acc[mi][ni] = 0.0f;
                    }

                    const auto step_group = [&](int g, esimd::simd<float, 16> (&ws)[Mw])
                                                SYCL_ESIMD_FUNCTION {
                        cfg_x.set_x(g * 16);
                        cfg_x.set_y(n0);
                        auto x_lo = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 2, false, false,
                                                           esimd_lsc::cache_hint::cached,
                                                           esimd_lsc::cache_hint::cached>(cfg_x);
                        esimd::simd<std::uint32_t, 256> x_hi;
                        if constexpr (Nt == 4) {
                            cfg_x.set_y(n0 + 16);
                            x_hi = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 2, false, false,
                                                          esimd_lsc::cache_hint::cached,
                                                          esimd_lsc::cache_hint::cached>(cfg_x);
                        }
                        auto get_a0 = [&](int ni) SYCL_ESIMD_FUNCTION {
                            if constexpr (Nt == 2) {
                                return x_lo.template select<64, 1>(ni * 64).read();
                            } else {
                                return (ni < 2)
                                           ? x_lo.template select<64, 1>(ni * 64).read()
                                           : x_hi.template select<64, 1>((ni - 2) * 64).read();
                            }
                        };
                        auto get_a1 = [&](int ni) SYCL_ESIMD_FUNCTION {
                            if constexpr (Nt == 2) {
                                return x_lo.template select<64, 1>(128 + ni * 64).read();
                            } else {
                                return (ni < 2)
                                           ? x_lo.template select<64, 1>(128 + ni * 64).read()
                                           : x_hi.template select<64, 1>(128 + (ni - 2) * 64).read();
                            }
                        };
                        esimd::simd<float, kCols> xs_all = esimd::block_load<float, kCols>(
                            x_scale_tok +
                            static_cast<std::size_t>(g) * static_cast<std::size_t>(t_scale_stride) +
                            static_cast<std::size_t>(n0));

                        cfg_w.set_x(g * 8);
                        cfg_w.set_y(m0);
                        esimd::simd<std::uint32_t, 128> w_cur =
                            esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false,
                                                   esimd_lsc::cache_hint::cached,
                                                   esimd_lsc::cache_hint::cached>(cfg_w);

                        esimd::simd<std::int32_t, 128> tmp[2];
                        tmp[0] = esimd_xmx::dpas<8, 8, std::int32_t, std::uint32_t, std::uint32_t,
                                                 esimd_xmx::dpas_argument_type::s4,
                                                 esimd_xmx::dpas_argument_type::s8>(
                            w_cur.template select<64, 1>(0).read(), get_a0(0));
                        tmp[0] = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                                 std::uint32_t, esimd_xmx::dpas_argument_type::s4,
                                                 esimd_xmx::dpas_argument_type::s8>(
                            tmp[0], w_cur.template select<64, 1>(64).read(), get_a1(0));
#pragma unroll
                        for (int mi = 0; mi < Mw; ++mi) {
                            esimd::simd<std::uint32_t, 128> w_nxt;
                            if (mi + 1 < Mw) {
                                cfg_w.set_y(m0 + (mi + 1) * 16);
                                w_nxt = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false,
                                                               esimd_lsc::cache_hint::cached,
                                                               esimd_lsc::cache_hint::cached>(cfg_w);
                            }
#pragma unroll
                            for (int ni = 0; ni < Nt; ++ni) {
                                const int idx = mi * Nt + ni;
                                if (idx > 0) {
                                    const int cur  = idx & 1;
                                    const int prev = cur ^ 1;
                                    const int p_mi = (idx - 1) / Nt;
                                    const int p_ni = (idx - 1) % Nt;
                                    tmp[cur] = esimd_xmx::dpas<8, 8, std::int32_t, std::uint32_t,
                                                               std::uint32_t,
                                                               esimd_xmx::dpas_argument_type::s4,
                                                               esimd_xmx::dpas_argument_type::s8>(
                                        w_cur.template select<64, 1>(0).read(), get_a0(ni));
                                    tmp[cur] = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t,
                                                               std::uint32_t, std::uint32_t,
                                                               esimd_xmx::dpas_argument_type::s4,
                                                               esimd_xmx::dpas_argument_type::s8>(
                                        tmp[cur], w_cur.template select<64, 1>(64).read(),
                                        get_a1(ni));
                                    drain_tile(tmp[prev], acc[p_mi][p_ni], ws[p_mi],
                                               xs_all.template select<8, 1>(p_ni * 8).read());
                                }
                            }
                            if (mi + 1 < Mw) w_cur = w_nxt;
                        }
                        drain_tile(tmp[(Mw * Nt - 1) & 1], acc[Mw - 1][Nt - 1], ws[Mw - 1],
                                   xs_all.template select<8, 1>((Nt - 1) * 8).read());
                    };

                    if constexpr (Ws2D) {
                        esimd_lsc::config_2d_mem_access<std::uint32_t, 4, 16, 1> cfg_ws(
                            reinterpret_cast<const std::uint32_t*>(w_scales), ws_pitch - 1,
                            static_cast<std::uint32_t>(n) - 1, ws_pitch - 1, g_begin >> 1, m0);
                        for (int g0 = g_begin; g0 < g_end; g0 += 8) {
                            esimd::simd<std::uint32_t, 64> ws_u32[Mw];
                            cfg_ws.set_x(g0 >> 1);
#pragma unroll
                            for (int mi = 0; mi < Mw; ++mi) {
                                cfg_ws.set_y(m0 + mi * 16);
                                ws_u32[mi] =
                                    esimd_lsc::lsc_load_2d<std::uint32_t, 4, 16, 1, true, false,
                                                           esimd_lsc::cache_hint::cached,
                                                           esimd_lsc::cache_hint::cached>(cfg_ws);
                            }
                            if (g0 + 8 <= g_end) {
#pragma unroll
                                for (int p = 0; p < 4; ++p) {
                                    const int g_even = g0 + p * 2;
                                    cfg_w_pf.set_x((g_even + 4) * 8);
                                    cfg_w_pf.set_y(m0);
                                    esimd_lsc::lsc_prefetch_2d<std::uint32_t, 16, 32, 1, false,
                                                               false, esimd_lsc::cache_hint::cached,
                                                               esimd_lsc::cache_hint::cached>(
                                        cfg_w_pf);
                                    if constexpr (Mw == 4) {
                                        cfg_w_pf.set_y(m0 + 32);
                                        esimd_lsc::lsc_prefetch_2d<
                                            std::uint32_t, 16, 32, 1, false, false,
                                            esimd_lsc::cache_hint::cached,
                                            esimd_lsc::cache_hint::cached>(cfg_w_pf);
                                    }
                                    esimd::simd<float, 16> ws_ev[Mw], ws_od[Mw];
#pragma unroll
                                    for (int mi = 0; mi < Mw; ++mi) {
                                        auto ws_h   = ws_u32[mi].template bit_cast_view<sycl::half>();
                                        auto pair_h = ws_h.template select<32, 1>(p * 32);
                                        ws_ev[mi]   = esimd::convert<float>(
                                            pair_h.template select<16, 2>(0).read());
                                        ws_od[mi]   = esimd::convert<float>(
                                            pair_h.template select<16, 2>(1).read());
                                    }
                                    step_group(g_even, ws_ev);
                                    step_group(g_even + 1, ws_od);
                                }
                            } else {
                                for (int p = 0; p < 4 && g0 + p * 2 < g_end; ++p) {
                                    const int g_even = g0 + p * 2;
                                    esimd::simd<float, 16> ws_ev[Mw], ws_od[Mw];
#pragma unroll
                                    for (int mi = 0; mi < Mw; ++mi) {
                                        auto ws_h   = ws_u32[mi].template bit_cast_view<sycl::half>();
                                        auto pair_h = ws_h.template select<32, 1>(p * 32);
                                        ws_ev[mi]   = esimd::convert<float>(
                                            pair_h.template select<16, 2>(0).read());
                                        ws_od[mi]   = esimd::convert<float>(
                                            pair_h.template select<16, 2>(1).read());
                                    }
                                    step_group(g_even, ws_ev);
                                    if (g_even + 1 < g_end) step_group(g_even + 1, ws_od);
                                }
                            }
                        }
                    } else {
                        for (int g = g_begin; g < g_end; ++g) {
                            esimd::simd<float, 16> ws[Mw];
#pragma unroll
                            for (int mi = 0; mi < Mw; ++mi) {
                                ws[mi] = esimd_gather_w_scales16(
                                    w_scales, static_cast<std::size_t>(k_groups_stride),
                                    m0 + mi * 16, n, g);
                            }
                            step_group(g, ws);
                        }
                    }

                    if constexpr (HasSplitK) {
#pragma unroll
                        for (int mi = 0; mi < Mw; ++mi) {
#pragma unroll
                            for (int ni = 0; ni < Nt; ++ni) {
                                if (s == 0) total_acc[mi][ni] = acc[mi][ni];
                                else total_acc[mi][ni] += acc[mi][ni];
                            }
                        }
                    }
                }

                // Zero-transpose direct coalesced BF16 stores!
#pragma unroll
                for (int ni = 0; ni < Nt; ++ni) {
                    const int tok_base = n0 + ni * 8;
                    if (tok_base >= t) continue;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int tok = tok_base + r;
                        if (tok < t) {
                            const std::size_t col_off =
                                static_cast<std::size_t>(tok) * static_cast<std::size_t>(n);
#pragma unroll
                            for (int mi = 0; mi < Mw; ++mi) {
                                const int m_sub = m0 + mi * 16;
                                if (m_sub < n) {
                                    auto& final_tile = [&]() -> esimd::simd<float, 128>& {
                                        if constexpr (HasSplitK) return total_acc[mi][ni];
                                        else return acc[mi][ni];
                                    }();
                                    auto acc2d = final_tile.template bit_cast_view<float, 8, 16>();
                                    esimd_store_bf16_row16(
                                        out, col_off, m_sub, n,
                                        esimd_f32_to_bf16_bits(acc2d.row(r).read()));
                                }
                            }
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
                                       int padded_k, int k_stride, int t, int t_scale_stride,
                                       int split_k) {
    const std::uint32_t ws_pitch = static_cast<std::uint32_t>((padded_k / 64) * 2);
    const bool ws_2d_ok = ((reinterpret_cast<std::uintptr_t>(w_scales) & 63u) == 0u) &&
                          (ws_pitch >= 64u) && ((ws_pitch & 15u) == 0u);
    const bool has_sk = (split_k > 1);

    if (!has_sk) {
        if (t <= 64) {
            if (ws_2d_ok) {
                launch_q4_g64_w4a8_esimd_orib<2, 4, 4, 2, false, true>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride, split_k);
            } else {
                launch_q4_g64_w4a8_esimd_orib<2, 4, 4, 2, false, false>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride, split_k);
            }
        } else if (t <= 512) {
            if (ws_2d_ok) {
                launch_q4_g64_w4a8_esimd_orib<2, 4, 4, 4, false, true>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride, split_k);
            } else {
                launch_q4_g64_w4a8_esimd_orib<2, 4, 4, 4, false, false>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride, split_k);
            }
        } else {
            if (ws_2d_ok) {
                launch_q4_g64_w4a8_esimd_orib<2, 8, 4, 4, false, true>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride, split_k);
            } else {
                launch_q4_g64_w4a8_esimd_orib<2, 8, 4, 4, false, false>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride, split_k);
            }
        }
    } else {
        if (t <= 512) {
            if (ws_2d_ok) {
                launch_q4_g64_w4a8_esimd_orib<2, 4, 4, 2, true, true>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride, split_k);
            } else {
                launch_q4_g64_w4a8_esimd_orib<2, 4, 4, 2, true, false>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride, split_k);
            }
        } else {
            if (ws_2d_ok) {
                launch_q4_g64_w4a8_esimd_orib<4, 4, 2, 4, true, true>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride, split_k);
            } else {
                launch_q4_g64_w4a8_esimd_orib<4, 4, 2, 4, true, false>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride, split_k);
            }
        }
    }
}

} // namespace ninfer::ops::arc_b70_linear
