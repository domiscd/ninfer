#include "ops/linear/arc_b70/common.h"

#include "ninfer/ops/packed_swiglu.h"
#include "ops/common/host/operands.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::arc_b70_linear {
namespace {

template <int TUnroll>
struct ArcB70Q4G64AluGemvKernel;

template <int Bm, int Bn, int SgM, int SgN>
struct ArcB70Q4G64W4A8SyclKernel;

void validate_q4_g64_weight_core(const Weight& w, const Tensor& out, const char* name) {
    namespace op = common::operand;
    if (w.qtype != QType::Q4_G64_FP16 || w.layout != QuantLayout::RowSplit ||
        w.scale_dtype != DType::FP16 || w.group != 64 || w.group_size != 64 || w.ndim != 2 ||
        w.n <= 0 || w.k <= 0 || w.shape[0] != w.n || w.shape[1] != w.k || w.shape[2] != 1 ||
        w.shape[3] != 1 || w.padded_shape[0] != w.n || w.padded_shape[1] < w.k ||
        (w.padded_shape[1] % 128) != 0 || w.padded_shape[2] != 1 || w.padded_shape[3] != 1 ||
        w.qhigh != nullptr || w.high_plane_bytes != 0 || w.payload == nullptr ||
        !op::aligned(w.qdata, 16) || !op::aligned(w.scales, 4)) {
        throw std::invalid_argument("Q4_G64_FP16 linear: invalid RowSplit weight");
    }
    const std::uint64_t padded_k     = static_cast<std::uint64_t>(w.padded_shape[1]);
    const std::uint64_t groups_row   = padded_k / 64ULL;
    const std::uint64_t codes_bytes  = static_cast<std::uint64_t>(w.n) * (padded_k / 2ULL);
    const std::uint64_t scales_bytes = static_cast<std::uint64_t>(w.n) * groups_row * 2ULL;
    const auto backing               = op::range(w.payload, w.payload_bytes, name);
    const auto codes                 = op::range(w.qdata, codes_bytes, name);
    const auto scales                = op::range(w.scales, scales_bytes, name);
    if (codes.begin < backing.begin || codes.end > backing.end || scales.begin < backing.begin ||
        scales.end > backing.end || op::overlaps(codes, scales)) {
        throw std::invalid_argument("Q4_G64_FP16 linear: weight planes exceed backing");
    }
    const auto out_range = op::range(out, name);
    op::disjoint(out_range, backing, name);
}

void validate_q4_g64_weight(const Weight& w, const Tensor& x, const Tensor& out) {
    namespace op        = common::operand;
    constexpr auto name = "Q4_G64_FP16 linear";
    validate_q4_g64_weight_core(w, out, name);
    op::disjoint(op::range(out, name), op::range(x, name), name);
}

// ---------------------------------------------------------------------------
// 1. Decode ALU GEMV (T in [1, 4]): 92-99% of 608 GB/s GDDR6
// ---------------------------------------------------------------------------
template <int TUnroll>
void launch_q4_g64_alu_gemv(sycl::queue& q, const std::uint8_t* w_codes, const sycl::half* w_scales,
                            const std::uint16_t* x, std::uint16_t* out, int n, int k, int padded_k,
                            int t) {
    static constexpr int kSgsPerWg  = 8;
    static constexpr int kWgThreads = kSgsPerWg * kSubGroupSize; // 128
    static constexpr int kRowsPerSg = 2;
    static constexpr int kRowsPerWg = kSgsPerWg * kRowsPerSg;    // 16
    const std::size_t num_wgs       = static_cast<std::size_t>((n + kRowsPerWg - 1) / kRowsPerWg);
    const std::size_t code_row_stride  = static_cast<std::size_t>(padded_k / 2);
    const std::size_t scale_row_stride = static_cast<std::size_t>(padded_k / 64);

    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ArcB70Q4G64AluGemvKernel<TUnroll>>(
            sycl::nd_range<1>{num_wgs * static_cast<std::size_t>(kWgThreads),
                              static_cast<std::size_t>(kWgThreads)},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg         = it.get_sub_group();
                const int tid   = static_cast<int>(it.get_local_linear_id());
                const int sg_id = tid >> 4;
                const int lane  = tid & 15;
                const int row0  = static_cast<int>(it.get_group_linear_id()) * kRowsPerWg +
                                  sg_id * kRowsPerSg;
                if (row0 >= n) return;
                const int row1            = row0 + 1;
                const int r1              = (row1 < n) ? row1 : row0;
                const std::size_t row0_c  = static_cast<std::size_t>(row0) * code_row_stride;
                const std::size_t row1_c  = static_cast<std::size_t>(r1) * code_row_stride;
                const std::size_t row0_s  = static_cast<std::size_t>(row0) * scale_row_stride;
                const std::size_t row1_s  = static_cast<std::size_t>(r1) * scale_row_stride;

                float acc0[TUnroll];
                float acc1[TUnroll];
#pragma unroll
                for (int col = 0; col < TUnroll; ++col) {
                    acc0[col] = 0.0f;
                    acc1[col] = 0.0f;
                }

                // Hot loop: step K by 512 (8 G64 groups, 16 lanes * 16B uint4 = 256B = 4 cachelines).
                const bool k_aligned8 = (k & 7) == 0;
                int k0                = 0;
                for (; k_aligned8 && k0 + 512 <= k; k0 += 512) {
                    const int g_mine       = (k0 >> 6) + (lane >> 1);
                    const std::size_t koff = static_cast<std::size_t>(k0 >> 1) +
                                             static_cast<std::size_t>(lane * 16);
                    const auto c4_0 = *reinterpret_cast<const sycl::uint4*>(w_codes + row0_c + koff);
                    const auto c4_1 = *reinterpret_cast<const sycl::uint4*>(w_codes + row1_c + koff);
                    const float sc0 =
                        static_cast<float>(w_scales[row0_s + static_cast<std::size_t>(g_mine)]);
                    const float sc1 =
                        static_cast<float>(w_scales[row1_s + static_cast<std::size_t>(g_mine)]);

                    const std::uint32_t cw0[4] = {c4_0.x(), c4_0.y(), c4_0.z(), c4_0.w()};
                    const std::uint32_t cw1[4] = {c4_1.x(), c4_1.y(), c4_1.z(), c4_1.w()};

                    float d0[TUnroll];
                    float d1[TUnroll];
#pragma unroll
                    for (int col = 0; col < TUnroll; ++col) {
                        d0[col] = 0.0f;
                        d1[col] = 0.0f;
                    }

#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const std::uint32_t w0 = cw0[p];
                        const std::uint32_t w1 = cw1[p];
                        float q0[8], q1[8];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int sh0 = 28 - j * 8;
                            const int sh1 = 24 - j * 8;
                            q0[2 * j + 0] =
                                static_cast<float>(static_cast<std::int32_t>(w0 << sh0) >> 28);
                            q0[2 * j + 1] =
                                static_cast<float>(static_cast<std::int32_t>(w0 << sh1) >> 28);
                            q1[2 * j + 0] =
                                static_cast<float>(static_cast<std::int32_t>(w1 << sh0) >> 28);
                            q1[2 * j + 1] =
                                static_cast<float>(static_cast<std::int32_t>(w1 << sh1) >> 28);
                        }
                        const std::size_t x_koff = static_cast<std::size_t>(k0 + lane * 32 + p * 8);
#pragma unroll
                        for (int col = 0; col < TUnroll; ++col) {
                            if (col < t) {
                                const auto xv = *reinterpret_cast<const sycl::uint4*>(
                                    x + static_cast<std::size_t>(col) * static_cast<std::size_t>(k) +
                                    x_koff);
                                const std::uint32_t xw[4] = {xv.x(), xv.y(), xv.z(), xv.w()};
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const float xf0 = sycl::bit_cast<float>(xw[j] << 16);
                                    const float xf1 = sycl::bit_cast<float>(xw[j] & 0xffff0000u);
                                    d0[col] = sycl::fma(q0[2 * j + 0], xf0, d0[col]);
                                    d0[col] = sycl::fma(q0[2 * j + 1], xf1, d0[col]);
                                    d1[col] = sycl::fma(q1[2 * j + 0], xf0, d1[col]);
                                    d1[col] = sycl::fma(q1[2 * j + 1], xf1, d1[col]);
                                }
                            }
                        }
                    }

#pragma unroll
                    for (int col = 0; col < TUnroll; ++col) {
                        if (col < t) {
                            acc0[col] = sycl::fma(d0[col], sc0, acc0[col]);
                            acc1[col] = sycl::fma(d1[col], sc1, acc1[col]);
                        }
                    }
                }

                // Tail loop for K % 512 != 0 (e.g. K = 8960, 128, 192, etc.): 64 elements/step.
                for (; k0 < k; k0 += 64) {
                    const int g     = k0 >> 6;
                    const float sc0 = static_cast<float>(w_scales[row0_s + static_cast<std::size_t>(g)]);
                    const float sc1 = static_cast<float>(w_scales[row1_s + static_cast<std::size_t>(g)]);
                    const int kk_base = k0 + lane * 4;
                    const std::size_t byte_off = static_cast<std::size_t>(kk_base >> 1);
                    const std::uint8_t b0a = w_codes[row0_c + byte_off + 0];
                    const std::uint8_t b0b = w_codes[row0_c + byte_off + 1];
                    const std::uint8_t b1a = w_codes[row1_c + byte_off + 0];
                    const std::uint8_t b1b = w_codes[row1_c + byte_off + 1];
                    const std::uint32_t pack0 =
                        static_cast<std::uint32_t>(b0a) | (static_cast<std::uint32_t>(b0b) << 8);
                    const std::uint32_t pack1 =
                        static_cast<std::uint32_t>(b1a) | (static_cast<std::uint32_t>(b1b) << 8);
                    float q0[4], q1[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int sh = 28 - j * 4;
                        q0[j] = static_cast<float>(static_cast<std::int32_t>(pack0 << sh) >> 28);
                        q1[j] = static_cast<float>(static_cast<std::int32_t>(pack1 << sh) >> 28);
                    }
#pragma unroll
                    for (int col = 0; col < TUnroll; ++col) {
                        if (col < t) {
                            float d0 = 0.0f;
                            float d1 = 0.0f;
                            const std::size_t col_off =
                                static_cast<std::size_t>(col) * static_cast<std::size_t>(k);
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int kk = kk_base + j;
                                if (kk < k) {
                                    const float xf = bf16_bits_to_f32(x[col_off + kk]);
                                    d0 = sycl::fma(q0[j], xf, d0);
                                    d1 = sycl::fma(q1[j], xf, d1);
                                }
                            }
                            acc0[col] = sycl::fma(d0, sc0, acc0[col]);
                            acc1[col] = sycl::fma(d1, sc1, acc1[col]);
                        }
                    }
                }

#pragma unroll
                for (int col = 0; col < TUnroll; ++col) {
                    if (col < t) {
                        const float s0 = sycl::reduce_over_group(sg, acc0[col], sycl::plus<float>());
                        const float s1 = sycl::reduce_over_group(sg, acc1[col], sycl::plus<float>());
                        if (lane == 0) {
                            const std::size_t col_off =
                                static_cast<std::size_t>(col) * static_cast<std::size_t>(n);
                            out[col_off + static_cast<std::size_t>(row0)] = f32_to_bf16_bits(s0);
                            if (row1 < n) {
                                out[col_off + static_cast<std::size_t>(row1)] = f32_to_bf16_bits(s1);
                            }
                        }
                    }
                }
            });
    });
}

// ---------------------------------------------------------------------------
// 2. SYCL joint_matrix W4A8 fallback (when w_codes is not 64B aligned)
// ---------------------------------------------------------------------------
template <int Bm, int Bn, int SgM, int SgN>
void launch_q4_g64_w4a8_sycl(sycl::queue& q, const std::uint8_t* w_codes,
                             const sycl::half* w_scales, const std::int8_t* x_i8,
                             const float* x_scale, std::uint16_t* out, int n, int k, int padded_k,
                             int t, int t_stride, int split_k) {
    static constexpr int kNumSgs       = SgM * SgN;
    static constexpr int kWgThreads    = kNumSgs * kSubGroupSize;
    static constexpr int kMt           = (Bm / SgM) / 8;
    static constexpr int kNt           = (Bn / SgN) / 16;
    static constexpr int kStrideI8     = 80;
    static constexpr int kStrideVec    = 5;
    const std::size_t grid_m           = static_cast<std::size_t>((n + Bm - 1) / Bm);
    const std::size_t grid_n           = static_cast<std::size_t>((t + Bn - 1) / Bn);
    const int logical_groups           = (k + 63) / 64;
    const int k_groups_stride          = padded_k / 64;
    const std::size_t code_row_stride  = static_cast<std::size_t>(padded_k / 2);
    std::int8_t* x_nc                  = const_cast<std::int8_t*>(x_i8);

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> a_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bm * kStrideVec)}, cgh);
        cgh.parallel_for<ArcB70Q4G64W4A8SyclKernel<Bm, Bn, SgM, SgN>>(
            sycl::nd_range<2>{
                sycl::range<2>{grid_m * static_cast<std::size_t>(kWgThreads), grid_n},
                sycl::range<2>{static_cast<std::size_t>(kWgThreads), std::size_t{1}}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                auto wg          = it.get_group();
                auto sg          = it.get_sub_group();
                const int tid    = static_cast<int>(it.get_local_id(0));
                const int sg_id  = tid >> 4;
                const int lane   = tid & 15;
                const int wg_m0  = static_cast<int>(it.get_group(0)) * Bm;
                const int sg_m_o = (sg_id / SgN) * (kMt * 8);
                const int m0     = wg_m0 + sg_m_o;
                const int n0     = static_cast<int>(it.get_group(1)) * Bn + (sg_id % SgN) * (kNt * 16);

                auto a_base = local_u4_as_i8_ptr(a_slm);
                auto b_ptr  = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                       sycl::access::decorated::no>(x_nc);

                float acc[kMt][kNt][8];
                float part[kMt][kNt][8];
#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            acc[mi][ni][r]  = 0.0f;
                            part[mi][ni][r] = 0.0f;
                        }
                    }
                }

                const auto load_a_slot = [&](int g, int slot) {
                    const std::size_t sbase = static_cast<std::size_t>(slot * Bm * kStrideVec);
                    for (int task = tid; task < Bm * 4; task += kWgThreads) {
                        const int lr  = task >> 2;
                        const int qch = task & 3;
                        const int row = wg_m0 + lr;
                        if (row < n) {
                            const auto raw2 = *reinterpret_cast<const sycl::uint2*>(
                                w_codes + static_cast<std::size_t>(row) * code_row_stride +
                                static_cast<std::size_t>(g * 32 + qch * 8));
                            const auto u0 = unpack_s4_u32_to_i8x8_u2(raw2.x());
                            const auto u1 = unpack_s4_u32_to_i8x8_u2(raw2.y());
                            a_slm[sbase + static_cast<std::size_t>(lr * kStrideVec + qch)] =
                                sycl::uint4(u0.x(), u0.y(), u1.x(), u1.y());
                        } else {
                            a_slm[sbase + static_cast<std::size_t>(lr * kStrideVec + qch)] =
                                sycl::uint4(0u);
                        }
                    }
                };

                load_a_slot(0, 0);
                sycl::group_barrier(wg);

                int cur_s     = 0;
                int cur_begin = 0;
                int cur_end   = logical_groups;
                if (split_k > 1) {
                    split_k_group_range(logical_groups, split_k, 0, cur_begin, cur_end);
                }

                for (int g = 0; g < logical_groups; ++g) {
                    const int cur = g & 1;
                    const int nxt = cur ^ 1;
                    if (g + 1 < logical_groups) load_a_slot(g + 1, nxt);

                    const int kk0 = g * 64;
                    auto a_cur    = a_base + cur * (Bm * kStrideI8);
                    static_assert(kNt == 1);
                    sycl_matrix::joint_matrix<sycl::sub_group, std::int8_t, sycl_matrix::use::b, 32,
                                              16, sycl_matrix::layout::row_major>
                        sub_b0, sub_b1;
                    float xs0 = 0.0f;
                    if (n0 < t) {
                        sycl_matrix::joint_matrix_load(
                            sg, sub_b0,
                            b_ptr +
                                static_cast<std::size_t>(kk0) * static_cast<std::size_t>(t_stride) +
                                static_cast<std::size_t>(n0),
                            static_cast<std::size_t>(t_stride));
                        sycl_matrix::joint_matrix_load(
                            sg, sub_b1,
                            b_ptr +
                                static_cast<std::size_t>(kk0 + 32) *
                                    static_cast<std::size_t>(t_stride) +
                                static_cast<std::size_t>(n0),
                            static_cast<std::size_t>(t_stride));
                        xs0 = x_scale[static_cast<std::size_t>(g) *
                                          static_cast<std::size_t>(t_stride) +
                                      static_cast<std::size_t>(n0 + lane)];
                    }

                    const int ws_row =
                        (lane < kMt * 8 && m0 + lane < n) ? (m0 + lane) : std::min(m0, n - 1);
                    const float ws_lane =
                        (m0 + lane < n)
                            ? static_cast<float>(
                                  w_scales[static_cast<std::size_t>(ws_row) *
                                               static_cast<std::size_t>(k_groups_stride) +
                                           static_cast<std::size_t>(g)])
                            : 0.0f;

#pragma unroll
                    for (int mi = 0; mi < kMt; ++mi) {
                        if (n0 < t) {
                            sycl_matrix::joint_matrix<sycl::sub_group, std::int8_t,
                                                      sycl_matrix::use::a, 8, 32,
                                                      sycl_matrix::layout::row_major>
                                a0, a1;
                            sycl_matrix::joint_matrix_load(
                                sg, a0, a_cur + (sg_m_o + mi * 8) * kStrideI8 + 0, kStrideI8);
                            sycl_matrix::joint_matrix_load(
                                sg, a1, a_cur + (sg_m_o + mi * 8) * kStrideI8 + 32, kStrideI8);
                            sycl_matrix::joint_matrix<sycl::sub_group, std::int32_t,
                                                      sycl_matrix::use::accumulator, 8, 16>
                                tmp_c;
                            sycl_matrix::joint_matrix_fill(sg, tmp_c, 0);
                            sycl_matrix::joint_matrix_mad(sg, tmp_c, a0, sub_b0, tmp_c);
                            sycl_matrix::joint_matrix_mad(sg, tmp_c, a1, sub_b1, tmp_c);
                            auto wi = sycl::ext::oneapi::detail::get_wi_data(sg, tmp_c);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float ws_r = sycl::select_from_group(
                                    sg, ws_lane, static_cast<std::uint32_t>(mi * 8 + r));
                                const float prod_a =
                                    static_cast<float>(static_cast<std::int32_t>(wi[r]));
                                if (split_k > 1) {
                                    part[mi][0][r] = sycl::fma(prod_a, ws_r * xs0, part[mi][0][r]);
                                } else {
                                    acc[mi][0][r] = sycl::fma(prod_a, ws_r * xs0, acc[mi][0][r]);
                                }
                            }
                        }
                    }
                    if (split_k > 1 && g + 1 == cur_end) {
#pragma unroll
                        for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                acc[mi][0][r] =
                                    (cur_s == 0) ? part[mi][0][r] : (acc[mi][0][r] + part[mi][0][r]);
                                part[mi][0][r] = 0.0f;
                            }
                        }
                        ++cur_s;
                        if (cur_s < split_k) {
                            split_k_group_range(logical_groups, split_k, cur_s, cur_begin, cur_end);
                        }
                    }
                    if (g + 1 < logical_groups) sycl::group_barrier(wg);
                }

#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
                        const int out_col = n0 + ni * 16 + lane;
                        if (out_col < t) {
                            const std::size_t col_off =
                                static_cast<std::size_t>(out_col) * static_cast<std::size_t>(n);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const int out_row = m0 + mi * 8 + r;
                                if (out_row < n) {
                                    out[col_off + static_cast<std::size_t>(out_row)] =
                                        f32_to_bf16_bits(acc[mi][ni][r]);
                                }
                            }
                        }
                    }
                }
            });
    });
}

template <bool FusedSwiGLU>
void run_q4_a8_chunk(sycl::queue& q, const std::uint8_t* w_codes, const sycl::half* w_scales,
                     const std::uint16_t* x_ptr, std::uint16_t* out_ptr, int n, int k, int padded_k,
                     int t, MemoryArena* workspace) {
    if (workspace == nullptr) {
        throw std::invalid_argument("Q4_G64_FP16 AllowA8 linear requires caller workspace");
    }
    const int logical_groups = (k + 63) / 64;
    const int k_pad64        = logical_groups * 64;
    const int split_k        = select_esimd_split_k(n, k, 64);
    const bool esimd_ok =
        ((reinterpret_cast<std::uintptr_t>(w_codes) & 63u) == 0u) && (padded_k >= 128);

    auto scope = workspace->scope();
    if (t <= 16 && esimd_ok) {
        const int k_stride       = small_t_k_stride(k);
        const int t_scale_stride = small_t_scale_stride(t);
        const int n_pad16        = align_up_int(n, 16);
        const std::size_t i8_bytes =
            align_up_size(static_cast<std::size_t>(t) * static_cast<std::size_t>(k_stride), 256);
        const std::size_t sc_bytes = align_up_size(
            static_cast<std::size_t>(logical_groups) * static_cast<std::size_t>(t_scale_stride) *
                sizeof(float),
            256);
        auto* x_i8    = static_cast<std::int8_t*>(workspace->alloc_bytes(i8_bytes, 256).data);
        auto* x_scale = static_cast<float*>(workspace->alloc_bytes(sc_bytes, 256).data);
        float* partial = nullptr;
        if (split_k > 1) {
            const std::size_t part_bytes =
                align_up_size(static_cast<std::size_t>(split_k) * static_cast<std::size_t>(t) *
                                  static_cast<std::size_t>(n_pad16) * sizeof(float),
                              256);
            partial = static_cast<float*>(workspace->alloc_bytes(part_bytes, 256).data);
        }

        if constexpr (FusedSwiGLU) {
            launch_fused_swiglu_quant_x_to_i8_tokmajor<64>(q, x_ptr, x_i8, x_scale, k, k_stride, t,
                                                           t_scale_stride);
        } else {
            launch_quant_x_bf16_to_i8_tokmajor<64>(q, x_ptr, x_i8, x_scale, k, k_stride, t,
                                                   t_scale_stride);
        }
        launch_q4_g64_w4a8_esimd_small_t(q, w_codes, w_scales, x_i8, x_scale, partial, out_ptr, n,
                                         n_pad16, k, padded_k, k_stride, t, t_scale_stride,
                                         split_k);
        if (split_k > 1) {
            launch_split_k_reduce_f32_to_bf16(q, partial, out_ptr, n, n_pad16, t, split_k);
        }
        return;
    }

    if (esimd_ok) {
        const int k_stride = small_t_k_stride(k);
        const int ts       = padded_t_stride(t);
        const std::size_t i8_bytes =
            align_up_size(static_cast<std::size_t>(t) * static_cast<std::size_t>(k_stride), 256);
        const std::size_t sc_bytes = align_up_size(
            static_cast<std::size_t>(logical_groups) * static_cast<std::size_t>(ts) * sizeof(float),
            256);
        auto* x_i8    = static_cast<std::int8_t*>(workspace->alloc_bytes(i8_bytes, 256).data);
        auto* x_scale = static_cast<float*>(workspace->alloc_bytes(sc_bytes, 256).data);
        if constexpr (FusedSwiGLU) {
            launch_fused_swiglu_quant_x_to_i8_tokmajor<64>(q, x_ptr, x_i8, x_scale, k, k_stride, t,
                                                           ts);
        } else {
            launch_quant_x_bf16_to_i8_tokmajor<64>(q, x_ptr, x_i8, x_scale, k, k_stride, t, ts);
        }
        launch_q4_g64_w4a8_esimd_dispatch(q, w_codes, w_scales, x_i8, x_scale, out_ptr, n, k,
                                          padded_k, k_stride, t, ts, split_k);
        return;
    }

    const int ts = padded_t_stride(t);
    const std::size_t i8_bytes =
        align_up_size(static_cast<std::size_t>(k_pad64) * static_cast<std::size_t>(ts), 256);
    const std::size_t sc_bytes = align_up_size(
        static_cast<std::size_t>(logical_groups) * static_cast<std::size_t>(ts) * sizeof(float),
        256);
    auto* x_i8    = static_cast<std::int8_t*>(workspace->alloc_bytes(i8_bytes, 256).data);
    auto* x_scale = static_cast<float*>(workspace->alloc_bytes(sc_bytes, 256).data);

    if constexpr (FusedSwiGLU) {
        launch_fused_swiglu_quant_x_to_i8<64>(q, x_ptr, x_i8, x_scale, k, t, ts);
    } else {
        launch_quant_x_bf16_to_i8<64>(q, x_ptr, x_i8, x_scale, k, t, ts);
    }

    if (t <= 16) {
        launch_q4_g64_w4a8_sycl<64, 16, 8, 1>(q, w_codes, w_scales, x_i8, x_scale, out_ptr, n, k,
                                              padded_k, t, ts, split_k);
    } else {
        launch_q4_g64_w4a8_sycl<64, 64, 4, 4>(q, w_codes, w_scales, x_i8, x_scale, out_ptr, n, k,
                                              padded_k, t, ts, split_k);
    }
}

void run_q4_chunk(sycl::queue& q, const std::uint8_t* w_codes, const sycl::half* w_scales,
                  const std::uint16_t* x_ptr, std::uint16_t* out_ptr, int n, int k, int padded_k,
                  int t, LinearPolicy policy, MemoryArena* workspace) {
    if (t <= 4) {
        if (t == 1) {
            launch_q4_g64_alu_gemv<1>(q, w_codes, w_scales, x_ptr, out_ptr, n, k, padded_k, t);
        } else if (t == 2) {
            launch_q4_g64_alu_gemv<2>(q, w_codes, w_scales, x_ptr, out_ptr, n, k, padded_k, t);
        } else {
            launch_q4_g64_alu_gemv<4>(q, w_codes, w_scales, x_ptr, out_ptr, n, k, padded_k, t);
        }
        return;
    }

    if (allows_a8(policy)) {
        run_q4_a8_chunk<false>(q, w_codes, w_scales, x_ptr, out_ptr, n, k, padded_k, t, workspace);
        return;
    }

    const int logical_groups = (k + 63) / 64;
    const int k_pad64        = logical_groups * 64;
    const int ts             = padded_t_stride(t);

    // A16Only (T >= 5)
    if (workspace != nullptr) {
        auto scope = workspace->scope();
        const std::size_t xrm_bytes = align_up_size(
            static_cast<std::size_t>(k_pad64) * static_cast<std::size_t>(ts) * sizeof(bf16), 256);
        auto* x_rm = static_cast<bf16*>(workspace->alloc_bytes(xrm_bytes, 256).data);
        launch_transpose_x_bf16(q, x_ptr, x_rm, k, k_pad64, t, ts);
        launch_q4_g64_w4a16_xmx_dispatch(q, w_codes, w_scales, x_rm, out_ptr, n, k, padded_k, t,
                                         ts);
        return;
    }

    // 4-arg convenience overload (A16Only, zero workspace): SLM-staged B + A.
    launch_q4_g64_w4a16_slm_dispatch(q, w_codes, w_scales, x_ptr, out_ptr, n, k, padded_k, t);
}

} // namespace

std::size_t q4_g64_workspace_bytes(int n, int k, LinearPolicy policy, int min_tokens,
                                   int max_tokens) {
    if (n <= 0 || k <= 0 || min_tokens <= 0 || max_tokens < min_tokens ||
        !valid_linear_policy(policy)) {
        throw std::invalid_argument("Q4_G64_FP16 linear workspace: invalid arguments");
    }
    if (max_tokens <= 4) return 0;
    const int logical_groups = (k + 63) / 64;
    const int k_pad64        = logical_groups * 64;
    if (allows_a8(policy)) {
        std::size_t peak = 0;
        if ((min_tokens <= 16 || max_tokens > kMaxScratchTokens) && max_tokens >= 5) {
            const int t_sk     = std::min(max_tokens, 16);
            const int split_k  = select_esimd_split_k(n, k, 64);
            const int k_stride = small_t_k_stride(k);
            const int t_sc     = small_t_scale_stride(t_sk);
            const int n_pad16  = align_up_int(n, 16);
            std::size_t esimd_small =
                align_up_size(static_cast<std::size_t>(t_sk) * static_cast<std::size_t>(k_stride),
                              256) +
                align_up_size(static_cast<std::size_t>(logical_groups) *
                                  static_cast<std::size_t>(t_sc) * sizeof(float),
                              256) +
                256;
            if (split_k > 1) {
                esimd_small += align_up_size(static_cast<std::size_t>(split_k) *
                                                 static_cast<std::size_t>(t_sk) *
                                                 static_cast<std::size_t>(n_pad16) * sizeof(float),
                                             256);
            }
            const std::size_t sycl_small =
                align_up_size(static_cast<std::size_t>(k_pad64) * 64u, 256) +
                align_up_size(static_cast<std::size_t>(logical_groups) * 64u * sizeof(float), 256) +
                256;
            peak = std::max(esimd_small, sycl_small);
        }
        if (max_tokens > 16) {
            const int capped_t = std::min(max_tokens, kMaxScratchTokens);
            const int ts       = padded_t_stride(capped_t);
            const std::size_t req_large =
                align_up_size(static_cast<std::size_t>(k_pad64) * static_cast<std::size_t>(ts),
                              256) +
                align_up_size(static_cast<std::size_t>(logical_groups) *
                                  static_cast<std::size_t>(ts) * sizeof(float),
                              256) +
                256;
            peak = std::max(peak, req_large);
        }
        return peak;
    }
    const int capped_t = std::min(max_tokens, kMaxScratchTokens);
    const int ts       = padded_t_stride(capped_t);
    return align_up_size(
               static_cast<std::size_t>(k_pad64) * static_cast<std::size_t>(ts) * sizeof(bf16), 256) +
           256;
}

bool q4_g64_supports_esimd_prequantized(const Weight& w, int t) noexcept {
    return w.qtype == QType::Q4_G64_FP16 && w.layout == QuantLayout::RowSplit &&
           w.scale_dtype == DType::FP16 && w.group == 64 && w.group_size == 64 && w.ndim == 2 &&
           w.n > 0 && w.k > 0 && w.shape[0] == w.n && w.shape[1] == w.k &&
           w.padded_shape[0] == w.n && w.padded_shape[1] >= w.k &&
           (w.padded_shape[1] % 128) == 0 && w.payload != nullptr && w.qdata != nullptr &&
           w.scales != nullptr && ((reinterpret_cast<std::uintptr_t>(w.qdata) & 63u) == 0u) &&
           ((reinterpret_cast<std::uintptr_t>(w.scales) & 3u) == 0u) && t >= 5 &&
           t <= kMaxScratchTokens;
}

void q4_g64_dispatch_prequantized(sycl::queue& q, const Weight& w, const std::int8_t* x_i8,
                                  const float* x_scale, std::uint16_t* out, int k_stride, int t,
                                  int t_scale_stride, MemoryArena& /*workspace*/) {
    if (!q4_g64_supports_esimd_prequantized(w, t) || x_i8 == nullptr || x_scale == nullptr ||
        out == nullptr) {
        throw std::invalid_argument("Q4_G64_FP16 prequantized linear: unsupported operands");
    }
    const auto* w_codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* w_scales = static_cast<const sycl::half*>(w.scales);
    const int n          = w.n;
    const int k          = w.k;
    const int padded_k   = w.padded_shape[1];
    if (t <= 16) {
        launch_q4_g64_w4a8_esimd_small_t(q, w_codes, w_scales, x_i8, x_scale, nullptr, out, n,
                                         align_up_int(n, 16), k, padded_k, k_stride, t,
                                         t_scale_stride, 1);
    } else {
        launch_q4_g64_w4a8_esimd_dispatch(q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k,
                                          k_stride, t, t_scale_stride, 1);
    }
}

void q4_g64_dispatch_gate_up_swiglu_down_prequantized(sycl::queue& q, const Weight& w_gate_up,
                                                      const Weight& w_down, const std::int8_t* x_i8,
                                                      const float* x_scale, std::uint16_t* out,
                                                      int k_stride, int t, int t_scale_stride,
                                                      MemoryArena& workspace) {
    if (w_gate_up.n != 2 * w_down.k || !q4_g64_supports_esimd_prequantized(w_gate_up, t) ||
        !q4_g64_supports_esimd_prequantized(w_down, t) || x_i8 == nullptr || x_scale == nullptr ||
        out == nullptr) {
        throw std::invalid_argument(
            "Q4_G64_FP16 gate_up_swiglu_down_prequantized: unsupported operands");
    }
    auto scope                 = workspace.scope();
    const int down_k           = w_down.k;
    const int down_groups      = (down_k + 63) / 64;
    const int down_k_stride    = small_t_k_stride(down_k);
    const int down_t_sc        = (t <= 16) ? small_t_scale_stride(t) : padded_t_stride(t);
    const std::size_t gu_bytes = align_up_size(
        static_cast<std::size_t>(w_gate_up.n) * static_cast<std::size_t>(t) * sizeof(std::uint16_t),
        256);
    const std::size_t i8_bytes =
        align_up_size(static_cast<std::size_t>(t) * static_cast<std::size_t>(down_k_stride), 256);
    const std::size_t sc_bytes = align_up_size(
        static_cast<std::size_t>(down_groups) * static_cast<std::size_t>(down_t_sc) * sizeof(float),
        256);
    auto* gu_buf   = static_cast<std::uint16_t*>(workspace.alloc_bytes(gu_bytes, 256).data);
    auto* act_i8   = static_cast<std::int8_t*>(workspace.alloc_bytes(i8_bytes, 256).data);
    auto* act_sc   = static_cast<float*>(workspace.alloc_bytes(sc_bytes, 256).data);
    q4_g64_dispatch_prequantized(q, w_gate_up, x_i8, x_scale, gu_buf, k_stride, t, t_scale_stride,
                                 workspace);
    launch_fused_swiglu_quant_x_to_i8_tokmajor<64>(q, gu_buf, act_i8, act_sc, down_k, down_k_stride,
                                                   t, down_t_sc);
    q4_g64_dispatch_prequantized(q, w_down, act_i8, act_sc, out, down_k_stride, t, down_t_sc,
                                 workspace);
}

void q4_g64_dispatch_gate_up_swiglu_down(const Tensor& x, const Weight& w_gate_up,
                                         const Weight& w_down, Tensor& out, MemoryArena& workspace,
                                         CudaExecutionView execution) {
    if (w_gate_up.n != 2 * w_down.k) {
        throw std::invalid_argument("Q4_G64_FP16 gate_up_swiglu_down: mismatched MLP dimensions");
    }
    validate_q4_g64_weight_core(w_down, out, "Q4_G64_FP16 gate_up_swiglu_down");
    sycl::queue& q              = sycl_detail::queue_from(execution);
    const auto* x_base          = static_cast<const std::uint16_t*>(x.data);
    auto* out_base              = static_cast<std::uint16_t*>(out.data);
    const int total_t           = x.ne[1];
    const int k_in              = w_gate_up.k;
    const int n_out             = w_down.n;
    const int in_groups         = (k_in + 63) / 64;
    const int in_k_stride       = small_t_k_stride(k_in);
    constexpr int kMaxMlpChunk  = 256;

    for (int col = 0; col < total_t;) {
        const int chunk     = next_token_chunk(total_t - col, kMaxMlpChunk);
        const auto* x_chunk = x_base + static_cast<std::size_t>(col) * static_cast<std::size_t>(k_in);
        auto* out_chunk = out_base + static_cast<std::size_t>(col) * static_cast<std::size_t>(n_out);
        if (q4_g64_supports_esimd_prequantized(w_gate_up, chunk) &&
            q4_g64_supports_esimd_prequantized(w_down, chunk)) {
            auto scope           = workspace.scope();
            const int in_t_sc    = (chunk <= 16) ? small_t_scale_stride(chunk) : padded_t_stride(chunk);
            const std::size_t i8_bytes = align_up_size(
                static_cast<std::size_t>(chunk) * static_cast<std::size_t>(in_k_stride), 256);
            const std::size_t sc_bytes = align_up_size(
                static_cast<std::size_t>(in_groups) * static_cast<std::size_t>(in_t_sc) *
                    sizeof(float),
                256);
            auto* x_i8 = static_cast<std::int8_t*>(workspace.alloc_bytes(i8_bytes, 256).data);
            auto* x_sc = static_cast<float*>(workspace.alloc_bytes(sc_bytes, 256).data);
            launch_quant_x_bf16_to_i8_tokmajor<64>(q, x_chunk, x_i8, x_sc, k_in, in_k_stride, chunk,
                                                   in_t_sc);
            q4_g64_dispatch_gate_up_swiglu_down_prequantized(q, w_gate_up, w_down, x_i8, x_sc,
                                                             out_chunk, in_k_stride, chunk, in_t_sc,
                                                             workspace);
        } else {
            auto scope = workspace.scope();
            const std::size_t gu_bytes = align_up_size(
                static_cast<std::size_t>(w_gate_up.n) * static_cast<std::size_t>(chunk) * 2ULL, 256);
            const std::size_t act_bytes = align_up_size(
                static_cast<std::size_t>(w_down.k) * static_cast<std::size_t>(chunk) * 2ULL, 256);
            Tensor gu_t(workspace.alloc_bytes(gu_bytes, 256), DType::BF16, {w_gate_up.n, chunk});
            Tensor act_t(workspace.alloc_bytes(act_bytes, 256), DType::BF16, {w_down.k, chunk});
            Tensor x_t(const_cast<std::uint16_t*>(x_chunk), x.device, DType::BF16, {k_in, chunk});
            Tensor out_t(out_chunk, out.device, DType::BF16, {n_out, chunk});
            q4_g64_dispatch(x_t, w_gate_up, gu_t, LinearPolicy::AllowA8, &workspace, execution);
            ops::packed_swiglu_linear(gu_t, act_t, w_down, out_t, LinearPolicy::AllowA8, workspace,
                                      execution);
        }
        col += chunk;
    }
}

void q4_g64_dispatch_fused_swiglu(const Tensor& gate_up, const Weight& w, Tensor& out,
                                  MemoryArena& workspace, CudaExecutionView execution) {
    validate_q4_g64_weight_core(w, out, "Q4_G64_FP16 packed_swiglu_linear");
    sycl::queue& q       = sycl_detail::queue_from(execution);
    const auto* w_codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* w_scales = static_cast<const sycl::half*>(w.scales);
    const auto* gu_base  = static_cast<const std::uint16_t*>(gate_up.data);
    auto* out_base       = static_cast<std::uint16_t*>(out.data);
    run_q4_a8_chunk<true>(q, w_codes, w_scales, gu_base, out_base, w.n, w.k, w.padded_shape[1],
                          out.ne[1], &workspace);
}

void q4_g64_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                     MemoryArena* workspace, CudaExecutionView execution) {
    validate_q4_g64_weight(w, x, out);
    sycl::queue& q               = sycl_detail::queue_from(execution);
    const auto* w_codes          = static_cast<const std::uint8_t*>(w.qdata);
    const auto* w_scales         = static_cast<const sycl::half*>(w.scales);
    const auto* x_base           = static_cast<const std::uint16_t*>(x.data);
    auto* out_base               = static_cast<std::uint16_t*>(out.data);
    const int n                  = w.n;
    const int k                  = w.k;
    const int padded_k           = w.padded_shape[1];
    const int total_t            = x.ne[1];

    if (total_t <= kMaxScratchTokens) {
        run_q4_chunk(q, w_codes, w_scales, x_base, out_base, n, k, padded_k, total_t, policy,
                     workspace);
        return;
    }
    for (int col = 0; col < total_t;) {
        const int chunk = next_token_chunk(total_t - col, kMaxScratchTokens);
        run_q4_chunk(q, w_codes, w_scales,
                     x_base + static_cast<std::size_t>(col) * static_cast<std::size_t>(k),
                     out_base + static_cast<std::size_t>(col) * static_cast<std::size_t>(n), n, k,
                     padded_k, chunk, policy, workspace);
        col += chunk;
    }
}

} // namespace ninfer::ops::arc_b70_linear
