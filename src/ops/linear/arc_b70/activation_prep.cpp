#include "ops/linear/arc_b70/common.h"

namespace ninfer::ops::arc_b70_linear {
namespace {

struct ArcB70TransposeXColToRowKernel;

template <int GroupSize, bool FusedSwiGLU>
struct ArcB70QuantXToI8TransposedKernel;

template <int GroupSize, bool FusedSwiGLU>
struct ArcB70QuantXToI8TokMajorKernel;

struct ArcB70SplitKReduceF32ToBf16Vec4Kernel;
struct ArcB70SplitKReduceF32ToBf16ScalarKernel;

template <int GroupSize, bool FusedSwiGLU>
inline void load_and_quantize_lane(const sycl::sub_group& sg, const std::uint16_t* src,
                                   std::size_t col_base_k, int k, int k0, bool vec_aligned,
                                   std::int8_t (&q_out)[GroupSize / kSubGroupSize],
                                   float& scale_out) noexcept {
    static constexpr int kElemsPerLane = GroupSize / kSubGroupSize; // 2 (G32) or 4 (G64)
    std::uint16_t raw_bits[kElemsPerLane];

    if constexpr (!FusedSwiGLU) {
        if constexpr (kElemsPerLane == 4) {
            if (vec_aligned && k0 + 4 <= k) {
                const auto v2 = *reinterpret_cast<const sycl::uint2*>(
                    src + col_base_k + static_cast<std::size_t>(k0));
                raw_bits[0] = static_cast<std::uint16_t>(v2.x() & 0xffffu);
                raw_bits[1] = static_cast<std::uint16_t>(v2.x() >> 16);
                raw_bits[2] = static_cast<std::uint16_t>(v2.y() & 0xffffu);
                raw_bits[3] = static_cast<std::uint16_t>(v2.y() >> 16);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int kk = k0 + i;
                    raw_bits[i]  = (kk < k) ? src[col_base_k + static_cast<std::size_t>(kk)] : 0u;
                }
            }
        } else {
            if (vec_aligned && k0 + 2 <= k) {
                const std::uint32_t v1 = *reinterpret_cast<const std::uint32_t*>(
                    src + col_base_k + static_cast<std::size_t>(k0));
                raw_bits[0] = static_cast<std::uint16_t>(v1 & 0xffffu);
                raw_bits[1] = static_cast<std::uint16_t>(v1 >> 16);
            } else {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int kk = k0 + i;
                    raw_bits[i]  = (kk < k) ? src[col_base_k + static_cast<std::size_t>(kk)] : 0u;
                }
            }
        }
    } else {
        // Fused packed_swiglu: src is gate_up [2*k, t], gate at col*2*k + kk, up at + k.
        const std::size_t gu_base = col_base_k * 2u;
        const std::size_t k_sz    = static_cast<std::size_t>(k);
        if constexpr (kElemsPerLane == 4) {
            if (vec_aligned && k0 + 4 <= k) {
                const auto g2 = *reinterpret_cast<const sycl::uint2*>(
                    src + gu_base + static_cast<std::size_t>(k0));
                const auto u2 = *reinterpret_cast<const sycl::uint2*>(
                    src + gu_base + k_sz + static_cast<std::size_t>(k0));
                raw_bits[0] = eval_swiglu_bf16_bits(static_cast<std::uint16_t>(g2.x() & 0xffffu),
                                                    static_cast<std::uint16_t>(u2.x() & 0xffffu));
                raw_bits[1] = eval_swiglu_bf16_bits(static_cast<std::uint16_t>(g2.x() >> 16),
                                                    static_cast<std::uint16_t>(u2.x() >> 16));
                raw_bits[2] = eval_swiglu_bf16_bits(static_cast<std::uint16_t>(g2.y() & 0xffffu),
                                                    static_cast<std::uint16_t>(u2.y() & 0xffffu));
                raw_bits[3] = eval_swiglu_bf16_bits(static_cast<std::uint16_t>(g2.y() >> 16),
                                                    static_cast<std::uint16_t>(u2.y() >> 16));
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int kk = k0 + i;
                    if (kk < k) {
                        raw_bits[i] = eval_swiglu_bf16_bits(
                            src[gu_base + static_cast<std::size_t>(kk)],
                            src[gu_base + k_sz + static_cast<std::size_t>(kk)]);
                    } else {
                        raw_bits[i] = 0u;
                    }
                }
            }
        } else {
            if (vec_aligned && k0 + 2 <= k) {
                const std::uint32_t g1 = *reinterpret_cast<const std::uint32_t*>(
                    src + gu_base + static_cast<std::size_t>(k0));
                const std::uint32_t u1 = *reinterpret_cast<const std::uint32_t*>(
                    src + gu_base + k_sz + static_cast<std::size_t>(k0));
                raw_bits[0] = eval_swiglu_bf16_bits(static_cast<std::uint16_t>(g1 & 0xffffu),
                                                    static_cast<std::uint16_t>(u1 & 0xffffu));
                raw_bits[1] = eval_swiglu_bf16_bits(static_cast<std::uint16_t>(g1 >> 16),
                                                    static_cast<std::uint16_t>(u1 >> 16));
            } else {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int kk = k0 + i;
                    if (kk < k) {
                        raw_bits[i] = eval_swiglu_bf16_bits(
                            src[gu_base + static_cast<std::size_t>(kk)],
                            src[gu_base + k_sz + static_cast<std::size_t>(kk)]);
                    } else {
                        raw_bits[i] = 0u;
                    }
                }
            }
        }
    }

    float vals[kElemsPerLane];
    float local_max = 0.0f;
    bool has_nan    = false;
    bool has_inf    = false;
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        const std::uint16_t w = raw_bits[i];
        const bool is_nonfin  = (w & 0x7f80u) == 0x7f80u;
        const bool is_nan_w   = is_nonfin && ((w & 0x007fu) != 0u);
        const bool is_inf_w   = is_nonfin && ((w & 0x007fu) == 0u);
        const float v         = bf16_bits_to_f32(w);
        vals[i]               = v;
        has_nan               = has_nan || is_nan_w;
        has_inf               = has_inf || is_inf_w;
        local_max             = sycl::fmax(local_max, is_nonfin ? 0.0f : sycl::fabs(v));
    }

    const bool any_nan = sycl::any_of_group(sg, has_nan);
    const bool any_inf = sycl::any_of_group(sg, has_inf);
    if (any_nan || any_inf) {
        // Propagate non-finite activations using raw bit checks so downstream XMX products
        // never silently discard NaN/Inf.
#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const std::uint16_t w = raw_bits[i];
            const bool is_nonfin  = (w & 0x7f80u) == 0x7f80u;
            std::int8_t qv        = 0;
            if (is_nonfin && ((w & 0x007fu) != 0u)) {
                qv = 1;
            } else if (is_nonfin) {
                qv = ((w & 0x8000u) != 0u) ? -127 : 127;
            }
            q_out[i] = qv;
        }
        scale_out = any_nan ? bit_cast_f32(0x7fc00000u) : bit_cast_f32(0x7f800000u);
        return;
    }

    const float amax   = sycl::reduce_over_group(sg, local_max, sycl::maximum<float>());
    const float sx     = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_sx = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        const float qf = sycl::clamp(sycl::rint(vals[i] * inv_sx), -127.0f, 127.0f);
        q_out[i]       = static_cast<std::int8_t>(qf);
    }
    scale_out = sx;
}

template <int GroupSize, bool FusedSwiGLU>
void launch_quant_x_transposed_impl(sycl::queue& q, const std::uint16_t* src, std::int8_t* x_i8,
                                    float* x_scale, int k, int t, int t_stride) {
    static_assert(GroupSize == 32 || GroupSize == 64);
    static constexpr int kElemsPerLane = GroupSize / kSubGroupSize; // 2 or 4
    static constexpr int kSgsPerWg     = 16;                        // 16 tokens per WG
    static constexpr int kWgThreads    = kSgsPerWg * kSubGroupSize; // 256
    static constexpr int kSlmRowU32    = 5;                         // 20B pitch (bank-conflict free)
    const int k_groups                 = (k + GroupSize - 1) / GroupSize;
    const int grid_t16                 = (t + 15) / 16;
    const bool vec_aligned =
        ((reinterpret_cast<std::uintptr_t>(src) & 7u) == 0u) &&
        ((k & (kElemsPerLane - 1)) == 0);

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<std::uint32_t, 1> slm_u32(
            sycl::range<1>{static_cast<std::size_t>(GroupSize * kSlmRowU32)}, cgh);
        cgh.parallel_for<ArcB70QuantXToI8TransposedKernel<GroupSize, FusedSwiGLU>>(
            sycl::nd_range<2>{
                sycl::range<2>{static_cast<std::size_t>(k_groups) *
                                   static_cast<std::size_t>(kWgThreads),
                               static_cast<std::size_t>(grid_t16)},
                sycl::range<2>{static_cast<std::size_t>(kWgThreads), std::size_t{1}}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                auto wg          = it.get_group();
                auto sg          = it.get_sub_group();
                const int tid    = static_cast<int>(it.get_local_id(0));
                const int sg_id  = tid >> 4;
                const int lane   = tid & 15;
                const int g      = static_cast<int>(it.get_group(0));
                const int t0     = static_cast<int>(it.get_group(1)) * 16;
                const int col    = t0 + sg_id;
                const int k0     = g * GroupSize + lane * kElemsPerLane;

                auto* slm_bytes = reinterpret_cast<std::int8_t*>(
                    slm_u32.template get_multi_ptr<sycl::access::decorated::no>().get());

                if (col < t) {
                    std::int8_t qv[kElemsPerLane];
                    float sx = 0.0f;
                    load_and_quantize_lane<GroupSize, FusedSwiGLU>(
                        sg, src, static_cast<std::size_t>(col) * static_cast<std::size_t>(k), k, k0,
                        vec_aligned, qv, sx);
#pragma unroll
                    for (int i = 0; i < kElemsPerLane; ++i) {
                        slm_bytes[(lane * kElemsPerLane + i) * (kSlmRowU32 * 4) + sg_id] = qv[i];
                    }
                    if (lane == 0) {
                        x_scale[static_cast<std::size_t>(g) * static_cast<std::size_t>(t_stride) +
                                static_cast<std::size_t>(col)] = sx;
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < kElemsPerLane; ++i) {
                        slm_bytes[(lane * kElemsPerLane + i) * (kSlmRowU32 * 4) + sg_id] = 0;
                    }
                    if (lane == 0) {
                        x_scale[static_cast<std::size_t>(g) * static_cast<std::size_t>(t_stride) +
                                static_cast<std::size_t>(col)] = 0.0f;
                    }
                }

                sycl::group_barrier(wg);

                // Coalesced 16-byte (uint4) global writes along [t0..t0+15] for every k_local.
                if (tid < GroupSize) {
                    const int row_base = tid * kSlmRowU32;
                    const sycl::uint4 pack(slm_u32[row_base + 0], slm_u32[row_base + 1],
                                           slm_u32[row_base + 2], slm_u32[row_base + 3]);
                    *reinterpret_cast<sycl::uint4*>(
                        x_i8 +
                        static_cast<std::size_t>(g * GroupSize + tid) *
                            static_cast<std::size_t>(t_stride) +
                        static_cast<std::size_t>(t0)) = pack;
                }
            });
    });
}

template <int GroupSize, bool FusedSwiGLU>
void launch_quant_x_tokmajor_impl(sycl::queue& q, const std::uint16_t* src, std::int8_t* x_i8,
                                  float* x_scale, int k, int k_stride, int t, int t_scale_stride) {
    static_assert(GroupSize == 32 || GroupSize == 64);
    static constexpr int kElemsPerLane = GroupSize / kSubGroupSize; // 2 or 4
    static constexpr int kSgsPerWg     = 8;
    static constexpr int kWgThreads    = kSgsPerWg * kSubGroupSize; // 128
    const int k_groups                 = (k + GroupSize - 1) / GroupSize;
    const std::size_t total_sgs =
        static_cast<std::size_t>(t) * static_cast<std::size_t>(k_groups);
    const std::size_t num_wgs =
        (total_sgs + static_cast<std::size_t>(kSgsPerWg - 1)) / static_cast<std::size_t>(kSgsPerWg);
    const bool vec_aligned =
        ((reinterpret_cast<std::uintptr_t>(src) & 7u) == 0u) &&
        ((k & (kElemsPerLane - 1)) == 0);

    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ArcB70QuantXToI8TokMajorKernel<GroupSize, FusedSwiGLU>>(
            sycl::nd_range<1>{num_wgs * static_cast<std::size_t>(kWgThreads),
                              static_cast<std::size_t>(kWgThreads)},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg            = it.get_sub_group();
                const int tid      = static_cast<int>(it.get_local_linear_id());
                const int sg_local = tid >> 4;
                const int lane     = tid & 15;
                const std::size_t sg_global =
                    it.get_group_linear_id() * static_cast<std::size_t>(kSgsPerWg) +
                    static_cast<std::size_t>(sg_local);
                if (sg_global >= total_sgs) return;

                const int col = static_cast<int>(sg_global % static_cast<std::size_t>(t));
                const int g   = static_cast<int>(sg_global / static_cast<std::size_t>(t));
                const int k0  = g * GroupSize + lane * kElemsPerLane;

                std::int8_t qv[kElemsPerLane];
                float sx = 0.0f;
                load_and_quantize_lane<GroupSize, FusedSwiGLU>(
                    sg, src, static_cast<std::size_t>(col) * static_cast<std::size_t>(k), k, k0,
                    vec_aligned, qv, sx);

                const std::size_t dst_off =
                    static_cast<std::size_t>(col) * static_cast<std::size_t>(k_stride) +
                    static_cast<std::size_t>(k0);
                if constexpr (kElemsPerLane == 4) {
                    const std::uint32_t packed =
                        static_cast<std::uint32_t>(static_cast<std::uint8_t>(qv[0])) |
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(qv[1])) << 8) |
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(qv[2])) << 16) |
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(qv[3])) << 24);
                    *reinterpret_cast<std::uint32_t*>(x_i8 + dst_off) = packed;
                } else {
                    const std::uint16_t packed = static_cast<std::uint16_t>(
                        static_cast<std::uint32_t>(static_cast<std::uint8_t>(qv[0])) |
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(qv[1])) << 8));
                    *reinterpret_cast<std::uint16_t*>(x_i8 + dst_off) = packed;
                    // Zero trailing 32B pad when k_groups is odd so k_stride stays clean.
                    if (g + 1 == k_groups && k_stride > k_groups * 32) {
                        *reinterpret_cast<std::uint16_t*>(x_i8 + dst_off + 32) = 0u;
                    }
                }

                if (lane == 0) {
                    x_scale[static_cast<std::size_t>(g) *
                                static_cast<std::size_t>(t_scale_stride) +
                            static_cast<std::size_t>(col)] = sx;
                }
                if (col == 0) {
                    // Zero inactive scale slots [t..t_scale_stride) so stale arena NaN cannot
                    // contaminate padded DPAS rows (works for both small-T and prefill T >= 17).
                    for (int p = t + lane; p < t_scale_stride; p += kSubGroupSize) {
                        x_scale[static_cast<std::size_t>(g) *
                                    static_cast<std::size_t>(t_scale_stride) +
                                static_cast<std::size_t>(p)] = 0.0f;
                    }
                }
            });
    });
}

} // namespace

void launch_transpose_x_bf16(sycl::queue& q, const std::uint16_t* x_col, bf16* x_row, int k,
                             int k_pad, int t, int t_stride) {
    static constexpr std::size_t kWg = 256;
    const std::size_t total =
        static_cast<std::size_t>(k_pad) * static_cast<std::size_t>(t_stride);
    const std::size_t grid = ((total + kWg - 1) / kWg) * kWg;
    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ArcB70TransposeXColToRowKernel>(
            sycl::nd_range<1>{grid, kWg}, [=](sycl::nd_item<1> it) {
                const std::size_t idx = it.get_global_linear_id();
                if (idx >= total) return;
                const int kk  = static_cast<int>(idx / static_cast<std::size_t>(t_stride));
                const int col = static_cast<int>(idx % static_cast<std::size_t>(t_stride));
                if (col < t && kk < k) {
                    x_row[idx] = bf16_from_bits(
                        x_col[static_cast<std::size_t>(col) * static_cast<std::size_t>(k) +
                              static_cast<std::size_t>(kk)]);
                } else {
                    x_row[idx] = bf16_from_bits(0u);
                }
            });
    });
}

template <int GroupSize>
void launch_quant_x_bf16_to_i8(sycl::queue& q, const std::uint16_t* x_col, std::int8_t* x_i8,
                               float* x_scale, int k, int t, int t_stride) {
    launch_quant_x_transposed_impl<GroupSize, false>(q, x_col, x_i8, x_scale, k, t, t_stride);
}

template <int GroupSize>
void launch_quant_x_bf16_to_i8_tokmajor(sycl::queue& q, const std::uint16_t* x_col,
                                        std::int8_t* x_i8, float* x_scale, int k, int k_stride,
                                        int t, int t_scale_stride) {
    launch_quant_x_tokmajor_impl<GroupSize, false>(q, x_col, x_i8, x_scale, k, k_stride, t,
                                                   t_scale_stride);
}

template <int GroupSize>
void launch_fused_swiglu_quant_x_to_i8(sycl::queue& q, const std::uint16_t* gate_up,
                                       std::int8_t* x_i8, float* x_scale, int k, int t,
                                       int t_stride) {
    launch_quant_x_transposed_impl<GroupSize, true>(q, gate_up, x_i8, x_scale, k, t, t_stride);
}

template <int GroupSize>
void launch_fused_swiglu_quant_x_to_i8_tokmajor(sycl::queue& q, const std::uint16_t* gate_up,
                                                std::int8_t* x_i8, float* x_scale, int k,
                                                int k_stride, int t, int t_scale_stride) {
    launch_quant_x_tokmajor_impl<GroupSize, true>(q, gate_up, x_i8, x_scale, k, k_stride, t,
                                                  t_scale_stride);
}

void launch_split_k_reduce_f32_to_bf16(sycl::queue& q, const float* partial, std::uint16_t* out,
                                       int n, int n_pad16, int t, int split_k) {
    static constexpr std::size_t kWg = 128;
    const std::size_t slice_stride =
        static_cast<std::size_t>(t) * static_cast<std::size_t>(n_pad16);

    if ((n & 3) == 0) {
        const int n4            = n >> 2;
        const std::size_t total = static_cast<std::size_t>(n4) * static_cast<std::size_t>(t);
        const std::size_t grid  = ((total + kWg - 1) / kWg) * kWg;
        q.submit([&](sycl::handler& cgh) {
            cgh.parallel_for<ArcB70SplitKReduceF32ToBf16Vec4Kernel>(
                sycl::nd_range<1>{grid, kWg},
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t idx = it.get_global_linear_id();
                    if (idx >= total) return;
                    const int tok = static_cast<int>(idx / static_cast<std::size_t>(n4));
                    const int r4  = static_cast<int>(idx % static_cast<std::size_t>(n4));
                    const int r0  = r4 << 2;
                    const std::size_t base_off =
                        static_cast<std::size_t>(tok) * static_cast<std::size_t>(n_pad16) +
                        static_cast<std::size_t>(r0);

                    sycl::float4 sum =
                        *reinterpret_cast<const sycl::float4*>(partial + base_off);
                    for (int s = 1; s < split_k; ++s) {
                        const sycl::float4 p = *reinterpret_cast<const sycl::float4*>(
                            partial + static_cast<std::size_t>(s) * slice_stride + base_off);
                        sum += p;
                    }

                    const sycl::uint2 packed(pack_rne_bf16x2(sum.x(), sum.y()),
                                             pack_rne_bf16x2(sum.z(), sum.w()));
                    *reinterpret_cast<sycl::uint2*>(
                        out + static_cast<std::size_t>(tok) * static_cast<std::size_t>(n) +
                        static_cast<std::size_t>(r0)) = packed;
                });
        });
        return;
    }

    const std::size_t total = static_cast<std::size_t>(n) * static_cast<std::size_t>(t);
    const std::size_t grid  = ((total + kWg - 1) / kWg) * kWg;
    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ArcB70SplitKReduceF32ToBf16ScalarKernel>(
            sycl::nd_range<1>{grid, kWg},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t idx = it.get_global_linear_id();
                if (idx >= total) return;
                const int tok = static_cast<int>(idx / static_cast<std::size_t>(n));
                const int row = static_cast<int>(idx % static_cast<std::size_t>(n));
                const std::size_t base_off =
                    static_cast<std::size_t>(tok) * static_cast<std::size_t>(n_pad16) +
                    static_cast<std::size_t>(row);
                float sum = partial[base_off];
                for (int s = 1; s < split_k; ++s) {
                    sum += partial[static_cast<std::size_t>(s) * slice_stride + base_off];
                }
                out[idx] = f32_to_bf16_bits(sum);
            });
    });
}

template void launch_quant_x_bf16_to_i8<32>(sycl::queue&, const std::uint16_t*, std::int8_t*,
                                            float*, int, int, int);
template void launch_quant_x_bf16_to_i8<64>(sycl::queue&, const std::uint16_t*, std::int8_t*,
                                            float*, int, int, int);
template void launch_quant_x_bf16_to_i8_tokmajor<32>(sycl::queue&, const std::uint16_t*,
                                                     std::int8_t*, float*, int, int, int, int);
template void launch_quant_x_bf16_to_i8_tokmajor<64>(sycl::queue&, const std::uint16_t*,
                                                     std::int8_t*, float*, int, int, int, int);
template void launch_fused_swiglu_quant_x_to_i8<32>(sycl::queue&, const std::uint16_t*,
                                                    std::int8_t*, float*, int, int, int);
template void launch_fused_swiglu_quant_x_to_i8<64>(sycl::queue&, const std::uint16_t*,
                                                    std::int8_t*, float*, int, int, int);
template void launch_fused_swiglu_quant_x_to_i8_tokmajor<32>(sycl::queue&, const std::uint16_t*,
                                                             std::int8_t*, float*, int, int, int,
                                                             int);
template void launch_fused_swiglu_quant_x_to_i8_tokmajor<64>(sycl::queue&, const std::uint16_t*,
                                                             std::int8_t*, float*, int, int, int,
                                                             int);

} // namespace ninfer::ops::arc_b70_linear
