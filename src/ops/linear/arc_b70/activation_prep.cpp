#include "ops/linear/arc_b70/common.h"

namespace ninfer::ops::arc_b70_linear {
namespace {

struct ArcB70TransposeXColToRowKernel;

template <int GroupSize>
struct ArcB70QuantXToI8Kernel;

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
    static_assert(GroupSize == 32 || GroupSize == 64);
    static constexpr int kSgsPerWg     = 8;
    static constexpr int kWgThreads    = kSgsPerWg * kSubGroupSize; // 128
    static constexpr int kElemsPerLane = GroupSize / kSubGroupSize; // 2 or 4
    const int k_groups                 = (k + GroupSize - 1) / GroupSize;
    const std::size_t total_sgs =
        static_cast<std::size_t>(t_stride) * static_cast<std::size_t>(k_groups);
    const std::size_t num_wgs = (total_sgs + static_cast<std::size_t>(kSgsPerWg - 1)) /
                                static_cast<std::size_t>(kSgsPerWg);

    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ArcB70QuantXToI8Kernel<GroupSize>>(
            sycl::nd_range<1>{num_wgs * static_cast<std::size_t>(kWgThreads),
                              static_cast<std::size_t>(kWgThreads)},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg             = it.get_sub_group();
                const int tid       = static_cast<int>(it.get_local_linear_id());
                const int sg_local  = tid >> 4;
                const int lane      = tid & 15;
                const std::size_t sg_global =
                    it.get_group_linear_id() * static_cast<std::size_t>(kSgsPerWg) +
                    static_cast<std::size_t>(sg_local);
                if (sg_global >= total_sgs) return;

                const int col = static_cast<int>(sg_global % static_cast<std::size_t>(t_stride));
                const int g   = static_cast<int>(sg_global / static_cast<std::size_t>(t_stride));
                const int k0  = g * GroupSize + lane * kElemsPerLane;

                if (col >= t) {
#pragma unroll
                    for (int i = 0; i < kElemsPerLane; ++i) {
                        x_i8[static_cast<std::size_t>(k0 + i) * static_cast<std::size_t>(t_stride) +
                             static_cast<std::size_t>(col)] = 0;
                    }
                    if (lane == 0) {
                        x_scale[static_cast<std::size_t>(g) * static_cast<std::size_t>(t_stride) +
                                static_cast<std::size_t>(col)] = 0.0f;
                    }
                    return;
                }

                float vals[kElemsPerLane];
                std::uint16_t raw_bits[kElemsPerLane];
                float local_max   = 0.0f;
                bool has_nan      = false;
                bool has_inf      = false;
                const std::size_t col_base =
                    static_cast<std::size_t>(col) * static_cast<std::size_t>(k);
#pragma unroll
                for (int i = 0; i < kElemsPerLane; ++i) {
                    const int kk         = k0 + i;
                    const std::uint16_t w = (kk < k) ? x_col[col_base + kk] : 0u;
                    raw_bits[i]          = w;
                    const bool is_nonfin = (w & 0x7f80u) == 0x7f80u;
                    const bool is_nan_w  = is_nonfin && ((w & 0x007fu) != 0u);
                    const bool is_inf_w  = is_nonfin && ((w & 0x007fu) == 0u);
                    const float v        = bf16_bits_to_f32(w);
                    vals[i]              = v;
                    has_nan              = has_nan || is_nan_w;
                    has_inf              = has_inf || is_inf_w;
                    local_max            = sycl::fmax(local_max, is_nonfin ? 0.0f : sycl::fabs(v));
                }

                const bool any_nan = sycl::any_of_group(sg, has_nan);
                const bool any_inf = sycl::any_of_group(sg, has_inf);
                if (any_nan || any_inf) {
                    // Propagate non-finite activations using raw bit checks (immune to /fp:fast)
                    // so downstream XMX products never silently discard NaN/Inf.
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
                        x_i8[static_cast<std::size_t>(k0 + i) * static_cast<std::size_t>(t_stride) +
                             static_cast<std::size_t>(col)] = qv;
                    }
                    if (lane == 0) {
                        const float nonfin_scale =
                            any_nan ? bit_cast_f32(0x7fc00000u) : bit_cast_f32(0x7f800000u);
                        x_scale[static_cast<std::size_t>(g) * static_cast<std::size_t>(t_stride) +
                                static_cast<std::size_t>(col)] = nonfin_scale;
                    }
                    return;
                }

                const float amax   = sycl::reduce_over_group(sg, local_max, sycl::maximum<float>());
                const float sx     = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const float inv_sx = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
#pragma unroll
                for (int i = 0; i < kElemsPerLane; ++i) {
                    const float qf = sycl::clamp(sycl::rint(vals[i] * inv_sx), -127.0f, 127.0f);
                    x_i8[static_cast<std::size_t>(k0 + i) * static_cast<std::size_t>(t_stride) +
                         static_cast<std::size_t>(col)] = static_cast<std::int8_t>(qf);
                }
                if (lane == 0) {
                    x_scale[static_cast<std::size_t>(g) * static_cast<std::size_t>(t_stride) +
                            static_cast<std::size_t>(col)] = sx;
                }
            });
    });
}

template void launch_quant_x_bf16_to_i8<32>(sycl::queue&, const std::uint16_t*, std::int8_t*,
                                            float*, int, int, int);
template void launch_quant_x_bf16_to_i8<64>(sycl::queue&, const std::uint16_t*, std::int8_t*,
                                            float*, int, int, int);

} // namespace ninfer::ops::arc_b70_linear
