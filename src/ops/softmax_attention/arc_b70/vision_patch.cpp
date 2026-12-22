#include "ninfer/ops/vision_patch.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

using Bf16 = sycl::ext::oneapi::bfloat16;

inline float bf16_to_f32(std::uint16_t bits) noexcept {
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

inline float round_bf16(float value) noexcept { return bf16_to_f32(f32_to_bf16_bits(value)); }

inline void rotate_pair(const std::uint16_t* packed, const std::uint16_t* bias, std::uint16_t* out,
                        int i, float c, float s) noexcept {
    const float x = round_bf16(bf16_to_f32(packed[i]) + bf16_to_f32(bias[i]));
    const float y = round_bf16(bf16_to_f32(packed[i + 48]) + bf16_to_f32(bias[i + 48]));
    out[i]        = f32_to_bf16_bits(x * c - y * s);
    out[i + 48]   = f32_to_bf16_bits(x * s + y * c);
}

struct Check {
    const char* op;
    Device device;

    common::operand::Range operator()(const Tensor& t, std::initializer_list<int> shape,
                                      const char* name, DType type = DType::BF16) const {
        common::operand::tensor(t, type, shape, 16, op, name, device);
        return common::operand::range(t, op);
    }
};

struct VisionQkvBiasRopeKernel {};
struct VisionPixelShuffleKernel {};

} // namespace

void vision_qkv_bias_rope(const Tensor& packed, const Tensor& qb, const Tensor& kb,
                          const Tensor& vb, const Tensor& positions, Tensor& q, Tensor& k,
                          Tensor& v, CudaExecutionView execution) {
    const int n = packed.ne[1];
    const Check check{"vision_qkv_bias_rope", execution.device()};
    const std::array ranges{check(packed, {4608, n}, "packed"),
                            check(qb, {1536}, "query bias"),
                            check(kb, {1536}, "key bias"),
                            check(vb, {1536}, "value bias"),
                            check(positions, {2, n}, "positions", DType::I32),
                            check(q, {96, 16, n}, "q"),
                            check(k, {96, 16, n}, "k"),
                            check(v, {96, 16, n}, "v")};
    common::operand::disjoint(ranges, check.op);

    auto& queue              = sycl_detail::queue_from(execution);
    const auto* packed_ptr   = static_cast<const std::uint16_t*>(packed.data);
    const auto* qb_ptr       = static_cast<const std::uint16_t*>(qb.data);
    const auto* kb_ptr       = static_cast<const std::uint16_t*>(kb.data);
    const auto* vb_ptr       = static_cast<const std::uint16_t*>(vb.data);
    const auto* pos_ptr      = static_cast<const sycl::int2*>(positions.data);
    auto* q_ptr              = static_cast<std::uint16_t*>(q.data);
    auto* k_ptr              = static_cast<std::uint16_t*>(k.data);
    auto* v_ptr              = static_cast<std::uint16_t*>(v.data);
    constexpr int kWorkGroup = 192; // 12 SG16s = 4 heads x 48 freq pairs

    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> cos_slm(sycl::range<1>(48), h);
        sycl::local_accessor<float, 1> sin_slm(sycl::range<1>(48), h);

        h.parallel_for<VisionQkvBiasRopeKernel>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(n) * kWorkGroup),
                              sycl::range<1>(kWorkGroup)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t t   = item.get_group(0);
                const int tid         = static_cast<int>(item.get_local_id(0));
                const sycl::int2 pos  = pos_ptr[t];

                if (tid < 48) {
                    const float coord = static_cast<float>(tid < 24 ? pos.x() : pos.y());
                    const float angle =
                        coord * sycl::pow(10000.0f, -static_cast<float>(tid % 24) / 24.0f);
                    float c = 0.0f;
                    const float s = sycl::sincos(angle, &c);
                    sin_slm[tid]  = round_bf16(s);
                    cos_slm[tid]  = round_bf16(c);
                }
                sycl::group_barrier(item.get_group());

                const int f          = tid % 48;
                const float c        = cos_slm[f];
                const float s        = sin_slm[f];
                const auto* src      = packed_ptr + t * 4608;
                auto* q_dst          = q_ptr + t * 1536;
                auto* k_dst          = k_ptr + t * 1536;
                auto* v_dst          = v_ptr + t * 1536;
                const int head_start = tid / 48;
                for (int head = head_start; head < 16; head += 4) {
                    const int i = head * 96 + f;
                    rotate_pair(src, qb_ptr, q_dst, i, c, s);
                    rotate_pair(src + 1536, kb_ptr, k_dst, i, c, s);
                    v_dst[i] = f32_to_bf16_bits(bf16_to_f32(src[3072 + i]) + bf16_to_f32(vb_ptr[i]));
                    v_dst[i + 48] = f32_to_bf16_bits(bf16_to_f32(src[3072 + i + 48]) +
                                                     bf16_to_f32(vb_ptr[i + 48]));
                }
            });
    });
}

void vision_pixel_shuffle(const Tensor& patches, const Tensor& rows, Tensor& output,
                          CudaExecutionView execution) {
    const int f = output.ne[1];
    if (f <= 0 || f > std::numeric_limits<std::int32_t>::max() / 4) {
        throw std::invalid_argument("vision_pixel_shuffle: invalid F");
    }
    const Check check{"vision_pixel_shuffle", execution.device()};
    const std::array ranges{check(patches, {1536, 4 * f}, "patches"),
                            check(rows, {4, f}, "rows", DType::I32),
                            check(output, {6144, f}, "output")};
    common::operand::disjoint(ranges, check.op);

    auto& queue              = sycl_detail::queue_from(execution);
    const auto* patches_ptr  = static_cast<const std::uint16_t*>(patches.data);
    const auto* rows_ptr     = static_cast<const sycl::int4*>(rows.data);
    auto* out_ptr            = static_cast<sycl::ushort4*>(output.data);
    constexpr int kWorkGroup = 256; // 16 SG16s

    queue.submit([&](sycl::handler& h) {
        h.parallel_for<VisionPixelShuffleKernel>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(f) * kWorkGroup),
                              sycl::range<1>(kWorkGroup)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t t  = item.get_group(0);
                const int tid        = static_cast<int>(item.get_local_id(0));
                const sycl::int4 src = rows_ptr[t];
                const std::size_t r0 = static_cast<std::size_t>(src.x()) * 1536ULL;
                const std::size_t r1 = static_cast<std::size_t>(src.y()) * 1536ULL;
                const std::size_t r2 = static_cast<std::size_t>(src.z()) * 1536ULL;
                const std::size_t r3 = static_cast<std::size_t>(src.w()) * 1536ULL;
                const std::size_t o  = t * 1536ULL;
                for (int ch = tid; ch < 1536; ch += kWorkGroup) {
                    out_ptr[o + ch] = sycl::ushort4(patches_ptr[r0 + ch], patches_ptr[r1 + ch],
                                                    patches_ptr[r2 + ch], patches_ptr[r3 + ch]);
                }
            });
    });
}

} // namespace ninfer::ops
