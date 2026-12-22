#include "ninfer/ops/residual_add_rmsnorm.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/math.h"
#include "ops/normalization/arc_b70/rmsnorm_common.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

namespace nrm = arc_b70::norm;

// Fused post-norm (with BF16 intermediate rounding), residual add, and chained next norm.
// Shares the EXACT same reduction & epilogue helpers from rmsnorm_common.h as ops::rmsnorm(),
// guaranteeing 0-bit exact equality with ops::rmsnorm() + ops::residual_add() + ops::rmsnorm().
template <bool PostUnitOffset, bool NextUnitOffset>
void launch_post_rounded_chained(const Tensor& residual, const Tensor& branch,
                                 const Tensor& post_weight, const Tensor& next_weight,
                                 float post_eps, float next_eps, Tensor& residual_out,
                                 Tensor& normalized_out, std::int32_t d, std::int32_t columns,
                                 bool aligned16, sycl::queue& q) {
    // 1) SG16-per-row vectorized path for D <= 512, D % 8 == 0, 16B aligned (matches rmsnorm!).
    if (aligned16 && (d % 8) == 0 && d <= nrm::kSg16MaxVecWidth) {
        const std::int32_t vecs           = d / 8;
        constexpr std::size_t kWg         = 256;
        constexpr std::int64_t kRowsPerWg = 16;
        const std::size_t groups =
            static_cast<std::size_t>(common::div_up(static_cast<std::int64_t>(columns), kRowsPerWg));
        const auto* res_u4 = static_cast<const sycl::uint4*>(residual.data);
        const auto* br_u4  = static_cast<const sycl::uint4*>(branch.data);
        const auto* pw_u4  = static_cast<const sycl::uint4*>(post_weight.data);
        const auto* nw_u4  = static_cast<const sycl::uint4*>(next_weight.data);
        auto* rout_u4      = static_cast<sycl::uint4*>(residual_out.data);
        auto* nout_u4      = static_cast<sycl::uint4*>(normalized_out.data);

        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg                   = item.get_sub_group();
                const std::uint32_t sg_id = sg.get_group_linear_id();
                const std::uint32_t lane  = sg.get_local_linear_id();
                const std::int64_t row =
                    static_cast<std::int64_t>(item.get_group(0)) * kRowsPerWg + sg_id;
                if (row >= columns) { return; }

                const std::int64_t base = row * vecs;
                const std::int32_t v0   = static_cast<std::int32_t>(lane);
                const std::int32_t v1   = v0 + 16;
                const std::int32_t v2   = v0 + 32;
                const std::int32_t v3   = v0 + 48;
                sycl::uint4 r0{}, r1{}, r2{}, r3{};
                float sum1 = 0.0f;
                if (v0 < vecs) { r0 = br_u4[base + v0]; sum1 = nrm::sum_sq_u4(r0, sum1); }
                if (v1 < vecs) { r1 = br_u4[base + v1]; sum1 = nrm::sum_sq_u4(r1, sum1); }
                if (v2 < vecs) { r2 = br_u4[base + v2]; sum1 = nrm::sum_sq_u4(r2, sum1); }
                if (v3 < vecs) { r3 = br_u4[base + v3]; sum1 = nrm::sum_sq_u4(r3, sum1); }
                const float inv1 = nrm::reduce_sg16_inv_rms(sg, sum1, d, post_eps);

                float sum2 = 0.0f;
                if (v0 < vecs) {
                    const sycl::uint4 n0 = nrm::apply_rmsnorm_u4<PostUnitOffset>(r0, pw_u4[v0], inv1);
                    r0 = nrm::add_bf16x8_bits(res_u4[base + v0], n0);
                    rout_u4[base + v0] = r0;
                    sum2 = nrm::sum_sq_u4(r0, sum2);
                }
                if (v1 < vecs) {
                    const sycl::uint4 n1 = nrm::apply_rmsnorm_u4<PostUnitOffset>(r1, pw_u4[v1], inv1);
                    r1 = nrm::add_bf16x8_bits(res_u4[base + v1], n1);
                    rout_u4[base + v1] = r1;
                    sum2 = nrm::sum_sq_u4(r1, sum2);
                }
                if (v2 < vecs) {
                    const sycl::uint4 n2 = nrm::apply_rmsnorm_u4<PostUnitOffset>(r2, pw_u4[v2], inv1);
                    r2 = nrm::add_bf16x8_bits(res_u4[base + v2], n2);
                    rout_u4[base + v2] = r2;
                    sum2 = nrm::sum_sq_u4(r2, sum2);
                }
                if (v3 < vecs) {
                    const sycl::uint4 n3 = nrm::apply_rmsnorm_u4<PostUnitOffset>(r3, pw_u4[v3], inv1);
                    r3 = nrm::add_bf16x8_bits(res_u4[base + v3], n3);
                    rout_u4[base + v3] = r3;
                    sum2 = nrm::sum_sq_u4(r3, sum2);
                }
                const float inv2 = nrm::reduce_sg16_inv_rms(sg, sum2, d, next_eps);

                if (v0 < vecs) { nout_u4[base + v0] = nrm::apply_rmsnorm_u4<NextUnitOffset>(r0, nw_u4[v0], inv2); }
                if (v1 < vecs) { nout_u4[base + v1] = nrm::apply_rmsnorm_u4<NextUnitOffset>(r1, nw_u4[v1], inv2); }
                if (v2 < vecs) { nout_u4[base + v2] = nrm::apply_rmsnorm_u4<NextUnitOffset>(r2, nw_u4[v2], inv2); }
                if (v3 < vecs) { nout_u4[base + v3] = nrm::apply_rmsnorm_u4<NextUnitOffset>(r3, nw_u4[v3], inv2); }
            });
        return;
    }

    // 2) WG256-per-row vectorized path for D > 512, D % 8 == 0, 16B aligned (Muse Glimmer D=6656!).
    if (aligned16 && (d % 8) == 0) {
        const std::int32_t vecs   = d / 8;
        constexpr std::size_t kWg = 256;
        const auto* res_u4        = static_cast<const sycl::uint4*>(residual.data);
        const auto* br_u4         = static_cast<const sycl::uint4*>(branch.data);
        const auto* pw_u4         = static_cast<const sycl::uint4*>(post_weight.data);
        const auto* nw_u4         = static_cast<const sycl::uint4*>(next_weight.data);
        auto* rout_u4             = static_cast<sycl::uint4*>(residual_out.data);
        auto* nout_u4             = static_cast<sycl::uint4*>(normalized_out.data);

        if (d <= nrm::kRegCacheMaxD) {
            q.submit([&](sycl::handler& h) {
                // Separate 16-float scratch slots per reduction avoid a third barrier.
                sycl::local_accessor<float, 1> smem(sycl::range<1>(32), h);
                h.parallel_for(
                    sycl::nd_range<1>(static_cast<std::size_t>(columns) * kWg, kWg),
                    [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                        const std::int64_t col  = static_cast<std::int64_t>(item.get_group(0));
                        const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                        const std::int64_t base = col * vecs;
                        float* smem_ptr = smem.get_multi_ptr<sycl::access::decorated::no>().get();

                        const std::int32_t v0 = tid;
                        const std::int32_t v1 = tid + 256;
                        const std::int32_t v2 = tid + 512;
                        const std::int32_t v3 = tid + 768;
                        sycl::uint4 r0{}, r1{}, r2{}, r3{};
                        float sum1 = 0.0f;
                        if (v0 < vecs) { r0 = br_u4[base + v0]; sum1 = nrm::sum_sq_u4(r0, sum1); }
                        if (v1 < vecs) { r1 = br_u4[base + v1]; sum1 = nrm::sum_sq_u4(r1, sum1); }
                        if (v2 < vecs) { r2 = br_u4[base + v2]; sum1 = nrm::sum_sq_u4(r2, sum1); }
                        if (v3 < vecs) { r3 = br_u4[base + v3]; sum1 = nrm::sum_sq_u4(r3, sum1); }
                        const float inv1 = nrm::reduce_wg256_inv_rms(item, smem_ptr, sum1, d, post_eps);

                        float sum2 = 0.0f;
                        if (v0 < vecs) {
                            const sycl::uint4 n0 = nrm::apply_rmsnorm_u4<PostUnitOffset>(r0, pw_u4[v0], inv1);
                            r0 = nrm::add_bf16x8_bits(res_u4[base + v0], n0);
                            rout_u4[base + v0] = r0;
                            sum2 = nrm::sum_sq_u4(r0, sum2);
                        }
                        if (v1 < vecs) {
                            const sycl::uint4 n1 = nrm::apply_rmsnorm_u4<PostUnitOffset>(r1, pw_u4[v1], inv1);
                            r1 = nrm::add_bf16x8_bits(res_u4[base + v1], n1);
                            rout_u4[base + v1] = r1;
                            sum2 = nrm::sum_sq_u4(r1, sum2);
                        }
                        if (v2 < vecs) {
                            const sycl::uint4 n2 = nrm::apply_rmsnorm_u4<PostUnitOffset>(r2, pw_u4[v2], inv1);
                            r2 = nrm::add_bf16x8_bits(res_u4[base + v2], n2);
                            rout_u4[base + v2] = r2;
                            sum2 = nrm::sum_sq_u4(r2, sum2);
                        }
                        if (v3 < vecs) {
                            const sycl::uint4 n3 = nrm::apply_rmsnorm_u4<PostUnitOffset>(r3, pw_u4[v3], inv1);
                            r3 = nrm::add_bf16x8_bits(res_u4[base + v3], n3);
                            rout_u4[base + v3] = r3;
                            sum2 = nrm::sum_sq_u4(r3, sum2);
                        }
                        const float inv2 =
                            nrm::reduce_wg256_inv_rms(item, smem_ptr + 16, sum2, d, next_eps);

                        if (v0 < vecs) { nout_u4[base + v0] = nrm::apply_rmsnorm_u4<NextUnitOffset>(r0, nw_u4[v0], inv2); }
                        if (v1 < vecs) { nout_u4[base + v1] = nrm::apply_rmsnorm_u4<NextUnitOffset>(r1, nw_u4[v1], inv2); }
                        if (v2 < vecs) { nout_u4[base + v2] = nrm::apply_rmsnorm_u4<NextUnitOffset>(r2, nw_u4[v2], inv2); }
                        if (v3 < vecs) { nout_u4[base + v3] = nrm::apply_rmsnorm_u4<NextUnitOffset>(r3, nw_u4[v3], inv2); }
                    });
            });
            return;
        }

        // Streaming vectorized path for D > 8192.
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(32), h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<std::size_t>(columns) * kWg, kWg),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::int64_t col  = static_cast<std::int64_t>(item.get_group(0));
                    const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                    const std::int64_t base = col * vecs;
                    float* smem_ptr = smem.get_multi_ptr<sycl::access::decorated::no>().get();

                    float sum1 = 0.0f;
                    for (std::int32_t v = tid; v < vecs; v += 256) {
                        sum1 = nrm::sum_sq_u4(br_u4[base + v], sum1);
                    }
                    const float inv1 = nrm::reduce_wg256_inv_rms(item, smem_ptr, sum1, d, post_eps);

                    float sum2 = 0.0f;
                    for (std::int32_t v = tid; v < vecs; v += 256) {
                        const sycl::uint4 norm1 =
                            nrm::apply_rmsnorm_u4<PostUnitOffset>(br_u4[base + v], pw_u4[v], inv1);
                        const sycl::uint4 r_new = nrm::add_bf16x8_bits(res_u4[base + v], norm1);
                        rout_u4[base + v]       = r_new;
                        sum2                    = nrm::sum_sq_u4(r_new, sum2);
                    }
                    const float inv2 =
                        nrm::reduce_wg256_inv_rms(item, smem_ptr + 16, sum2, d, next_eps);

                    for (std::int32_t v = tid; v < vecs; v += 256) {
                        nout_u4[base + v] =
                            nrm::apply_rmsnorm_u4<NextUnitOffset>(rout_u4[base + v], nw_u4[v], inv2);
                    }
                });
        });
        return;
    }

    // 3) Scalar WG256-per-row fallback (exact parity with scalar rmsnorm!).
    constexpr std::size_t kWg = 256;
    const auto* res_u16       = static_cast<const std::uint16_t*>(residual.data);
    const auto* br_u16        = static_cast<const std::uint16_t*>(branch.data);
    const auto* pw_u16        = static_cast<const std::uint16_t*>(post_weight.data);
    const auto* nw_u16        = static_cast<const std::uint16_t*>(next_weight.data);
    auto* rout_u16            = static_cast<std::uint16_t*>(residual_out.data);
    auto* nout_u16            = static_cast<std::uint16_t*>(normalized_out.data);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(32), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(columns) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t col  = static_cast<std::int64_t>(item.get_group(0));
                const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                const std::int64_t base = col * d;
                float* smem_ptr = smem.get_multi_ptr<sycl::access::decorated::no>().get();

                float sum1 = 0.0f;
                for (std::int32_t i = tid; i < d; i += 256) {
                    const float v = nrm::bf16_bits_to_f32(br_u16[base + i]);
                    sum1          = sycl::fma(v, v, sum1);
                }
                const float inv1 = nrm::reduce_wg256_inv_rms(item, smem_ptr, sum1, d, post_eps);

                float sum2 = 0.0f;
                for (std::int32_t i = tid; i < d; i += 256) {
                    const std::uint16_t norm1 =
                        nrm::apply_rmsnorm_scalar<PostUnitOffset>(br_u16[base + i], pw_u16[i], inv1);
                    const std::uint16_t r_new = nrm::f32_to_bf16_rn_bits(
                        nrm::bf16_bits_to_f32(res_u16[base + i]) + nrm::bf16_bits_to_f32(norm1));
                    rout_u16[base + i] = r_new;
                    const float rf     = nrm::bf16_bits_to_f32(r_new);
                    sum2               = sycl::fma(rf, rf, sum2);
                }
                const float inv2 =
                    nrm::reduce_wg256_inv_rms(item, smem_ptr + 16, sum2, d, next_eps);

                for (std::int32_t i = tid; i < d; i += 256) {
                    nout_u16[base + i] =
                        nrm::apply_rmsnorm_scalar<NextUnitOffset>(rout_u16[base + i], nw_u16[i], inv2);
                }
            });
    });
}

template <bool HasNextNorm>
void launch_post_direct(const Tensor& residual, const Tensor& branch, const Tensor& post_weight,
                        const Tensor* next_weight, float epsilon, float output_scale,
                        Tensor& residual_out, Tensor* normalized_out, std::int32_t d,
                        std::int32_t columns, bool aligned16, sycl::queue& q) {
    if (aligned16 && (d % 8) == 0 && d <= nrm::kSg16MaxVecWidth) {
        const std::int32_t vecs           = d / 8;
        constexpr std::size_t kWg         = 256;
        constexpr std::int64_t kRowsPerWg = 16;
        const std::size_t groups =
            static_cast<std::size_t>(common::div_up(static_cast<std::int64_t>(columns), kRowsPerWg));
        const auto* res_u4 = static_cast<const sycl::uint4*>(residual.data);
        const auto* br_u4  = static_cast<const sycl::uint4*>(branch.data);
        const auto* pw_u4  = static_cast<const sycl::uint4*>(post_weight.data);
        const auto* nw_u4  = next_weight ? static_cast<const sycl::uint4*>(next_weight->data) : nullptr;
        auto* rout_u4      = static_cast<sycl::uint4*>(residual_out.data);
        auto* nout_u4      = normalized_out ? static_cast<sycl::uint4*>(normalized_out->data) : nullptr;

        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg                   = item.get_sub_group();
                const std::uint32_t sg_id = sg.get_group_linear_id();
                const std::uint32_t lane  = sg.get_local_linear_id();
                const std::int64_t row =
                    static_cast<std::int64_t>(item.get_group(0)) * kRowsPerWg + sg_id;
                if (row >= columns) { return; }

                const std::int64_t base = row * vecs;
                const std::int32_t v0   = static_cast<std::int32_t>(lane);
                const std::int32_t v1   = v0 + 16;
                const std::int32_t v2   = v0 + 32;
                const std::int32_t v3   = v0 + 48;
                sycl::uint4 r0{}, r1{}, r2{}, r3{};
                float b_sq = 0.0f;
                if (v0 < vecs) { r0 = br_u4[base + v0]; b_sq = nrm::sum_sq_u4(r0, b_sq); }
                if (v1 < vecs) { r1 = br_u4[base + v1]; b_sq = nrm::sum_sq_u4(r1, b_sq); }
                if (v2 < vecs) { r2 = br_u4[base + v2]; b_sq = nrm::sum_sq_u4(r2, b_sq); }
                if (v3 < vecs) { r3 = br_u4[base + v3]; b_sq = nrm::sum_sq_u4(r3, b_sq); }
                const float inv_b = nrm::reduce_sg16_inv_rms(sg, b_sq, d, epsilon);

                const auto apply_direct = [&](std::int32_t v, sycl::uint4& reg_v, float& sq_acc) {
                    float bf[8], rf[8], wf[8], of[8];
                    nrm::unpack_bf16x8(reg_v, bf);
                    nrm::unpack_bf16x8(res_u4[base + v], rf);
                    nrm::unpack_bf16x8(pw_u4[v], wf);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        of[k] = (rf[k] + bf[k] * inv_b * wf[k]) * output_scale;
                    }
                    const sycl::uint4 r_new = nrm::pack_bf16x8_rn(of);
                    rout_u4[base + v]       = r_new;
                    if constexpr (HasNextNorm) {
                        reg_v  = r_new;
                        sq_acc = nrm::sum_sq_u4(r_new, sq_acc);
                    }
                };
                float r_sq = 0.0f;
                if (v0 < vecs) { apply_direct(v0, r0, r_sq); }
                if (v1 < vecs) { apply_direct(v1, r1, r_sq); }
                if (v2 < vecs) { apply_direct(v2, r2, r_sq); }
                if (v3 < vecs) { apply_direct(v3, r3, r_sq); }

                if constexpr (HasNextNorm) {
                    const float inv_r = nrm::reduce_sg16_inv_rms(sg, r_sq, d, epsilon);
                    if (v0 < vecs) { nout_u4[base + v0] = nrm::apply_rmsnorm_u4<false>(r0, nw_u4[v0], inv_r); }
                    if (v1 < vecs) { nout_u4[base + v1] = nrm::apply_rmsnorm_u4<false>(r1, nw_u4[v1], inv_r); }
                    if (v2 < vecs) { nout_u4[base + v2] = nrm::apply_rmsnorm_u4<false>(r2, nw_u4[v2], inv_r); }
                    if (v3 < vecs) { nout_u4[base + v3] = nrm::apply_rmsnorm_u4<false>(r3, nw_u4[v3], inv_r); }
                }
            });
        return;
    }

    constexpr std::size_t kWg = 256;
    const auto* res_u16       = static_cast<const std::uint16_t*>(residual.data);
    const auto* br_u16        = static_cast<const std::uint16_t*>(branch.data);
    const auto* pw_u16        = static_cast<const std::uint16_t*>(post_weight.data);
    const auto* nw_u16 = next_weight ? static_cast<const std::uint16_t*>(next_weight->data) : nullptr;
    auto* rout_u16     = static_cast<std::uint16_t*>(residual_out.data);
    auto* nout_u16     = normalized_out ? static_cast<std::uint16_t*>(normalized_out->data) : nullptr;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(32), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(columns) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t col  = static_cast<std::int64_t>(item.get_group(0));
                const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                const std::int64_t base = col * d;
                float* smem_ptr = smem.get_multi_ptr<sycl::access::decorated::no>().get();

                float b_sq = 0.0f;
                for (std::int32_t i = tid; i < d; i += 256) {
                    const float bv = nrm::bf16_bits_to_f32(br_u16[base + i]);
                    b_sq           = sycl::fma(bv, bv, b_sq);
                }
                const float inv_b = nrm::reduce_wg256_inv_rms(item, smem_ptr, b_sq, d, epsilon);

                float r_sq = 0.0f;
                for (std::int32_t i = tid; i < d; i += 256) {
                    const float bv = nrm::bf16_bits_to_f32(br_u16[base + i]);
                    const float pw = nrm::bf16_bits_to_f32(pw_u16[i]);
                    const float rv = nrm::bf16_bits_to_f32(res_u16[base + i]);
                    const std::uint16_t r_bf16 =
                        nrm::f32_to_bf16_rn_bits((rv + bv * inv_b * pw) * output_scale);
                    rout_u16[base + i] = r_bf16;
                    if constexpr (HasNextNorm) {
                        const float rf = nrm::bf16_bits_to_f32(r_bf16);
                        r_sq           = sycl::fma(rf, rf, r_sq);
                    }
                }

                if constexpr (HasNextNorm) {
                    const float inv_r =
                        nrm::reduce_wg256_inv_rms(item, smem_ptr + 16, r_sq, d, epsilon);
                    for (std::int32_t i = tid; i < d; i += 256) {
                        nout_u16[base + i] =
                            nrm::apply_rmsnorm_scalar<false>(rout_u16[base + i], nw_u16[i], inv_r);
                    }
                }
            });
    });
}

} // namespace

void residual_add_rmsnorm(const Tensor& residual, const Tensor& branch, const Tensor& weight,
                          float epsilon, Tensor& residual_out, Tensor& normalized_out,
                          CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "residual_add_rmsnorm";
    const int d = residual.ne[0], m = residual.ne[1];
    if (d <= 0 || m < 0 || !(epsilon > 0.0f) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("residual_add_rmsnorm: invalid extent or epsilon");
    }
    std::uintptr_t alignment = 0;
    for (const auto* t : std::array<const Tensor*, 5>{&residual, &branch, &weight, &residual_out,
                                                      &normalized_out}) {
        const int columns = t == &weight ? 1 : m;
        operand::dtype(*t, DType::BF16, op, "operand must be BF16");
        operand::shape(*t, {d, columns, 1, 1}, op, "operand");
        if (m) {
            operand::tensor(*t, DType::BF16, {d, columns}, 2, op, "operand", execution.device());
        }
        alignment |= reinterpret_cast<std::uintptr_t>(t->data);
    }
    if (!m) { return; }

    const auto r = operand::range(residual_out, op), n = operand::range(normalized_out, op);
    operand::disjoint(r, n, op);
    for (const auto* input : {&residual, &branch, &weight}) {
        const auto range = operand::range(*input, op);
        operand::disjoint(n, range, op);
        if (input != &residual || residual_out.data != residual.data) {
            operand::disjoint(r, range, op);
        }
    }

    auto& q              = sycl_detail::queue_from(execution);
    const bool aligned16 = (alignment & 15u) == 0;
    if (aligned16 && (d % 8) == 0 && d <= nrm::kRegCacheMaxD) {
        const std::int32_t vecs   = d / 8;
        constexpr std::size_t kWg = 256;
        const auto* res_u4        = static_cast<const sycl::uint4*>(residual.data);
        const auto* br_u4         = static_cast<const sycl::uint4*>(branch.data);
        const auto* w_u4          = static_cast<const sycl::uint4*>(weight.data);
        auto* rout_u4             = static_cast<sycl::uint4*>(residual_out.data);
        auto* nout_u4             = static_cast<sycl::uint4*>(normalized_out.data);
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(16), h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<std::size_t>(m) * kWg, kWg),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::int64_t col  = static_cast<std::int64_t>(item.get_group(0));
                    const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                    const std::int64_t base = col * vecs;
                    const std::int32_t v0   = tid;
                    const std::int32_t v1   = tid + 256;
                    const std::int32_t v2   = tid + 512;
                    const std::int32_t v3   = tid + 768;
                    sycl::uint4 r0{}, r1{}, r2{}, r3{};
                    float sum = 0.0f;
                    if (v0 < vecs) {
                        r0 = nrm::add_bf16x8_bits(res_u4[base + v0], br_u4[base + v0]);
                        rout_u4[base + v0] = r0;
                        sum = nrm::sum_sq_u4(r0, sum);
                    }
                    if (v1 < vecs) {
                        r1 = nrm::add_bf16x8_bits(res_u4[base + v1], br_u4[base + v1]);
                        rout_u4[base + v1] = r1;
                        sum = nrm::sum_sq_u4(r1, sum);
                    }
                    if (v2 < vecs) {
                        r2 = nrm::add_bf16x8_bits(res_u4[base + v2], br_u4[base + v2]);
                        rout_u4[base + v2] = r2;
                        sum = nrm::sum_sq_u4(r2, sum);
                    }
                    if (v3 < vecs) {
                        r3 = nrm::add_bf16x8_bits(res_u4[base + v3], br_u4[base + v3]);
                        rout_u4[base + v3] = r3;
                        sum = nrm::sum_sq_u4(r3, sum);
                    }
                    const float inv = nrm::reduce_wg256_inv_rms(
                        item, smem.get_multi_ptr<sycl::access::decorated::no>().get(), sum, d, epsilon);
                    if (v0 < vecs) { nout_u4[base + v0] = nrm::apply_rmsnorm_u4<false>(r0, w_u4[v0], inv); }
                    if (v1 < vecs) { nout_u4[base + v1] = nrm::apply_rmsnorm_u4<false>(r1, w_u4[v1], inv); }
                    if (v2 < vecs) { nout_u4[base + v2] = nrm::apply_rmsnorm_u4<false>(r2, w_u4[v2], inv); }
                    if (v3 < vecs) { nout_u4[base + v3] = nrm::apply_rmsnorm_u4<false>(r3, w_u4[v3], inv); }
                });
        });
        return;
    }

    constexpr std::size_t kWg = 256;
    const auto* res_u16       = static_cast<const std::uint16_t*>(residual.data);
    const auto* br_u16        = static_cast<const std::uint16_t*>(branch.data);
    const auto* w_u16         = static_cast<const std::uint16_t*>(weight.data);
    auto* rout_u16            = static_cast<std::uint16_t*>(residual_out.data);
    auto* nout_u16            = static_cast<std::uint16_t*>(normalized_out.data);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(16), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(m) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t col  = static_cast<std::int64_t>(item.get_group(0));
                const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                const std::int64_t base = col * d;

                float sum = 0.0f;
                for (std::int32_t i = tid; i < d; i += 256) {
                    const std::uint16_t r_new = nrm::f32_to_bf16_rn_bits(
                        nrm::bf16_bits_to_f32(res_u16[base + i]) +
                        nrm::bf16_bits_to_f32(br_u16[base + i]));
                    rout_u16[base + i] = r_new;
                    const float rf     = nrm::bf16_bits_to_f32(r_new);
                    sum                = sycl::fma(rf, rf, sum);
                }
                const float inv = nrm::reduce_wg256_inv_rms(
                    item, smem.get_multi_ptr<sycl::access::decorated::no>().get(), sum, d, epsilon);
                for (std::int32_t i = tid; i < d; i += 256) {
                    nout_u16[base + i] =
                        nrm::apply_rmsnorm_scalar<false>(rout_u16[base + i], w_u16[i], inv);
                }
            });
    });
}

void post_rmsnorm_residual_add(const Tensor& residual, const Tensor& branch, const Tensor& weight,
                               float epsilon, float output_scale, Tensor& residual_out,
                               CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "post_rmsnorm_residual_add";
    const int d = residual.ne[0], m = residual.ne[1];
    if (d <= 0 || m < 0 || !(epsilon > 0.0f) || !std::isfinite(epsilon) ||
        !std::isfinite(output_scale)) {
        throw std::invalid_argument(
            "post_rmsnorm_residual_add: invalid extent, epsilon, or output_scale");
    }

    std::uintptr_t alignment = 0;
    for (const Tensor* t :
         std::array<const Tensor*, 4>{&residual, &branch, &weight, &residual_out}) {
        const int cols = (t == &weight) ? 1 : m;
        operand::dtype(*t, DType::BF16, op, "operand must be BF16");
        operand::shape(*t, {d, cols, 1, 1}, op, "operand");
        if (m > 0) {
            operand::tensor(*t, DType::BF16, {d, cols}, 2, op, "operand", execution.device());
        }
        alignment |= reinterpret_cast<std::uintptr_t>(t->data);
    }
    if (m == 0) { return; }

    const auto r_out = operand::range(residual_out, op);
    operand::disjoint(r_out, operand::range(branch, op), op);
    operand::disjoint(r_out, operand::range(weight, op), op);
    if (residual_out.data != residual.data) {
        operand::disjoint(r_out, operand::range(residual, op), op);
    }

    launch_post_direct<false>(residual, branch, weight, nullptr, epsilon, output_scale,
                              residual_out, nullptr, d, m, (alignment & 15u) == 0,
                              sycl_detail::queue_from(execution));
}

void post_rmsnorm_residual_add_rmsnorm(const Tensor& residual, const Tensor& branch,
                                       const Tensor& post_weight, const Tensor& next_weight,
                                       float epsilon, float output_scale, Tensor& residual_out,
                                       Tensor& normalized_out, CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "post_rmsnorm_residual_add_rmsnorm";
    const int d = residual.ne[0], m = residual.ne[1];
    if (d <= 0 || m < 0 || !(epsilon > 0.0f) || !std::isfinite(epsilon) ||
        !std::isfinite(output_scale)) {
        throw std::invalid_argument(
            "post_rmsnorm_residual_add_rmsnorm: invalid extent, epsilon, or output_scale");
    }

    std::uintptr_t alignment = 0;
    for (const Tensor* t :
         std::array<const Tensor*, 6>{&residual, &branch, &post_weight, &next_weight, &residual_out,
                                      &normalized_out}) {
        const int cols = (t == &post_weight || t == &next_weight) ? 1 : m;
        operand::dtype(*t, DType::BF16, op, "operand must be BF16");
        operand::shape(*t, {d, cols, 1, 1}, op, "operand");
        if (m > 0) {
            operand::tensor(*t, DType::BF16, {d, cols}, 2, op, "operand", execution.device());
        }
        alignment |= reinterpret_cast<std::uintptr_t>(t->data);
    }
    if (m == 0) { return; }

    const auto r_out = operand::range(residual_out, op);
    const auto n_out = operand::range(normalized_out, op);
    operand::disjoint(r_out, n_out, op);
    for (const Tensor* input : {&residual, &branch, &post_weight, &next_weight}) {
        const auto in_r = operand::range(*input, op);
        operand::disjoint(n_out, in_r, op);
        if (input != &residual || residual_out.data != residual.data) {
            operand::disjoint(r_out, in_r, op);
        }
    }

    launch_post_direct<true>(residual, branch, post_weight, &next_weight, epsilon, output_scale,
                             residual_out, &normalized_out, d, m, (alignment & 15u) == 0,
                             sycl_detail::queue_from(execution));
}

void post_rmsnorm_residual_add_rmsnorm(const Tensor& residual, const Tensor& branch,
                                       const Tensor& post_weight, float post_epsilon,
                                       bool post_unit_offset, const Tensor& next_weight,
                                       float next_epsilon, bool next_unit_offset,
                                       Tensor& residual_out, Tensor& normalized_out,
                                       CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "post_rmsnorm_residual_add_rmsnorm";
    const int d = residual.ne[0], m = residual.ne[1];
    if (d <= 0 || m < 0 || !(post_epsilon > 0.0f) || !std::isfinite(post_epsilon) ||
        !(next_epsilon > 0.0f) || !std::isfinite(next_epsilon)) {
        throw std::invalid_argument("post_rmsnorm_residual_add_rmsnorm: invalid extent or epsilon");
    }

    std::uintptr_t alignment = 0;
    for (const Tensor* t :
         std::array<const Tensor*, 6>{&residual, &branch, &post_weight, &next_weight, &residual_out,
                                      &normalized_out}) {
        const int cols = (t == &post_weight || t == &next_weight) ? 1 : m;
        operand::dtype(*t, DType::BF16, op, "operand must be BF16");
        operand::shape(*t, {d, cols, 1, 1}, op, "operand");
        if (m > 0) {
            operand::tensor(*t, DType::BF16, {d, cols}, 2, op, "operand", execution.device());
        }
        alignment |= reinterpret_cast<std::uintptr_t>(t->data);
    }
    if (m == 0) { return; }

    const auto r_out = operand::range(residual_out, op);
    const auto n_out = operand::range(normalized_out, op);
    operand::disjoint(r_out, n_out, op);
    for (const Tensor* input : {&residual, &branch, &post_weight, &next_weight}) {
        const auto in_r = operand::range(*input, op);
        operand::disjoint(n_out, in_r, op);
        if (input != &residual || residual_out.data != residual.data) {
            operand::disjoint(r_out, in_r, op);
        }
    }

    auto& q              = sycl_detail::queue_from(execution);
    const bool aligned16 = (alignment & 15u) == 0;
    if (post_unit_offset && next_unit_offset) {
        launch_post_rounded_chained<true, true>(residual, branch, post_weight, next_weight,
                                                post_epsilon, next_epsilon, residual_out,
                                                normalized_out, d, m, aligned16, q);
    } else if (post_unit_offset && !next_unit_offset) {
        launch_post_rounded_chained<true, false>(residual, branch, post_weight, next_weight,
                                                 post_epsilon, next_epsilon, residual_out,
                                                 normalized_out, d, m, aligned16, q);
    } else if (!post_unit_offset && next_unit_offset) {
        launch_post_rounded_chained<false, true>(residual, branch, post_weight, next_weight,
                                                 post_epsilon, next_epsilon, residual_out,
                                                 normalized_out, d, m, aligned16, q);
    } else {
        launch_post_rounded_chained<false, false>(residual, branch, post_weight, next_weight,
                                                  post_epsilon, next_epsilon, residual_out,
                                                  normalized_out, d, m, aligned16, q);
    }
}

} // namespace ninfer::ops
