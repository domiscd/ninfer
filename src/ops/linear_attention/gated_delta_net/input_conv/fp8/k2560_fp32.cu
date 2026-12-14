// FP8_E4M3FN_ROW_FP32 [16384,2560] q/k/value/z parent (Qwen3.8-Flash-Next GDN input).

#include "ops/linear_attention/gated_delta_net/input_conv/fp8/k2560_fp32.h"
#include "ops/linear_attention/gated_delta_net/input_conv/kernels/output.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/kernels/fp8/fp8_instances.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"

#include <cuda_bf16.h>
#include <stdexcept>

namespace ninfer::ops::detail::gdn_fp8_n16384_k2560 {
namespace {

using Scale        = float;
using ConvGeometry = GdnConvGeometry<6144>;
using Output       = LinearBf16SegmentedOutput<10240, 6144>;

using Gemv = Fp8A16GemvSchedule<4, 4, 16, 4, Fp8CodeCache::Default, 1, 1>;
using Sliced16 =
    Fp8A16SlicedKMmaSchedule<4, 16, 7, Cache::ca, Cache::cg, Fp8ActivationStage::PaddedZero, 1>;
using Tma64x128  = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 1>;
using Tma192x128 = Fp8A8TmaMmaSchedule<192, 128, 128, 3, 4, 2, 1>;
using MidBulk    = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>;
using Bulk       = Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>;

Output gdn_output(Tensor& qkv, Tensor& z) {
    return {static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)};
}

template <class Schedule>
void a16_sliced(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                cudaStream_t stream) {
    launch_fp8_a16_sliced_k_mma<Fp8ScheduleInstance<Schedule, kInputRows>>(
        fp8_a16_operands<Scale>(x, weight), gdn_output(qkv, z), LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void a16_mma(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z, cudaStream_t stream) {
    static_assert(10240 % Schedule::kBlockRows == 0 && 6144 % Schedule::kBlockRows == 0);
    launch_fp8_a16_mma<Fp8ScheduleInstance<Schedule, kInputRows>>(
        fp8_a16_operands<Scale>(x, weight), gdn_output(qkv, z), LinearIdentityEpilogue{}, stream);
}

template <int ActiveTokens, class Publish>
void launch_small_t(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                    const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                    Tensor& query, Tensor& key, Tensor& value, Tensor& z, Publish publish,
                    cudaStream_t stream) {
    using Schedule =
        Fp8A16SimtSchedule<8, 2, 16, ActiveTokens, 1, Fp8SimtActivationAccess::SharedPhase,
                           Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 1>;
    static_assert(Schedule::kBlockTokens == ActiveTokens);
    launch_fp8_a16_simt<Fp8ScheduleInstance<Schedule, kInputRows, ActiveTokens, true>>(
        fp8_a16_operands<Scale>(x, weight),
        make_gdn_conv_output<ConvGeometry, ActiveTokens>(conv_weight, conv_states, valid_columns,
                                                         query, key, value, z, publish),
        GdnConvRowEpilogue<ActiveTokens>{}, stream);
}

} // namespace

void launch_decode(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                   cudaStream_t stream) {
    launch_fp8_a16_gemv<Fp8ScheduleInstance<Gemv, kInputRows>>(
        fp8_a16_operands<Scale>(x, weight), gdn_output(qkv, z), LinearIdentityEpilogue{}, stream);
}

void launch_matrix(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                   cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 16) return a16_sliced<Sliced16>(x, weight, qkv, z, stream);
    if (tokens <= 24) return a16_sliced<Fp8SlicedInstance<32, 8, 2>>(x, weight, qkv, z, stream);
    if (tokens <= 32) return a16_sliced<Fp8SlicedInstance<32, 4, 1>>(x, weight, qkv, z, stream);
    if (tokens <= 64)
        return a16_mma<Fp8A16MmaSchedule<32, 64, 128, 32, 16, 2, 2>>(x, weight, qkv, z, stream);
    if (tokens <= 96)
        return a16_mma<Fp8A16MmaSchedule<64, 96, 128, 64, 16, 1, 2>>(x, weight, qkv, z, stream);
    a16_mma<Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>(x, weight, qkv, z, stream);
}

void launch_a8(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
               Fp8A8Workspace workspace, cudaStream_t stream) {
    launch_fp8_a8_quantize(x, weight, workspace, stream);
    const Output output = gdn_output(qkv, z);
    const auto operands = fp8_a8_operands<Scale>(weight, workspace, x.ne[1]);
    const auto launch   = [&]<class Schedule>() {
        using S = Fp8ScheduleInstance<Schedule, kInputRows>;
        if constexpr (S::kTmaSwizzle)
            launch_fp8_a8_tma_mma<S>(operands, output, LinearIdentityEpilogue{}, stream,
                                     workspace.partials);
        else
            launch_fp8_a8_mma<S>(operands, output, LinearIdentityEpilogue{}, stream);
    };
    if (x.ne[1] <= 32) return launch.template operator()<Fp8A8T32R32K128>();
    if (x.ne[1] <= 64) return launch.template operator()<Fp8A8T64R128K256>();
    if (x.ne[1] <= 128) return launch.template operator()<Tma64x128>();
    if (x.ne[1] <= 192) return launch.template operator()<Tma192x128>();
    if (x.ne[1] > 384 && x.ne[1] <= 512) return launch.template operator()<MidBulk>();
    launch.template operator()<Bulk>();
}

void launch_snapshot_fused(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                           const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                           const gdn_input::HistoryDestination& destination, Tensor& query,
                           Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream) {
    const auto publish = make_snapshot_history_publish(destination, ConvGeometry::channels);
    if (x.ne[2] != 1 || x.ne[1] <= 0 || x.ne[1] > 3)
        throw std::invalid_argument("fp8 k2560 GDN snapshot fused: unsupported B/W");
    if (x.ne[1] == 1) {
        launch_fp8_a16_gemv<Fp8ScheduleInstance<Gemv, kInputRows>>(
            fp8_a16_operands<Scale>(x, weight),
            make_gdn_conv_output<ConvGeometry, 1>(conv_weight, conv_states, valid_columns, query,
                                                  key, value, z, publish),
            GdnConvRowEpilogue<1>{}, stream);
        return;
    }
    if (x.ne[1] == 2)
        return launch_small_t<2>(x, weight, conv_weight, conv_states, valid_columns, query, key,
                                 value, z, publish, stream);
    launch_small_t<3>(x, weight, conv_weight, conv_states, valid_columns, query, key, value, z,
                      publish, stream);
}

void launch_record_fused(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                         const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                         Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value, Tensor& z,
                         cudaStream_t stream) {
    if (x.ne[2] != 1 || x.ne[1] < 2 || x.ne[1] > 3)
        throw std::invalid_argument("fp8 k2560 GDN record fused: unsupported B/W");
    const auto publish = RecordColumnPublish{static_cast<__nv_bfloat16*>(conv_record.data),
                                             ConvGeometry::channels, x.ne[1]};
    if (x.ne[1] == 2)
        return launch_small_t<2>(x, weight, conv_weight, conv_states, valid_columns, query, key,
                                 value, z, publish, stream);
    launch_small_t<3>(x, weight, conv_weight, conv_states, valid_columns, query, key, value, z,
                      publish, stream);
}

} // namespace ninfer::ops::detail::gdn_fp8_n16384_k2560
