#include "ops/linear_attention/gated_delta_net/input_conv/fp8/n12288_k2048.h"
#include "ops/linear/common/output.cuh"
#include "ops/linear/kernels/fp8/fp8_instances.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"

namespace ninfer::ops::detail::gdn_fp8_n12288_k2048 {
namespace {

using Output     = LinearBf16SegmentedOutput<kChannels, kValueRows>;
using Tma64x128  = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2, Fp8MmaRaster::RowFast>;
using Tma64x256  = Fp8A8TmaMmaSchedule<64, 256, 128, 2, 4, 2, 1, Fp8MmaRaster::RowFast>;
using Tma128x128 = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>;
using Tma128x256 = Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1, Fp8MmaRaster::RowFast>;

template <class Schedule, class Scale>
void project(const Fp8A8OperandsT<Scale>& operands, Output output, cudaStream_t stream) {
    using Instance = Fp8ScheduleInstance<Schedule, kInputRows>;
    if constexpr (Schedule::kTmaSwizzle)
        launch_fp8_a8_tma_mma<Instance>(operands, output, LinearIdentityEpilogue{}, stream);
    else
        launch_fp8_a8_mma<Instance>(operands, output, LinearIdentityEpilogue{}, stream);
}

template <class Scale>
using Launcher = void (*)(const Fp8A8OperandsT<Scale>&, Output, cudaStream_t);

template <class Scale>
Launcher<Scale> select_projection(int columns) {
    if (columns <= 31) return project<Fp8A8T32R128K128, Scale>;
    if (columns <= 48) return project<Fp8A8T16R128K128, Scale>;
    if (columns <= 128) return project<Tma64x128, Scale>;
    if (columns <= 192) return project<Tma64x256, Scale>;
    if (columns <= 640) return project<Tma128x128, Scale>;
    return project<Tma128x256, Scale>;
}

template <class Scale>
void launch_a8_scaled(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                      Fp8A8Workspace workspace, cudaStream_t stream) {
    launch_fp8_a8_quantize(x, weight, workspace, stream);
    select_projection<Scale>(x.ne[1])(
        fp8_a8_operands<Scale>(weight, workspace, x.ne[1]),
        {static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)}, stream);
}
} // namespace

void launch_a8(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
               Fp8A8Workspace workspace, cudaStream_t stream) {
    if (weight.qtype == QType::FP8_E4M3FN_ROW_FP32)
        return launch_a8_scaled<float>(x, weight, qkv, z, workspace, stream);
    launch_a8_scaled<__nv_bfloat16>(x, weight, qkv, z, workspace, stream);
}

} // namespace ninfer::ops::detail::gdn_fp8_n12288_k2048
