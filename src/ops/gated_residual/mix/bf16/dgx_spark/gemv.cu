#include "gemv.h"
#include "ops/gated_residual/mix/bf16/kernel/output.cuh"
#include "ops/gated_residual/mix/bf16/kernel/up_gemv_mix.cuh"
#include "ops/linear/kernels/bf16/bf16_template_launch.cuh"

#include <stdexcept>

namespace ninfer::ops::detail::hc::mix::bf16 {
namespace {
template <int ResidualWidth>
using Schedule = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<4, 4, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 2, 1>,
    ResidualWidth>;

template <int Width, int Rank, Kind Form>
void down(Operands o, Scratch scratch, cudaStream_t stream) {
    constexpr int ResidualWidth = Width * kStreams;
    const Bf16A16Operands p{static_cast<const __nv_bfloat16*>(o.normalized),
                            static_cast<const __nv_bfloat16*>(o.down),
                            Geometry{Width, Rank}.down_rows(Form), ResidualWidth, o.columns};
    launch_bf16_a16_gemv<Schedule<ResidualWidth>>(
        p, DownOutput<Rank, Form, true>{static_cast<__nv_bfloat16*>(scratch.activation), o.injection},
        LinearIdentityEpilogue{}, stream);
}
} // namespace

void gemv_down(Kind kind, Operands o, Scratch scratch, cudaStream_t stream) {
    if (o.geometry == kH2560) {
        if (kind == Kind::Block)
            down<kH2560.width, kH2560.rank, Kind::Block>(o, scratch, stream);
        else
            down<kH2560.width, kH2560.rank, Kind::Final>(o, scratch, stream);
    } else if (o.geometry == kH2048) {
        if (kind == Kind::Block)
            down<kH2048.width, kH2048.rank, Kind::Block>(o, scratch, stream);
        else
            down<kH2048.width, kH2048.rank, Kind::Final>(o, scratch, stream);
    } else {
        throw std::invalid_argument("hc_mix: unsupported geometry");
    }
}

void gemv_up(Operands o, Scratch scratch, cudaStream_t stream) {
    if (o.geometry == kH2560) {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(kH2560.width / 16), dim3(128), 0, stream},
            up_gemv_mix_kernel<kH2560.width, kH2560.rank, true>, o,
            static_cast<const __nv_bfloat16*>(scratch.activation)));
    } else if (o.geometry == kH2048) {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(kH2048.width / 16), dim3(128), 0, stream},
            up_gemv_mix_kernel<kH2048.width, kH2048.rank, true>, o,
            static_cast<const __nv_bfloat16*>(scratch.activation)));
    } else {
        throw std::invalid_argument("hc_mix: unsupported geometry");
    }
}
} // namespace ninfer::ops::detail::hc::mix::bf16
