#include "ops/linear/swiglu/bf16/paired.cuh"
#include "ops/linear/swiglu/dispatch.h"

namespace ninfer::ops::detail {

void launch_bf16_swiglu_n7168_k1024(const Tensor& x, const Weight& w, Tensor& y,
                                     cudaStream_t stream) {
    constexpr int width = 3584;
    using Decode = SwiGluBf16SlicedSchedule<Bf16ScheduleInstance<
        Bf16A16SlicedKMmaSchedule<16, 16, 4, 64, 2, Cache::cg, Cache::cg, 1, 1>, 1024>, width>;
    using Prefill = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 64, 64, 64, 16, 3, 1>, 1024>;
    const auto p = bf16_a16_operands(x, w);
    const LinearBf16Output out{static_cast<__nv_bfloat16*>(y.data), width};
    if (p.tokens == 1) {
        swiglu_bf16_paired_gemv<1024, width>
            <<<width / 4, 128, 0, stream>>>(p.x, p.weight, out, SwiGluProduct{});
        CUDA_CHECK(cudaGetLastError());
    } else if (p.tokens <= 16) {
        launch_bf16_a16_sliced_k_mma<Decode>(p, out, SwiGluBf16FragmentEpilogue<SwiGluProduct>{}, stream);
    } else {
        launch_swiglu_bf16_tma<Prefill, width>(p, out, SwiGluProduct{}, stream);
    }
}

} // namespace ninfer::ops::detail
