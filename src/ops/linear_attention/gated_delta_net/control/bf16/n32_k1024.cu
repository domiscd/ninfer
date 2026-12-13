#include "ops/linear_attention/gated_delta_net/control/bf16/launch.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/math.cuh"
#include "core/device.h"
#include <cuda_bf16.h>

namespace ninfer::ops::detail::gdn_control {
namespace {
// A warp reduces one control row. The contiguous BF16 parent holds all A rows
// followed by B rows. Accumulate in FP32 before softplus/sigmoid.
template <int Warps>
__global__ void project(const __nv_bfloat16* x, const __nv_bfloat16* weights,
                        const float* a_log, const float* bias, float* g, float* beta) {
    const int row = (blockIdx.x % (32 / Warps)) * Warps + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int token = blockIdx.x / (32 / Warps);
    const auto* input = reinterpret_cast<const __nv_bfloat162*>(x + token * 1024);
    const auto* w = reinterpret_cast<const __nv_bfloat162*>(weights + row * 1024);
    float2 sum{};
#pragma unroll
    for (int i = lane; i < 512; i += 32) {
        const float2 a = __bfloat1622float2(input[i]);
        const float2 b = __bfloat1622float2(w[i]);
        sum.x = fmaf(a.x, b.x, sum.x);
        sum.y = fmaf(a.y, b.y, sum.y);
    }
    const float acc = common::warp_reduce_sum(sum.x + sum.y);
    if (!lane) {
        if (row < 16)
            g[token * 16 + row] = -expf(a_log[row]) * common::softplus(acc + bias[row]);
        else
            beta[token * 16 + row - 16] = common::sigmoid(acc);
    }
}
} // namespace

void launch_n32_k1024(const Inputs& in, GdnControlOutputs out, CudaExecutionView execution) {
    const auto launch = [&]<int Warps>() {
        project<Warps><<<(32 / Warps) * in.x.ne[1], 32 * Warps, 0, execution.stream()>>>(
            static_cast<const __nv_bfloat16*>(in.x.data),
            static_cast<const __nv_bfloat16*>(in.a), static_cast<const float*>(in.a_log.data),
            static_cast<const float*>(in.dt_bias.data), static_cast<float*>(out.g.data),
            static_cast<float*>(out.beta.data));
    };
    if (in.x.ne[1] <= 8) launch.template operator()<1>();
    else launch.template operator()<4>();
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail::gdn_control
