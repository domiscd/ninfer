#include "ninfer/ops/packed_swiglu.h"

#include "ops/common/host/operands.h"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops {
namespace {
using B = __nv_bfloat16;

__global__ void activate(const B* input, B* output, int width, int columns) {
    const auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::int64_t(width) * columns) return;
    const auto j  = i + (i / width) * width;
    const float x = float(input[j]);
    const B gate  = B(x / (1.f + __expf(-x)));
    output[i]     = B(float(gate) * float(input[j + width]));
}

__global__ void activate_vec8(const B* __restrict__ input, B* __restrict__ output, int width) {
    const int col = static_cast<int>(blockIdx.y);
    const int idx = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 8;
    if (idx >= width) return;
    const B* row_in = input + std::int64_t(col) * (2 * width) + idx;
    B* row_out      = output + std::int64_t(col) * width + idx;
    const uint4 g_raw = *reinterpret_cast<const uint4*>(row_in);
    const uint4 u_raw = *reinterpret_cast<const uint4*>(row_in + width);
    B g[8], u[8], o[8];
    *reinterpret_cast<uint4*>(g) = g_raw;
    *reinterpret_cast<uint4*>(u) = u_raw;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float x = float(g[k]);
        const B gate  = B(x / (1.f + __expf(-x)));
        o[k]          = B(float(gate) * float(u[k]));
    }
    *reinterpret_cast<uint4*>(row_out) = *reinterpret_cast<const uint4*>(o);
}
} // namespace

void packed_swiglu(const Tensor& gate_up, Tensor& out, CudaExecutionView execution) {
    namespace op        = common::operand;
    constexpr auto name = "packed_swiglu";
    const int width = out.ne[0], columns = out.ne[1];
    if (width <= 0 || width % 2 || width > INT32_MAX / 2 || columns < 0)
        throw std::invalid_argument("packed_swiglu: invalid extents");
    if (!columns) return;
    op::tensor(gate_up, DType::BF16, {2 * width, columns}, 2, name, "gate_up", execution.device());
    op::tensor(out, DType::BF16, {width, columns}, 2, name, "output", execution.device());
    op::disjoint(op::range(gate_up, name), op::range(out, name), name);
    const bool aligned =
        (width % 8) == 0 &&
        ((reinterpret_cast<std::uintptr_t>(gate_up.data) |
          reinterpret_cast<std::uintptr_t>(out.data)) &
         15U) == 0 &&
        columns <= 65535;
    if (aligned) {
        const dim3 grid((width / 8 + 255) / 256, columns);
        activate_vec8<<<grid, 256, 0, execution.stream()>>>(
            static_cast<const B*>(gate_up.data), static_cast<B*>(out.data), width);
    } else {
        const auto blocks = (out.numel() + 255) / 256;
        if (blocks > INT32_MAX) throw std::invalid_argument("packed_swiglu: launch too large");
        activate<<<static_cast<int>(blocks), 256, 0, execution.stream()>>>(
            static_cast<const B*>(gate_up.data), static_cast<B*>(out.data), width, columns);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
