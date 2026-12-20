#include "ninfer/ops/packed_swiglu.h"

#include "ops/common/host/operands.h"

#include <cuda_bf16.h>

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
    const auto blocks = (out.numel() + 255) / 256;
    if (blocks > INT32_MAX) throw std::invalid_argument("packed_swiglu: launch too large");
    activate<<<static_cast<int>(blocks), 256, 0, execution.stream()>>>(
        static_cast<const B*>(gate_up.data), static_cast<B*>(out.data), width, columns);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
