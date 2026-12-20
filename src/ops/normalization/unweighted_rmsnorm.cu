#include "ninfer/ops/rmsnorm.h"

#include "ops/common/host/operands.h"

#include <cuda_bf16.h>
#include <cmath>

namespace ninfer::ops {
namespace {
using B = __nv_bfloat16;

__device__ float reduce(float x) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}

__global__ void normalize(const B* x, B* out, int width, float eps) {
    __shared__ float partial[8];
    const int i      = threadIdx.x;
    const auto start = std::int64_t(blockIdx.x) * width;
    float sum        = 0;
    for (int j = i; j < width; j += 256) {
        const float v = float(x[start + j]);
        sum           = fmaf(v, v, sum);
    }
    sum = reduce(sum);
    if (!(i & 31)) partial[i / 32] = sum;
    __syncthreads();
    const float inv = rsqrtf(reduce((i & 31) < 8 ? partial[i & 31] : 0.f) / width + eps);
    for (int j = i; j < width; j += 256) out[start + j] = B(float(x[start + j]) * inv);
}
} // namespace

void unweighted_rmsnorm(const Tensor& x, float eps, Tensor& out, CudaExecutionView execution) {
    namespace op        = common::operand;
    constexpr auto name = "unweighted_rmsnorm";
    const int width = x.ne[0], columns = x.ne[1];
    if (width <= 0 || width % 8 || columns < 0 || !(eps > 0) || !std::isfinite(eps))
        throw std::invalid_argument("unweighted_rmsnorm: invalid extents or epsilon");
    if (!columns) return;
    op::tensor(x, DType::BF16, {width, columns}, 2, name, "input", execution.device());
    op::tensor(out, DType::BF16, {width, columns}, 2, name, "output", execution.device());
    if (out.data != x.data) op::disjoint(op::range(x, name), op::range(out, name), name);
    normalize<<<columns, 256, 0, execution.stream()>>>(static_cast<const B*>(x.data),
                                                       static_cast<B*>(out.data), width, eps);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
