#include "ops/linear/gather/gather_launch.h"

#include "core/device.h"

#include <cuda_bf16.h>

#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

__global__ void linear_indexed_gather_bf16_kernel(const __nv_bfloat16* __restrict__ hidden,
                                                  const __nv_bfloat16* __restrict__ weight,
                                                  const std::int32_t* __restrict__ ids,
                                                  float* __restrict__ logits, std::int32_t head_rows,
                                                  std::int32_t k, std::int32_t candidates,
                                                  std::int32_t id_token_stride) {
    const int work = static_cast<int>(blockIdx.x);
    const int row   = work % candidates;
    const int token = work / candidates;
    const int lane  = static_cast<int>(threadIdx.x);
    const std::int32_t id = ids[row + static_cast<std::int64_t>(token) * id_token_stride];
    float acc = 0.F;
    if (static_cast<std::uint32_t>(id) < static_cast<std::uint32_t>(head_rows)) {
        const __nv_bfloat16* row_w = weight + static_cast<std::int64_t>(id) * k;
        const __nv_bfloat16* col_x = hidden + static_cast<std::int64_t>(token) * k;
        for (int i = lane; i < k; i += 32) {
            acc = fmaf(__bfloat162float(row_w[i]), __bfloat162float(col_x[i]), acc);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(0xffffffff, acc, offset);
    }
    if (lane == 0) {
        logits[row + static_cast<std::int64_t>(token) * candidates] = acc;
    }
}

} // namespace

void linear_indexed_gather_bf16_launch(const void* hidden, const void* weight, const void* ids,
                                       void* logits, std::int32_t head_rows, std::int32_t k,
                                       std::int32_t candidates, std::int32_t tokens,
                                       std::int32_t id_token_stride, cudaStream_t stream) {
    const std::int64_t work =
        static_cast<std::int64_t>(candidates) * static_cast<std::int64_t>(tokens);
    if (work <= 0 || work > 0x7fffffff) {
        throw std::invalid_argument("linear_indexed_gather: candidate grid does not fit");
    }
    linear_indexed_gather_bf16_kernel<<<static_cast<unsigned>(work), 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(hidden), static_cast<const __nv_bfloat16*>(weight),
        static_cast<const std::int32_t*>(ids), static_cast<float*>(logits), head_rows, k,
        candidates, id_token_stride);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
