#include "ops/linear/gather/gather_launch.h"

#include "core/device.h"
#include "ops/common/cuda/reduce.cuh"

#include <cub/warp/warp_merge_sort.cuh>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

using PartialWarpSort = cub::WarpMergeSort<std::uint64_t, 1, 32>;

__global__ void linear_indexed_gather_partial_keys_kernel(const float* __restrict__ logits,
                                                          const std::int32_t* __restrict__ ids,
                                                          std::uint64_t* __restrict__ partial_keys,
                                                          std::int32_t candidates,
                                                          std::int32_t id_token_stride,
                                                          std::int32_t groups) {
    constexpr int kRows = 16;
    __shared__ typename PartialWarpSort::TempStorage storage;
    const int group = static_cast<int>(blockIdx.x);
    const int token = static_cast<int>(blockIdx.y);
    const int lane  = static_cast<int>(threadIdx.x);
    const int row   = group * kRows + lane;
    std::uint64_t key[1]{};
    if (lane < kRows && row < candidates) {
        const std::int32_t id = ids[row + static_cast<std::int64_t>(token) * id_token_stride];
        if (id >= 0) {
            const float score = logits[row + static_cast<std::int64_t>(token) * candidates];
            key[0]            = common::score_id_order_key(score, id);
        }
    }
    PartialWarpSort(storage).Sort(key, common::ScoreIdOrderGreater{});
    if (lane < kRows) {
        const std::int64_t offset =
            (static_cast<std::int64_t>(token) * groups + group) * kRows + lane;
        partial_keys[offset] = key[0];
    }
}

} // namespace

void linear_indexed_gather_partial_keys_launch(const float* logits, const std::int32_t* ids,
                                               std::uint64_t* partial_keys,
                                               std::int32_t candidates, std::int32_t tokens,
                                               std::int32_t id_token_stride, std::int32_t groups,
                                               cudaStream_t stream) {
    linear_indexed_gather_partial_keys_kernel<<<dim3(groups, tokens), 32, 0, stream>>>(
        logits, ids, partial_keys, candidates, id_token_stride, groups);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
