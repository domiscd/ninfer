#include "ninfer/ops/linear_topk.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/operands.h"
#include "ops/linear/topk/linear_topk_launch.h"

#include <cub/block/block_merge_sort.cuh>
#include <cuda_bf16.h>
#include <array>

namespace ninfer::ops {
namespace {

constexpr int kPublic   = 202048;
constexpr int kPhysical = 202112;
constexpr int kTile     = 512;

__global__ void shortlist(const __nv_bfloat16* logits, std::uint64_t* partials) {
    using Sort = cub::BlockMergeSort<std::uint64_t, 256, 2>;
    __shared__ typename Sort::TempStorage storage;
    std::uint64_t keys[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int id = blockIdx.x * kTile + 2 * threadIdx.x + i;
        keys[i]      = id < kPublic ? common::score_id_order_key(
                                     __bfloat162float(logits[blockIdx.y * kPhysical + id]), id)
                                    : 0;
    }
    Sort(storage).Sort(keys, common::ScoreIdOrderGreater{});
    if (threadIdx.x < 8) {
        const int base     = 16 * (blockIdx.y * gridDim.x + blockIdx.x) + 2 * threadIdx.x;
        partials[base]     = keys[0];
        partials[base + 1] = keys[1];
    }
}

template <class Arena>
detail::LinearTopKWorkspace layout(Arena& a, int columns) {
    if (columns < 1 || columns > 120)
        throw std::invalid_argument("vocabulary_top16: invalid columns");
    return detail::allocate_linear_topk_workspace(a, kPublic, columns, kTile);
}

} // namespace

std::size_t vocabulary_top16_workspace_bytes(std::int32_t columns) {
    WorkspaceLayoutBuilder a;
    (void)layout(a, columns);
    return a.peak_bytes();
}

void vocabulary_top16(const Tensor& logits, Tensor& ids, Tensor& scores, MemoryArena& workspace,
                      CudaExecutionView execution) {
    const int columns = logits.ne[1];
    constexpr auto op = "vocabulary_top16";
    using namespace common::operand;
    device(workspace.device(), execution.device(), op, "workspace");
    tensor(logits, DType::BF16, {kPhysical, columns}, 16, op, "logits", execution.device());
    tensor(ids, DType::I32, {16, columns}, 16, op, "ids", execution.device());
    tensor(scores, DType::FP32, {16, columns}, 16, op, "scores", execution.device());
    auto scope      = workspace.scope();
    const auto plan = layout(workspace, columns);
    const std::array ranges{range(logits, op), range(ids, op), range(scores, op),
                            range(plan.partial_keys, op), range(plan.group_keys, op)};
    disjoint(ranges, op);
    shortlist<<<dim3(plan.producer_groups, columns), 256, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(logits.data),
        static_cast<std::uint64_t*>(plan.partial_keys.data));
    CUDA_CHECK(cudaGetLastError());
    detail::linear_topk_merge_launch(plan, ids, scores, execution.stream());
}

} // namespace ninfer::ops
