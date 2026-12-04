#include "core/layout.h"
#include "core/weight.h"
#include "ninfer/ops/linear_indexed_gather.h"

#include "ops/linear/gather/gather_launch.h"
#include "ops/linear/topk/linear_topk_launch.h"
#include "ops/linear/topk/linear_topk_workspace.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

bool overlaps(const void* lhs, std::size_t lhs_bytes, const void* rhs, std::size_t rhs_bytes) {
    if (lhs == nullptr || rhs == nullptr || lhs_bytes == 0 || rhs_bytes == 0) return false;
    const auto lhs_begin = reinterpret_cast<std::uintptr_t>(lhs);
    const auto rhs_begin = reinterpret_cast<std::uintptr_t>(rhs);
    return lhs_begin < rhs_begin + rhs_bytes && rhs_begin < lhs_begin + lhs_bytes;
}

void require_bf16_head(const Weight& head) {
    const bool ok = head.qtype == QType::BF16 && head.layout == QuantLayout::Contiguous &&
                    head.k == 2048 && head.n > 0 && head.ndim == 2 && head.shape[0] == head.n &&
                    head.shape[1] == head.k && head.scales == nullptr && head.qhigh == nullptr &&
                    head.high_plane_bytes == 0 &&
                    head.payload_bytes >= static_cast<std::uint64_t>(head.n) * head.k * 2U &&
                    aligned_to(head.qdata, 16);
    if (!ok) throw std::invalid_argument("linear_indexed_gather: invalid BF16 head");
}

} // namespace

std::size_t linear_indexed_gather_workspace_capacity_bytes(QType qtype, std::int32_t head_rows,
                                                           std::int32_t input_rows,
                                                           std::int32_t candidates,
                                                           std::int32_t tokens) {
    if (qtype != QType::BF16 || head_rows <= 0 || input_rows != 2048 || candidates <= 0 ||
        tokens <= 0) {
        throw std::invalid_argument("linear_indexed_gather workspace: unsupported profile");
    }
    const auto work = static_cast<std::int64_t>(candidates) * static_cast<std::int64_t>(tokens);
    if (work > 0x7fffffff) {
        throw std::invalid_argument("linear_indexed_gather workspace: candidate grid does not fit");
    }
    return 0;
}

void linear_indexed_gather(const Tensor& hidden, const Weight& head, const Tensor& candidate_ids,
                           Tensor& logits, MemoryArena& workspace, CudaExecutionView execution) {
    if (hidden.device != execution.device() || head.device != execution.device() ||
        candidate_ids.device != execution.device() || logits.device != execution.device() ||
        workspace.device() != execution.device()) {
        throw std::invalid_argument("linear_indexed_gather: operands must share the execution device");
    }
    require_bf16_head(head);
    const std::int32_t tokens     = hidden.ne[1];
    const std::int32_t candidates = candidate_ids.ne[0];
    const bool shared             = candidate_ids.ne[1] == 1;
    const bool per_token          = candidate_ids.ne[1] == tokens;
    if (hidden.dtype != DType::BF16 || hidden.ne[0] != head.k || tokens <= 0 ||
        hidden.ne[2] != 1 || hidden.ne[3] != 1 || !hidden.is_contiguous() ||
        !aligned_to(hidden.data, 16)) {
        throw std::invalid_argument("linear_indexed_gather: invalid hidden");
    }
    if (candidate_ids.dtype != DType::I32 || candidates <= 0 || (!shared && !per_token) ||
        candidate_ids.ne[2] != 1 || candidate_ids.ne[3] != 1 || !candidate_ids.is_contiguous() ||
        !aligned_to(candidate_ids.data, 4)) {
        throw std::invalid_argument("linear_indexed_gather: invalid candidate ids");
    }
    if (logits.dtype != DType::FP32 || logits.ne[0] != candidates || logits.ne[1] != tokens ||
        logits.ne[2] != 1 || logits.ne[3] != 1 || !logits.is_contiguous() ||
        !aligned_to(logits.data, 16)) {
        throw std::invalid_argument("linear_indexed_gather: invalid logits");
    }
    const std::size_t weight_bytes = static_cast<std::size_t>(head.n) * head.k * 2U;
    if (overlaps(logits.data, logits.bytes(), hidden.data, hidden.bytes()) ||
        overlaps(logits.data, logits.bytes(), head.qdata, weight_bytes) ||
        overlaps(logits.data, logits.bytes(), candidate_ids.data, candidate_ids.bytes())) {
        throw std::invalid_argument("linear_indexed_gather: logits overlap an input");
    }
    (void)linear_indexed_gather_workspace_capacity_bytes(head.qtype, head.n, head.k, candidates,
                                                         tokens);
    detail::linear_indexed_gather_bf16_launch(hidden.data, head.qdata, candidate_ids.data,
                                              logits.data, head.n, head.k, candidates, tokens,
                                              shared ? 0 : candidates, execution.stream());
}

std::size_t linear_indexed_gather_topk_workspace_capacity_bytes(std::int32_t candidates,
                                                               std::int32_t tokens) {
    if (candidates <= 0 || tokens <= 0 || tokens > 65535) {
        throw std::invalid_argument("linear_indexed_gather topk workspace: unsupported extent");
    }
    WorkspaceLayoutBuilder layout;
    auto scope = layout.scope();
    (void)detail::allocate_linear_topk_workspace(layout, candidates, tokens, 16);
    return layout.peak_bytes();
}

void linear_indexed_gather_topk(const Tensor& logits, const Tensor& candidate_ids,
                                Tensor& top_ids, Tensor& top_scores, MemoryArena& workspace,
                                CudaExecutionView execution) {
    if (logits.device != execution.device() || candidate_ids.device != execution.device() ||
        top_ids.device != execution.device() || top_scores.device != execution.device() ||
        workspace.device() != execution.device()) {
        throw std::invalid_argument("linear_indexed_gather topk: operands must share the execution device");
    }
    const std::int32_t candidates = logits.ne[0];
    const std::int32_t tokens     = logits.ne[1];
    const bool shared             = candidate_ids.ne[1] == 1;
    const bool per_token          = candidate_ids.ne[1] == tokens;
    if (logits.dtype != DType::FP32 || candidates <= 0 || tokens <= 0 || tokens > 65535 ||
        logits.ne[2] != 1 || logits.ne[3] != 1 || !logits.is_contiguous() ||
        !aligned_to(logits.data, 16)) {
        throw std::invalid_argument("linear_indexed_gather topk: invalid logits");
    }
    if (candidate_ids.dtype != DType::I32 || candidate_ids.ne[0] != candidates ||
        (!shared && !per_token) || candidate_ids.ne[2] != 1 || candidate_ids.ne[3] != 1 ||
        !candidate_ids.is_contiguous() || !aligned_to(candidate_ids.data, 4)) {
        throw std::invalid_argument("linear_indexed_gather topk: invalid candidate ids");
    }
    if (top_ids.dtype != DType::I32 || top_scores.dtype != DType::FP32 || top_ids.ne[0] != 16 ||
        top_scores.ne[0] != 16 || top_ids.ne[1] != tokens || top_scores.ne[1] != tokens ||
        top_ids.ne[2] != 1 || top_scores.ne[2] != 1 || !top_ids.is_contiguous() ||
        !top_scores.is_contiguous() || !aligned_to(top_ids.data, 16) ||
        !aligned_to(top_scores.data, 16)) {
        throw std::invalid_argument("linear_indexed_gather topk: invalid top outputs");
    }
    if (overlaps(top_ids.data, top_ids.bytes(), logits.data, logits.bytes()) ||
        overlaps(top_scores.data, top_scores.bytes(), logits.data, logits.bytes()) ||
        overlaps(top_ids.data, top_ids.bytes(), candidate_ids.data, candidate_ids.bytes()) ||
        overlaps(top_scores.data, top_scores.bytes(), candidate_ids.data, candidate_ids.bytes()) ||
        overlaps(top_ids.data, top_ids.bytes(), top_scores.data, top_scores.bytes())) {
        throw std::invalid_argument("linear_indexed_gather topk: outputs overlap an input");
    }
    auto scratch = detail::allocate_linear_topk_workspace(workspace, candidates, tokens, 16);
    detail::linear_indexed_gather_partial_keys_launch(
        static_cast<const float*>(logits.data), static_cast<const std::int32_t*>(candidate_ids.data),
        static_cast<std::uint64_t*>(scratch.partial_keys.data), candidates, tokens,
        shared ? 0 : candidates, scratch.producer_groups, execution.stream());
    detail::linear_topk_merge_launch(scratch, top_ids, top_scores, execution.stream());
}

} // namespace ninfer::ops
