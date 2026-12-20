#pragma once

#include "core/arena.h"
#include "core/paged_kv_storage.h"
#include "models/common/vision/resources.h"
#include "models/muse_glimmer/execution/profile.h"
#include "models/muse_glimmer/execution_shape.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::models::muse_glimmer::execution {

struct WorkspacePlan {
    std::size_t prefill       = 0;
    std::size_t ordinary      = 0;
    std::size_t finish        = 0;
    std::size_t general_bytes = 0;
    std::size_t bytes         = 0;
    std::optional<models::vision::Capacity> vision;
};

[[nodiscard]] WorkspacePlan plan_workspace(const ModelProfile&, const ExecutionShape&,
                                           std::int32_t sm_count, std::size_t vision_memory_budget);

namespace workspace {

struct TextBuffers {
    Tensor residual, norm, projected, qkvg, attended, gate_up, activated;
};

template <class Allocator>
TextBuffers text(Allocator& a, const TextConfig& c, int columns) {
    const auto matrix = [&](std::uint64_t n) {
        return a.alloc(DType::BF16, {dimension(n), columns});
    };
    const auto& g = c.full_attention;
    return {matrix(c.hidden),        matrix(c.hidden),
            matrix(c.hidden),        matrix(2 * (g.query_width() + g.kv_width())),
            matrix(g.query_width()), matrix(2 * c.intermediate),
            matrix(c.intermediate)};
}

struct ContextProjection {
    Tensor features, normalized, kv, key, value;
};

template <class Allocator>
ContextProjection draft_context(Allocator& a, int cols) {
    return {a.alloc(DType::BF16, {6656, cols}), a.alloc(DType::BF16, {6656, cols}),
            a.alloc(DType::BF16, {2048, cols}), a.alloc(DType::BF16, {128, 8, cols}),
            a.alloc(DType::BF16, {128, 8, cols})};
}

struct ProposalBuffers {
    Tensor ids, positions, residual, prepared, delta, projected;
    Tensor packed, query, key, value, attended;
    Tensor activated;
};

template <class Allocator>
ProposalBuffers draft_proposal(Allocator& a, int w, int b) {
    const int cols = w * b;
    return {a.alloc(DType::I32, {w, b}),           a.alloc(DType::I32, {w, b}),
            a.alloc(DType::BF16, {6656, w, b}),    a.alloc(DType::BF16, {6656, w, b}),
            a.alloc(DType::BF16, {416, 2, w, b}),  a.alloc(DType::BF16, {6656, w, b}),
            a.alloc(DType::BF16, {39936, cols}),   a.alloc(DType::BF16, {128, 32, w, b}),
            a.alloc(DType::BF16, {128, 8, w, b}),  a.alloc(DType::BF16, {128, 8, w, b}),
            a.alloc(DType::BF16, {128, 32, w, b}), a.alloc(DType::BF16, {19968, cols})};
}

struct SelectorBuffers {
    Tensor hidden, scores, projection, logits;
};

template <class Allocator>
SelectorBuffers draft_selector(Allocator& a, int cols) {
    return {a.alloc(DType::BF16, {6656, cols}), a.alloc(DType::FP32, {16, cols}),
            a.alloc(DType::BF16, {256, cols}), a.alloc(DType::BF16, {202112, cols})};
}

} // namespace workspace
} // namespace ninfer::models::muse_glimmer::execution
