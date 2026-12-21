#include "models/muse_glimmer/execution/workspace.h"

#include "models/common/vocabulary.h"
#include "models/muse_glimmer/vision/execution.h"

#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/dynamic_grouped_conv.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_topk.h"
#include "ninfer/ops/packed_swiglu.h"
#include "ninfer/ops/sliding_window_attention.h"
#include "ninfer/ops/grouped_attention.h"
#include "ninfer/ops/sampling.h"

#include <algorithm>

namespace ninfer::models::muse_glimmer::execution {
namespace {

std::size_t linear_bytes(const ops::LinearProfile& p, int first, int last) {
    return ops::linear_workspace_capacity_bytes(p.qtype, p.n, p.k, p.policy, first, last);
}

void scratch(WorkspaceLayoutBuilder& a, std::size_t bytes) {
    if (!bytes) return;
    auto scope = a.scope();
    (void)a.alloc_bytes(bytes);
}

std::size_t main_body_bytes(const ModelProfile& p, int columns, bool decode) {
    WorkspaceLayoutBuilder a;
    (void)workspace::text(a, p.config.text, columns);
    if (decode) scratch(a, ops::grouped_attention_decode_workspace_bytes(columns));
    for (const auto& layer : p.text.layers) {
        for (const auto* proj : {&layer.qkvg, &layer.output, &layer.gate_up, &layer.down})
            scratch(a, linear_bytes(*proj, 1, columns));
        if (columns > 128 && layer.gate_up.qtype == QType::NVFP4_MUL &&
            layer.down.qtype == QType::NVFP4_MUL && ops::allows_a4(layer.gate_up.policy) &&
            ops::allows_a4(layer.down.policy)) {
            scratch(a, ops::gate_up_swiglu_down_workspace_bytes(columns, layer.gate_up.k,
                                                                layer.down.k));
        }
    }
    return a.peak_bytes();
}

std::size_t draft_bytes(const ModelProfile& p, const ExecutionShape& s) {
    const int steps = dimension(s.draft_tokens), batch = dimension(s.max_concurrency);
    const int width = steps + 1, cols = width * batch, masks = steps * batch;
    const auto& d = *p.dflash2;
    WorkspaceLayoutBuilder a;
    {
        auto scope  = a.scope();
        const int n = std::max(dimension(s.prefill_chunk), cols);
        (void)workspace::draft_context(a, n);
        scratch(a, linear_bytes(d.feature_projection, 1, n));
        for (const auto& l : d.layers) scratch(a, linear_bytes(l.context_kv, 1, n));
    }
    (void)workspace::draft_proposal(a, width, batch);
    scratch(a, ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(6656, 2, width, 1,
                                                                                  batch));
    for (const auto& l : d.layers)
        for (const auto* w : {&l.qkv, &l.output, &l.gate_up, &l.down})
            scratch(a, linear_bytes(*w, 2, cols));
    for (int b = 1; b <= batch; ++b)
        scratch(a, ops::sliding_window_attention_workspace_capacity_bytes(
                       {128, 32, 8}, 2048, ops::ContextBucket::M1, b, 2, width));
    (void)workspace::draft_selector(a, masks);
    scratch(a, linear_bytes(p.text.head, 1, masks));
    scratch(a, ops::vocabulary_top16_workspace_bytes(masks));
    scratch(a, linear_bytes(d.hidden_projection, 1, masks));
    scratch(a, ops::candidate_selector_path_workspace_capacity_bytes(
                   ops::CandidateSelectorInput::Candidates, 1, steps, 1, batch));
    return a.peak_bytes();
}

} // namespace

WorkspacePlan plan_workspace(const ModelProfile& p, const ExecutionShape& s, std::int32_t sm_count,
                             std::size_t vision_memory_budget) {
    WorkspacePlan out;
    const int chunk = dimension(s.prefill_chunk);
    out.prefill     = main_body_bytes(p, chunk, false);
    out.ordinary    = main_body_bytes(
        p, dimension(std::uint64_t(s.max_concurrency) * (s.draft_tokens + 1ULL)), true);

    const int head_cols =
        s.purpose == EnginePurpose::CausalScoring
            ? dimension(std::min(s.prefill_chunk, 1024U))
            : dimension(std::uint64_t(s.max_concurrency) * (s.draft_tokens + 1ULL));
    out.finish = linear_bytes(p.text.head, 1, head_cols);
    if (s.purpose == EnginePurpose::Generation) {
        out.finish = std::max(out.finish,
                              Vocabulary::workspace_bytes(dimension(p.local.vocabulary.size),
                                                          s.max_concurrency, Vocabulary::candidates,
                                                          ops::CandidateFormat::Keys, false));
    } else {
        // Scoring (fork readouts): logits, targets and logprobs [1+k, n], best ids and logprobs
        // [n]; then the head GEMM or the greedy best-token selection with its FP32 scratch.
        const int vocab = dimension(p.local.vocabulary.size);
        const int slots = dimension(1ULL + kMaximumCausalReferenceTokens);
        WorkspaceLayoutBuilder a;
        (void)a.alloc(DType::BF16, {vocab, head_cols});
        (void)a.alloc(DType::I32, {slots, head_cols});
        (void)a.alloc(DType::FP32, {slots, head_cols});
        (void)a.alloc(DType::I32, {head_cols});
        (void)a.alloc(DType::FP32, {head_cols});
        const auto greedy =
            Vocabulary::workspace_bytes(vocab, head_cols, Vocabulary::greedy_candidates,
                                        ops::CandidateFormat::KeysWithLse, false) +
            std::size_t(head_cols) * sizeof(float) + 256;
        (void)a.alloc_bytes(std::max(out.finish, greedy));
        out.finish = a.peak_bytes();
    }

    out.general_bytes = std::max({out.prefill, out.ordinary, out.finish});
    if (p.dflash2) out.general_bytes = std::max(out.general_bytes, draft_bytes(p, s));
    out.bytes = out.general_bytes;
    if (p.vision) {
        out.vision = vision::plan_resources(*p.config.vision, *p.vision, s.max_context,
                                            vision_memory_budget);
        out.bytes  = std::max(out.bytes, out.vision->encoder.workspace_bytes);
    }
    return out;
}

} // namespace ninfer::models::muse_glimmer::execution
