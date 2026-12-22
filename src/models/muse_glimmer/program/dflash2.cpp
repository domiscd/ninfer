#include "models/muse_glimmer/program/internal.h"

#include "core/transfer.h"
#include "models/common/vocabulary.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <numeric>

namespace ninfer::models::muse_glimmer::detail {

execution::DFlash2Execution RankProgramImpl::dflash2_execution() {
    return {resources.states, resources.workspace};
}

Tensor RankProgramImpl::target_aux(const execution::BatchView& call, bool prefill) {
    if (!frame.dflash2) return {};
    const auto& reg = prefill ? frame.dflash2->prefill_aux : frame.dflash2->pending_aux;
    return resources.packed(reg, {reg.shape[0], reg.shape[1], call.tokens * call.rows});
}

execution::StateUpdate RankProgramImpl::target_update(const execution::BatchView& call) {
    if (call.tokens == 1) return execution::StepUpdate{};
    execution::RecordWindow records;
    records.base_slots  = row(frame.rows.snapshot_slots, call.rows);
    const auto& layouts = frame.dflash2->layers;
    records.layers.reserve(layouts.size());
    const auto chunk = [&](const TensorRegion& r) {
        return r.region.bytes
                   ? resources.packed(r, {r.shape[0], r.shape[1], call.tokens, call.rows})
                   : Tensor{};
    };
    for (const auto& l : layouts) records.layers.push_back({chunk(l.k), chunk(l.v)});
    return records;
}

execution::DFlash2Proposal RankProgramImpl::proposal(const execution::BatchView& main, int steps) {
    const auto& d = *frame.dflash2;
    const auto& g = frame.rows;
    const int b   = main.rows;
    return {row(g.anchors, b),
            row(g.base_positions, b),
            row(g.proposal_rows, b),
            row(g.proposal_columns, b),
            resources.packed(d.draft_ids, {steps, b}),
            resources.packed(d.draft_probabilities, {steps, b}),
            resources.packed(d.candidate_ids, {16, steps, b}),
            resources.packed(d.proposal_q, {16, steps, b}),
            static_cast<const ops::SamplingConfig*>(resources.tensor(*frame.sampling).data)};
}

void RankProgramImpl::prepare_verify(const execution::BatchView& main, int steps) {
    auto ids = main.ids, positions = main.positions;
    const auto input = proposal(main, steps);
    ops::prepare_verify_inputs(input.anchors, input.drafts, input.base_positions,
                               row(frame.rows.draft_extents, main.rows), ids, positions, cuda);
}

void RankProgramImpl::readback_proposal(int b, int steps, bool ids) {
    const auto& d    = *frame.dflash2;
    const auto& r    = ids ? d.draft_ids : d.draft_probabilities;
    const auto bytes = std::size_t(b) * steps * dtype_size(r.dtype);
    copy_bytes_async(host_output(r).subspan(0, bytes),
                     r.region.bind(resources.fixed()).subspan(0, bytes), cuda);
}

void RankProgramImpl::execute_proposal(const execution::BatchView& main, int steps,
                                       ops::ContextBucket bucket, bool readback) {
    upload_region(frame.ingress, frame.ingress.bytes);
    timer.begin_draft();
    execution::propose_dflash2(parameters, dflash2_execution(), main, proposal(main, steps), cuda);
    timer.end_draft();
    if (readback) readback_proposal(main.rows, steps, true);
    if (readback) drafts_done.record(cuda.stream());
    prepare_verify(main, steps);
}

void RankProgramImpl::prepare_speculative(const SpeculativeWork& work) {
    auto& f         = *compute;
    const auto& g   = *work.speculative;
    f.physical      = work.batch;
    f.tokens        = g.verify_width;
    const int steps = dimension(g.head_columns);
    prepare_inputs(work.rows, f.physical, f.tokens, work.draft_extents, steps);
    std::uint32_t visible = 0;
    for (std::size_t i = 0; i < work.rows.size(); ++i) {
        if (!work.draft_extents[i]) continue;
        const auto frontier       = work.rows[i].main_frontier;
        const auto proposal_steps = std::min(g.head_columns, shape.max_context - 1U - frontier);
        visible                   = std::max(visible, frontier + proposal_steps + 1U);
    }
    const auto draft_bucket = ops::select_context_bucket(visible);
    const bool readback     = !f.decision;
    const bool any_subspace = std::ranges::any_of(work.rows, [](const WorkRow& r) {
        return r.overlay.subspace_slot >= 0 && r.overlay.subspace_scale != 0.0F;
    });
    models::DecodeGraphSuite* suite = any_subspace ? overlay_graphs.get() : graphs.get();
    if (suite) {
        f.active_graphs          = suite;
        const auto& route        = f.graph_route.emplace(f.physical.shape, g.verify_width, 0,
                                                         g.head_columns, g.graph_entry);
        const auto target_bucket = ops::select_context_bucket(f.batch.max_visible_tokens);
        if (!readback) upload_sampling(/*pre_ingress=*/true);
        (void)f.active_graphs->start_target(
            route, {
                       .bucket   = target_bucket,
                       .head     = true,
                       .proposal = {.buckets = {&draft_bucket, 1}, .readback = readback},
                       .decision = !readback,
                   });
        if (!readback) {
            await_result();
            return;
        }
    } else {
        execute_proposal(f.batch, steps, draft_bucket, readback);
        execute_target(f.batch, true);
    }
    f.phase = ComputePhase::Decision;
    decide();
}

void RankProgramImpl::accept_dflash2(int b, int w, int steps) {
    const auto& io        = frame;
    const auto& d         = *io.dflash2;
    const int vocab       = dimension(parameters.profile->local.vocabulary.size);
    auto logits           = resources.packed(*io.logits, {vocab, w, b});
    auto ids              = resources.packed(*io.sampled_ids, {w, b});
    auto counts           = row(*io.output_counts, b);
    const auto drafts     = resources.packed(d.draft_ids, {steps, b});
    const auto candidates = resources.packed(d.candidate_ids, {16, steps, b});
    const auto q          = resources.packed(d.proposal_q, {16, steps, b});
    const auto extent     = std::min(steps, w - 1);
    const auto* configs =
        static_cast<const ops::SamplingConfig*>(resources.tensor(*io.sampling).data);
    Vocabulary{parameters.profile->local.vocabulary.begin, parameters.profile->public_tokens,
               resources.workspace, cuda}
        .accept_sparse(logits, configs, row(io.rows.valid_columns, b), row(io.rows.live_rows, b),
                       drafts.slice(0, 0, extent), candidates.slice(1, 0, extent),
                       q.slice(1, 0, extent), row(io.rows.draft_extents, b),
                       row(io.rows.base_positions, b), ids, counts);
    readback_proposal(b, steps, false);
}

} // namespace ninfer::models::muse_glimmer::detail
