#include "models/muse_glimmer/program/internal.h"

#include "models/muse_glimmer/program/graph_inputs.h"

#include <stdexcept>

namespace ninfer::models::muse_glimmer::detail {
namespace {

ResidentTargetCapture bind_target(RankProgramImpl& p, ops::ContextBucketRange buckets,
                                  const execution::BatchView& main,
                                  const SubspaceLayerPlan* overlay_plan) {
    (void)buckets;
    const auto hidden = p.target_hidden(main);
    const std::optional<SubspaceLayerPlan> plan =
        overlay_plan ? std::optional<SubspaceLayerPlan>{*overlay_plan} : std::nullopt;
    ResidentTargetCapture capture;
    capture.body = [&p, main, hidden, plan](const ReadoutRecorder&, const GraphBody&,
                                            const GraphBody& head, const StreamSectionRecorder&) {
        p.begin_target(main, true);
        p.target_forward(main, hidden, plan ? &*plan : nullptr);
        head();
        p.timer.end_target(true);
    };
    capture.head = [&p, hidden, main] {
        p.project_head(hidden.view({hidden.ne[0], main.tokens * main.rows}));
    };
    return capture;
}

ProposalCapture bind_proposal(RankProgramImpl& p, ops::ContextBucketRange buckets,
                              const execution::BatchView& main, int steps) {
    (void)buckets;
    ProposalCapture capture;
    const auto inputs = p.proposal(main, steps);
    ReadoutCapture forward;
    forward.body = [&p, main, inputs](const ReadoutRecorder&) {
        execution::propose_dflash2(p.parameters, p.dflash2_execution(), main, inputs, p.cuda);
    };
    capture.steps.push_back({.forward = std::move(forward)});
    capture.prefix = [&p] {
        p.upload_region(p.frame.ingress, p.frame.ingress.bytes);
        p.timer.begin_draft(true);
    };
    capture.before_readback = [&p] { p.timer.end_draft(true); };
    capture.readback        = [&p, main, steps] { p.readback_proposal(main.rows, steps, true); };
    capture.drafts_ready    = [&p] { p.drafts_done.record_external(p.cuda.stream()); };
    capture.verify_ids      = [&p, main, steps] { p.prepare_verify(main, steps); };
    return capture;
}

GraphPreparationSample prepare_graph_suite(RankProgramImpl& p,
                                           std::unique_ptr<models::DecodeGraphSuite>& suite,
                                           GraphPreparationMode mode,
                                           const SubspaceLayerPlan* overlay_plan) {
    GraphPreparation observation(p.device, mode);
    p.graph_inputs = std::make_unique<GraphInputs>(p);
    p.graph_inputs->prepare();
    suite = std::make_unique<models::DecodeGraphSuite>(
        p.device, p.resources.workspace, p.shape.speculative, false, nullptr, nullptr);

    const auto buckets = ops::ContextBucketRange::through(p.shape.max_context);
    execution::BatchView main;
    DecodeGraphBindings bindings;
    bindings.stage = [&](const speculative::RoundRoute& route) {
        const int rows  = dimension(route.shape.rows);
        const int width = dimension(route.width);
        p.graph_inputs->set(rows, width, extent(route.head_columns));
        main = p.decode_batch(width, rows, p.shape.max_context);
        return TargetReplay{.bucket = buckets.last, .proposal = {.buckets = {&buckets.last, 1}}};
    };
    bindings.warmup_target = [&](const speculative::RoundRoute&) {
        p.execute_target(main, true, overlay_plan);
    };
    bindings.warmup_proposal = [&](const speculative::RoundRoute& route) {
        p.execute_proposal(main, extent(route.head_columns), buckets.last, false);
    };
    bindings.proposal = [&](const speculative::RoundRoute& route) {
        return bind_proposal(p, buckets, main, extent(route.head_columns));
    };
    bindings.decision = [&](const speculative::RoundRoute& route) {
        if (route.width > 1)
            p.accept_dflash2(main.rows, main.tokens, extent(route.head_columns));
        else
            p.sample(main.rows, SampleKind::NextToken);
        p.copy_result(main.rows, main.tokens);
    };
    bindings.target = [&](const speculative::RoundRoute& route) -> TargetCapture {
        auto capture     = bind_target(p, buckets, main, overlay_plan);
        capture.decision = [&, route] { bindings.decision(route); };
        return capture;
    };
    if (p.parameters.dflash2) {
        bindings.commit = [&](const speculative::RoundRoute&, const SectionRecorder&,
                              const SectionRecorder& counts) {
            p.execute_speculative_commit(main, true, counts);
        };
    }

    try {
        suite->prepare(*p.resources.plan.batches, *p.resources.plan.decode_routes, observation,
                       bindings);
        observation.checkpoint();
        p.graph_inputs.reset();
        return observation.sample();
    } catch (...) {
        p.device.synchronize();
        suite.reset();
        p.graph_inputs.reset();
        throw;
    }
}

} // namespace

GraphPreparationSample RankProgramImpl::prepare_graphs(GraphPreparationMode mode) {
    if (!resources.plan.use_cuda_graph || graphs) return {};
    if (mode == GraphPreparationMode::Complete) {
        prepare_graphs(GraphPreparationMode::Warmup);
        return prepare_graphs(GraphPreparationMode::Capture);
    }
    const auto result = prepare_graph_suite(*this, graphs, mode, nullptr);
    if (mode == GraphPreparationMode::Capture) {
        graph_memory.preparation_increment_bytes = result.increment_bytes;
        graph_memory.preparation_peak_bytes      = result.peak_bytes;
    } else {
        graphs.reset();
        graph_memory.warmup_increment_bytes = result.increment_bytes;
    }
    return result;
}

bool RankProgramImpl::needs_overlay_graph_refresh() const {
    if (!resources.plan.use_cuda_graph || !graphs || !parameters.overlays) return false;
    const auto required = parameters.overlays->subspace_layer_plan();
    if (!required.any_loaded) return false;
    return !overlay_graphs || !overlay_graph_plan || !overlay_graph_plan->covers(required);
}

void RankProgramImpl::prepare_overlay_graphs() {
    if (!needs_overlay_graph_refresh()) return;
    const auto required = parameters.overlays->subspace_layer_plan();
    device.synchronize();
    overlay_graphs.reset();
    overlay_graph_plan.reset();
    try {
        (void)prepare_graph_suite(*this, overlay_graphs, GraphPreparationMode::Capture, &required);
        overlay_graph_plan = required;
    } catch (...) {
        device.synchronize();
        overlay_graphs.reset();
        overlay_graph_plan.reset();
        graph_inputs.reset();
        throw;
    }
}

void RankProgramImpl::release_overlay_graphs_if_unused() {
    if (!overlay_graphs) return;
    const auto required = parameters.overlays ? parameters.overlays->subspace_layer_plan()
                                              : SubspaceLayerPlan{};
    if (required.any_loaded) return;
    device.synchronize();
    overlay_graphs.reset();
    overlay_graph_plan.reset();
}

void RankProgramImpl::release_graphs() {
    device.synchronize();
    overlay_graphs.reset();
    overlay_graph_plan.reset();
    graphs.reset();
    graph_inputs.reset();
}

} // namespace ninfer::models::muse_glimmer::detail
