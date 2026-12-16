#include "models/qwen4_exp/program/internal.h"

#include "core/decode_graph.h"
#include "core/nvtx.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <array>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>

namespace ninfer::models::qwen4_exp::detail {

namespace {

auto capture_readout(execution::QsaReadout call,
                     void (execution::QsaReadout::*execute)(ops::ContextBucket, CudaExecutionView)
                         const) {
    return [call = std::move(call), execute](ops::ContextBucket bucket, CudaExecutionView cuda) {
        (call.*execute)(bucket, cuda);
    };
}

void bind_qsa(std::vector<ContextBucketBinding>& bindings, DeviceContext& device,
              ops::ContextBucketRange buckets, const execution::QsaReadout& call) {
    const int sms = device.multiprocessor_count();
    bindings.push_back({buckets, [call](auto b) { return call.index_profile(b); },
                        capture_readout(call, &execution::QsaReadout::indexer)});
    bindings.push_back({buckets, [call, sms](auto b) { return call.attention_profile(b, sms); },
                        capture_readout(call, &execution::QsaReadout::attention)});
}

void record_qsa(const ReadoutRecorder& record, const execution::QsaReadout& expected,
                const execution::QsaReadout& actual) {
    if (expected.query.data != actual.query.data || expected.output.data != actual.output.data ||
        expected.scratch.data != actual.scratch.data)
        throw std::logic_error("Qwen4Exp Graph readout binding differs from execution layout");
    record(capture_readout(actual, &execution::QsaReadout::indexer));
    record(capture_readout(actual, &execution::QsaReadout::attention));
}

ReadoutCapture bind_mtp_step(RankProgramImpl& p, ops::ContextBucketRange buckets,
                             std::uint32_t step, int batch) {
    auto run        = p.draft_run(step, batch, p.shape.max_context);
    const auto call = run.local_qsa().readout(buckets);
    ReadoutCapture capture;
    bind_qsa(capture.readouts, p.device, buckets, call);
    capture.body = [&p, step, batch, call](const ReadoutRecorder& record) {
        p.draft_forward(step, batch, p.shape.max_context, [&](const execution::QsaReadout& actual) {
            record_qsa(record, call, actual);
        });
    };
    return capture;
}

ReadoutCapture bind_dflash(RankProgramImpl& p, ops::ContextBucketRange buckets, int batch,
                           int steps) {
    ReadoutCapture capture;
    if (p.shape.lookup_min_match) {
        capture.body = [&p, batch, buckets, steps](const ReadoutRecorder&) {
            const auto stream          = p.cuda.stream();
            const auto run_drafter     = create_graph_conditional_handle(stream, 1);
            const auto run_lookup_only = create_graph_conditional_handle(stream, 0);
            const auto& d              = *p.resources.buffers().dflash;
            launch_prepare_dflash2_proposal_branch(
                static_cast<const std::int32_t*>(p.device_tensor(d.skip_proposal).data),
                run_drafter, run_lookup_only, p.cuda);
            append_graph_conditional_if(stream, run_drafter, [&p, batch, buckets, steps] {
                p.dflash_forward(batch, buckets.last, steps);
            });
            append_graph_conditional_if(stream, run_lookup_only, [&p, batch, steps] {
                p.dflash2_lookup_bypass(batch, steps);
            });
        };
        return capture;
    }
    std::vector<execution::DraftReadout> expected;
    {
        auto run = p.dflash_run(batch, buckets.last, steps);
        for (std::uint32_t layer = 0; layer < p.parameters.draft->layers.size(); ++layer) {
            const auto call = run.bind_attention(layer);
            expected.push_back(call);
            capture.readouts.push_back({buckets, [call](auto b) { return call.profile(b); },
                                        [call](auto b, auto cuda) { call.execute(b, cuda); }});
        }
    }
    capture.body = [&p, batch, buckets, steps,
                    expected = std::move(expected)](const ReadoutRecorder& record) {
        std::size_t next = 0;
        p.dflash_forward(batch, buckets.last, steps, [&](const execution::DraftReadout& call) {
            const auto& bound = expected.at(next++);
            if (bound.query.data != call.query.data || bound.output.data != call.output.data ||
                bound.scratch.data != call.scratch.data)
                throw std::logic_error(
                    "Qwen4Exp DFlash2 Graph readout binding differs from execution");
            record([call](auto b, auto cuda) { call.execute(b, cuda); });
        });
    };
    return capture;
}

ProposalCapture bind_proposal(RankProgramImpl& p, ops::ContextBucketRange buckets,
                              const speculative::RoundRoute& route) {
    const int batch = dimension(route.shape.rows);
    const int width = dimension(route.width);
    ProposalCapture capture;
    capture.prefix = [&p, batch] {
        if (p.host_ple) p.gpu_timer.begin_draft(true);
        p.install_decode(batch);
        if (!p.host_ple) p.gpu_timer.begin_draft(true);
    };
    if (!p.host_ple) capture.before_readback = [&p] { p.gpu_timer.end_draft(true); };
    if (p.parameters.draft) {
        const auto steps = dimension(route.head_columns);
        auto& binding    = capture.steps.emplace_back();
        binding.forward  = bind_dflash(p, buckets, batch, steps);
        if (p.host_ple) {
            capture.handoff_stream = p.resources.ple_transfer().stream();
            binding.handoff = [&p, ids = p.draft_proposals(batch, steps)](std::uint32_t slot,
                                                                          CudaExecutionView cuda) {
                p.host_ple->capture_append_block(slot, ids, cuda);
            };
            capture.before_readback = [&p] { p.gpu_timer.end_draft(true); };
        }
        return capture;
    }
    if (p.host_ple) capture.handoff_stream = p.resources.ple_transfer().stream();
    for (std::uint32_t step = 0; step < route.mtp_steps; ++step) {
        auto& binding   = capture.steps.emplace_back();
        binding.forward = bind_mtp_step(p, buckets, step, batch);
        if (p.host_ple)
            binding.handoff = [&p, ids = p.draft_output_ids(step, batch),
                               step](std::uint32_t slot, CudaExecutionView cuda) {
                p.host_ple->capture_append(slot, ids, step, cuda);
            };
    }
    capture.verify_ids = [&p, batch, width] {
        p.prepare_verify_ids(p.resources.main_batch(width, batch, 1),
                             dimension(p.shape.draft_tokens));
        if (p.host_ple) p.gpu_timer.end_draft(true);
    };
    if (p.shape.lookup_min_match)
        capture.lookup = [&p, batch, width] { p.replay_lookup(batch, width - 1); };
    return capture;
}

execution::TextRun main_run(RankProgramImpl& p, execution::BatchView batch, CudaExecutionView cuda,
                            moe::Schedule* experts = nullptr,
                            const OverlayGraphPlan* overlay_plan = nullptr) {
    auto& r            = p.resources;
    const auto records = r.main_records(batch.tokens, batch.batch);
    const bool with_subspace = overlay_plan && overlay_plan->subspace.any_loaded;
    const bool with_lora     = overlay_plan && overlay_plan->lora.any_loaded;
    const auto* subspace_slots =
        with_subspace && p.parameters.model.overlays()
            ? p.parameters.model.overlays()->subspace_device_slots()
            : nullptr;
    const auto* lora_slots =
        with_lora && p.parameters.model.overlays()
            ? p.parameters.model.overlays()->lora_device_slots()
            : nullptr;
    const Tensor overlay_masks =
        with_subspace ? r.tensor(r.buffers().overlay_expert_masks) : Tensor{};
    const execution::TextExecution execution{r.workspace,
                                             *r.states,
                                             *r.main,
                                             experts,
                                             records.keys,
                                             records.coordinates,
                                             records.ple,
                                             p.route_trace ? &*p.route_trace : nullptr,
                                             p.parallel ? &*p.parallel : nullptr,
                                             p.parallel && !p.host_ple ? &p.ple_ready : nullptr,
                                             {},
                                             HiddenStateTapPoint::PostLayer,
                                             p.draft_features(batch),
                                             subspace_slots,
                                             overlay_masks,
                                             with_subspace,
                                             with_subspace ? overlay_plan->subspace
                                                           : SubspaceLayerPlan{},
                                             lora_slots,
                                             with_lora,
                                             with_lora ? overlay_plan->lora : LoraLayerPlan{}};
    execution::StateUpdate update = execution::StepUpdate{};
    if (batch.tokens > 1) update.emplace<execution::VerifyRecords>(r.replay(batch.tokens).records);
    return execution::TextRun(p.parameters, execution, batch, update, cuda);
}

execution::TextOutputs main_outputs(RankProgramImpl& p, execution::BatchView batch) {
    auto& r        = p.resources;
    const auto& io = r.buffers();
    const auto& c  = p.parameters.profile->config.text;
    execution::TextOutputs output{
        r.packed(io.pending_sample, {dimension(c.hidden), batch.tokens, batch.batch}), {}};
    if (io.pending_conditioning)
        output.conditioning = r.packed(*io.pending_conditioning,
                                       {dimension(c.residual_width()), batch.tokens, batch.batch});
    return output;
}

GraphBody bind_head(RankProgramImpl& p, execution::BatchView batch, const Tensor& sample) {
    auto& r           = p.resources;
    const int columns = batch.tokens * batch.batch;
    auto logits =
        r.packed(*r.buffers().logits, {dimension(p.parameters.profile->local.vocabulary), columns});
    return [&p, hidden = sample.view({sample.ne[0], columns}), logits]() mutable {
        execution::project_head(hidden, p.parameters.text.head, logits, p.resources.workspace,
                                p.cuda);
    };
}

void consume_host_ple(RankProgramImpl& p, execution::TextRun& run, execution::BatchView batch,
                      std::uint32_t slot, cudaStream_t stream) {
    const auto ple = p.resources.ple_upload->binding(slot, batch.tokens, batch.batch);
    ple.ready.wait_external(stream);
    run.consume_ple(ple.values);
    ple.consumed.record_external(stream);
}

void resident_layers(RankProgramImpl& p, execution::TextRun& run, std::size_t begin,
                     std::size_t end, const execution::QsaSubmit& submit,
                     const SectionRecorder& gdn_policy = {}) {
    for (auto layer = begin; layer < end; ++layer) {
        if (gdn_policy && std::holds_alternative<execution::GdnParameters>(
                              p.parameters.text.layers[layer].mixer))
            gdn_policy([&] { run.mixer(layer, submit); });
        else
            run.mixer(layer, submit);
        run.resident_moe(layer);
        run.combine(layer);
    }
}

void resident_prefix(RankProgramImpl& p, execution::TextRun& run, std::size_t boundary,
                     const execution::QsaSubmit& submit, const SectionRecorder& gdn_policy = {}) {
    run.stem();
    resident_layers(p, run, 0, boundary, submit, gdn_policy);
}

void resident_suffix(RankProgramImpl& p, execution::TextRun& run, execution::BatchView batch,
                     std::size_t boundary, execution::TextOutputs output,
                     const execution::QsaSubmit& submit, const GraphBody& head,
                     const SectionRecorder& gdn_policy = {}) {
    resident_layers(p, run, boundary, p.parameters.text.layers.size(), submit, gdn_policy);
    run.finish(output);
    if (!p.parameters.mtp && !p.parameters.draft && batch.tokens == 1) {
        auto sample = output.sample.view({output.sample.ne[0], batch.batch});
        ops::scatter(sample, p.resources.states->sample_hidden(batch.destination_offsets),
                     batch.live_rows, p.cuda);
    }
    head();
}

ResidentTargetCapture bind_resident(RankProgramImpl& p, ops::ContextBucketRange buckets,
                                    execution::BatchView batch,
                                    const speculative::RoundRoute& route,
                                    const OverlayGraphPlan* overlay_plan = nullptr) {
    ResidentTargetCapture capture;
    // Do not mutate captured kernel nodes via cudaGraphExecUpdate at replay time: on Windows WDDM
    // CUDA 13.3 updating graphs that contain switchable sections / conditional nodes breaks
    // batch<=2 replay (egress stops updating). Stream-level L2 persistence is still applied in
    // prepare_main() via apply_gdn_l2_persistence().
    auto gdn_policy = std::make_shared<SectionRecorder>();
    const std::optional<OverlayGraphPlan> plan =
        overlay_plan ? std::optional<OverlayGraphPlan>{*overlay_plan} : std::nullopt;
    const bool host_handoff = p.host_ple != nullptr;
    const bool split        = host_handoff && (batch.tokens > 1 || !p.is_host_ram_ple());
    const auto boundary     = p.parameters.profile->config.text.ple.layer;
    const int dflash_steps =
        route.head_columns ? dimension(route.head_columns) : dimension(p.shape.draft_tokens);
    std::vector<execution::QsaReadout> expected, prefix_expected;
    if (split) capture.prefix.emplace().layers = boundary;
    {
        // The fused proposal and target reuse workspace. Bind the target without holding its
        // arena scope while the suite records the proposal.
        auto run = main_run(p, batch, p.cuda, nullptr, plan ? &*plan : nullptr);
        for (std::uint32_t layer = 0; layer < p.parameters.text.layers.size(); ++layer) {
            if (!std::holds_alternative<execution::QsaParameters>(
                    p.parameters.text.layers[layer].mixer))
                continue;
            const auto call   = run.local_qsa(layer).readout(buckets);
            const bool prefix = split && layer < boundary;
            (prefix ? prefix_expected : expected).push_back(call);
            bind_qsa(prefix ? capture.prefix->forward.readouts : capture.readouts, p.device,
                     buckets, call);
        }
    }
    if (split) {
        capture.prefix->forward.body = [&p, batch, boundary, dflash_steps, gdn_policy, plan,
                                        expected = std::move(prefix_expected)](
                                           const ReadoutRecorder& record) {
            p.gpu_timer.begin_target(true);
            if (batch.tokens == 1)
                p.install_decode(batch.batch);
            else if (p.parameters.draft)
                p.prepare_verify_ids(batch, dflash_steps);
            auto run         = main_run(p, batch, p.cuda, nullptr, plan ? &*plan : nullptr);
            std::size_t next = 0;
            resident_prefix(
                p, run, boundary,
                [&](const execution::QsaReadout& actual) {
                    record_qsa(record, expected.at(next++), actual);
                },
                *gdn_policy);
        };
    }
    if (host_handoff)
        capture.handoff = [&p, batch, plan](std::uint32_t slot, CudaExecutionView cuda) {
            auto run = main_run(p, batch, cuda, nullptr, plan ? &*plan : nullptr);
            consume_host_ple(p, run, batch, slot, cuda.stream());
        };
    const auto output = main_outputs(p, batch);
    capture.head      = bind_head(p, batch, output.sample);
    capture.body      = [&p, batch, output, split, host_handoff, boundary, dflash_steps, gdn_policy,
                    plan, expected = std::move(expected)](
                       const ReadoutRecorder& record, const GraphBody& handoff,
                       const GraphBody& head, const StreamSectionRecorder& readback) {
        const bool verify = batch.tokens > 1;
        if (!split) {
            if (!verify) p.install_decode(batch.batch);
            p.gpu_timer.begin_target(true);
            if (!host_handoff) {
                if (verify && p.parameters.draft) p.prepare_verify_ids(batch, dflash_steps);
                p.prepare_device_ple(batch, verify, readback);
            }
        }
        auto run          = main_run(p, batch, p.cuda, nullptr, plan ? &*plan : nullptr);
        std::size_t next  = 0;
        const auto submit = [&](const execution::QsaReadout& actual) {
            record_qsa(record, expected.at(next++), actual);
        };
        if (!split) resident_prefix(p, run, boundary, submit, *gdn_policy);
        if (host_handoff) {
            handoff();
        } else {
            p.ple_ready.wait(p.cuda.stream());
            run.consume_ple(p.device_embedding(batch.tokens, batch.batch));
        }
        resident_suffix(p, run, batch, boundary, output, submit, head, *gdn_policy);
        p.gpu_timer.end_target(true);
    };
    return capture;
}

OffloadedTargetCapture bind_offloaded(RankProgramImpl& p, ops::ContextBucketRange buckets,
                                      execution::BatchView batch,
                                      const speculative::RoundRoute& route) {
    const auto geometry =
        moe::decode_geometry(*p.resources.plan.batches, batch.batch, batch.tokens);
    // The suite owns the schedule activity during replay. Keep the activation binding alive
    // only for the synchronous capture of the prefix, layers, hook, and suffix.
    auto run          = std::make_shared<execution::TextRun>(main_run(p, batch, p.cuda));
    const auto output = main_outputs(p, batch);
    const int dflash_steps =
        route.head_columns ? dimension(route.head_columns) : dimension(p.shape.draft_tokens);
    OffloadedTargetCapture capture{.output          = run->block_output(),
                                   .physical_tokens = geometry.physical_tokens};
    capture.prefix = [&p, batch, run, dflash_steps] {
        if (batch.tokens == 1)
            p.install_decode(batch.batch);
        else if (p.parameters.draft)
            p.prepare_verify_ids(batch, dflash_steps);
        if (!p.host_ple) {
            p.gpu_timer.begin_target(true);
            p.prepare_device_ple(batch, batch.tokens > 1);
        }
        run->stem();
    };
    for (std::uint32_t i = 0; i < p.parameters.text.layers.size(); ++i) {
        const auto& layer = p.parameters.text.layers[i];
        ReadoutCapture mixer;
        if (std::holds_alternative<execution::QsaParameters>(layer.mixer)) {
            const auto call = run->local_qsa(i).readout(buckets);
            bind_qsa(mixer.readouts, p.device, buckets, call);
            mixer.body = [run, i, call](const ReadoutRecorder& record) {
                run->mixer(i, [&](const execution::QsaReadout& actual) {
                    record_qsa(record, call, actual);
                });
            };
        } else {
            mixer.body = [run, i](const ReadoutRecorder&) { run->mixer(i); };
        }
        capture.layers.emplace_back(
            OffloadedLayerCapture{layer.moe.bank, geometry, std::move(mixer),
                                  [run](const moe::GpuCall& call) { run->gpu_moe(call); },
                                  [run, i] { run->combine(i); }});
    }
    capture.hook = InterLayerHookCapture{
        p.parameters.profile->config.text.ple.layer,
        [&p, run, batch](std::uint32_t slot, CudaExecutionView cuda) {
            consume_host_ple(p, *run, batch, slot, cuda.stream());
        }};
    capture.suffix = [run, output] { run->finish(output); };
    capture.head   = bind_head(p, batch, output.sample);
    return capture;
}

void warmup_readouts(RankProgramImpl& p, GraphInputs& inputs, ops::ContextBucketRange buckets,
                     const speculative::RoundRoute& route) {
    const int rows  = dimension(route.shape.rows);
    const int width = dimension(route.width);
    buckets.for_each([&](ops::ContextBucket bucket) {
        const auto visible = std::min(p.shape.max_context, ops::context_bucket_tokens(bucket));
        const auto batch   = p.resources.main_batch(width, rows, visible);
        inputs.batch(batch, visible);
        {
            auto run = main_run(p, batch, p.cuda);
            for (std::uint32_t layer = 0; layer < p.parameters.text.layers.size(); ++layer)
                if (std::holds_alternative<execution::QsaParameters>(
                        p.parameters.text.layers[layer].mixer))
                    run.local_qsa(layer).execute();
        }
        if (route.head_columns) {
            inputs.stage_proposal(batch, route.verification_limit(p.shape.speculative_backend),
                                  visible);
            auto draft = p.dflash_run(rows, bucket, dimension(route.head_columns));
            draft.stem();
            for (std::uint32_t layer = 0; layer < p.parameters.draft->layers.size(); ++layer)
                draft.attention(layer);
        }
        const auto& io = p.resources.buffers();
        for (std::uint32_t step = 0; step < route.mtp_steps; ++step) {
            inputs.batch(p.resources.mtp_batch(io.mtp->draft_steps[step], 1, rows, visible),
                         visible);
            auto run = p.draft_run(step, rows, visible);
            run.local_qsa().execute();
        }
    });
}

void warmup_target(RankProgramImpl& p, execution::BatchView batch, int dflash_steps,
                   const OverlayGraphPlan* overlay_plan = nullptr) {
    const bool verify = batch.tokens > 1;
    if (!verify)
        p.install_decode(batch.batch);
    else if (p.parameters.draft)
        p.prepare_verify_ids(batch, dflash_steps);
    if (!p.host_ple) {
        p.gpu_timer.begin_target();
        p.prepare_device_ple(batch, verify);
    }
    auto run = main_run(p, batch, p.cuda, p.resources.experts.get(), overlay_plan);
    const auto output = main_outputs(p, batch);
    const auto head   = bind_head(p, batch, output.sample);
    const auto ple    = [&] {
        if (p.host_ple) {
            run.consume_ple(p.resources.ple_upload->device_slot(0, batch.tokens, batch.batch));
        } else {
            p.ple_ready.wait(p.cuda.stream());
            run.consume_ple(p.device_embedding(batch.tokens, batch.batch));
        }
    };
    if (p.resources.experts) {
        run.stem();
        for (std::uint32_t layer = 0; layer < p.parameters.text.layers.size(); ++layer) {
            if (layer == p.parameters.profile->config.text.ple.layer) ple();
            while (!run.advance_layer(layer)) std::this_thread::yield();
        }
        run.finish(output);
        head();
    } else {
        const auto boundary = p.parameters.profile->config.text.ple.layer;
        resident_prefix(p, run, boundary, {});
        ple();
        resident_suffix(p, run, batch, boundary, output, {}, head);
    }
    if (!p.host_ple) p.gpu_timer.end_target();
}

void prefill_graph_body(RankProgramImpl& p, const PackedInputLayout& layout,
                        const execution::BatchView& batch,
                        const ops::RaggedSequenceView& ragged) {
    const auto& io = p.resources.buffers();
    p.prepare_packed_device_ple(layout, batch, ragged);
    const execution::TextExecution execution{p.resources.workspace,
                                             *p.resources.states,
                                             *p.resources.main,
                                             nullptr,
                                             {},
                                             {},
                                             {},
                                             p.route_trace ? &*p.route_trace : nullptr,
                                             nullptr,
                                             nullptr,
                                             {},
                                             HiddenStateTapPoint::PostLayer,
                                             p.draft_features(batch),
                                             nullptr,
                                             {},
                                             false,
                                             {},
                                             nullptr,
                                             false,
                                             {}};
    auto sample = p.device_tensor(io.prefill_sample).slice(1, 0, batch.tokens);
    Tensor conditioning;
    if (p.parameters.mtp && io.prefill_conditioning) {
        conditioning = p.device_tensor(*io.prefill_conditioning).slice(1, 1, batch.tokens);
    }
    {
        execution::TextRun run(p.parameters, execution, batch,
                               execution::PackedPrefillState{ragged}, p.cuda);
        run.stem();
        for (std::uint32_t layer = 0; layer < p.parameters.text.layers.size(); ++layer) {
            if (layer == p.parameters.profile->config.text.ple.layer) {
                p.ple_ready.wait(p.cuda.stream());
                run.consume_ple(p.device_embedding(batch.tokens, 1));
            }
            run.mixer(layer);
            run.resident_moe(layer);
            run.combine(layer);
        }
        run.finish({sample, conditioning});
    }
    ops::scatter_ragged_last_columns(sample.slice(1, 0, batch.tokens), ragged,
                                     p.resources.states->sample_hidden(batch.destination_offsets),
                                     p.cuda);
}

struct PrefillWarmupKey {
    int device_index          = -1;
    std::uint32_t width       = 0;
    ops::ContextBucket bucket = ops::ContextBucket::K2;
    auto operator<=>(const PrefillWarmupKey&) const = default;
};

std::mutex g_prefill_warmup_mutex;
std::set<PrefillWarmupKey> g_prefill_warmed;

bool prefill_warmup_done(PrefillWarmupKey key) {
    std::lock_guard lock(g_prefill_warmup_mutex);
    return g_prefill_warmed.contains(key);
}

void mark_prefill_warmup_done(PrefillWarmupKey key) {
    std::lock_guard lock(g_prefill_warmup_mutex);
    g_prefill_warmed.insert(key);
}

void warmup_prefill_width(RankProgramImpl& p, std::uint32_t width) {
    const auto device_index   = p.device.device().index();
    const auto& io            = p.resources.buffers();
    const auto layout         = packed_input_view(*io.packed_main, dimension(width), 1);
    const auto warmup_buckets = prefill_graph_warmup_buckets(width, p.shape.max_context);
    for (const auto bucket : warmup_buckets) {
        const PrefillWarmupKey key{device_index, width, bucket};
        if (prefill_warmup_done(key)) continue;
        const auto visible = std::min(p.shape.max_context, ops::context_bucket_tokens(bucket));
        ops::RaggedSequenceView ragged;
        const auto batch = p.graph_inputs->stage_packed_prefill(width, visible, ragged);
        prefill_graph_body(p, layout, batch, ragged);
        p.resources.synchronize();
        mark_prefill_warmup_done(key);
    }
}

GraphPreparationSample prepare_graph_suite(RankProgramImpl& p,
                                           std::unique_ptr<models::DecodeGraphSuite>& suite,
                                           GraphPreparationMode mode,
                                           const OverlayGraphPlan* overlay_plan) {
    nvtx::ScopedRange range(nvtx::Name::CudaGraphPrepare, nvtx::Category::Graph);
    p.apply_gdn_l2_persistence(std::nullopt);
    GraphPreparation observation(p.device, mode);
    p.graph_inputs = std::make_unique<GraphInputs>(p);
    p.graph_inputs->prepare();
    const auto speculative = p.shape.speculative_backend;

    // Warm up overlay kernels (subspace/Split3 and lora_residual_add) across active MoE token
    // regimes before CUDA Graph capture so lazy module loading / TMA descriptors are initialized
    // outside stream capture.
    if (overlay_plan && overlay_plan->any_loaded() && observation.capturing()) {
        const auto warmup_shape = [&](std::uint32_t rows, std::uint32_t width,
                                      std::uint32_t depth, int head_columns) {
            p.resources.select_batch(rows);
            auto b            = p.resources.main_batch(width, rows, p.shape.max_context);
            const auto active = p.resources.plan.batches->minimum_rows(rows);
            if (width > 1) {
                p.graph_inputs->stage_proposal(b, depth, p.shape.max_context);
                b.active_tokens = active * (std::min(depth, p.shape.max_context - 1) + 1);
                if (!p.parameters.draft)
                    p.prepare_verify_ids(b, dimension(p.shape.draft_tokens));
            } else {
                p.graph_inputs->batch(b, p.shape.max_context);
                p.graph_inputs->stage();
                b.active_tokens = active;
            }
            warmup_target(p, b, head_columns, overlay_plan);
        };
        const auto& shapes = p.resources.plan.batches->graph_shapes();
        if (!shapes.empty()) {
            const auto first_rows = shapes.front().rows;
            warmup_shape(first_rows, 1, 0, 0);
            if (speculative != SpeculativeBackend::None) {
                const auto warmup_widest = [&](PhysicalBatchShape shape_entry) {
                    const auto entries = p.resources.plan.decode_routes->at(shape_entry);
                    const speculative::RoundRoute* best = nullptr;
                    for (const auto& entry : entries) {
                        if (entry.width > 1 && (!best || entry.width > best->width)) best = &entry;
                    }
                    if (best) {
                        const auto depth = best->verification_limit(speculative);
                        warmup_shape(shape_entry.rows, best->width, depth,
                                     dimension(best->head_columns));
                    }
                };
                warmup_widest(shapes.front());
                if (shapes.back().rows != first_rows) warmup_widest(shapes.back());
            }
            p.resources.synchronize();
        }
    }

    suite = std::make_unique<models::DecodeGraphSuite>(
        p.device, p.resources.workspace, speculative, p.host_ple != nullptr,
        p.parallel ? &*p.parallel : nullptr, p.resources.experts.get());

    const auto buckets = ops::ContextBucketRange::through(p.shape.max_context);
    execution::BatchView main;
    std::vector<ops::ContextBucket> draft_buckets;
    DecodeGraphBindings bindings;
    bindings.fuse_mtp_prefix =
        speculative == SpeculativeBackend::Mtp && !p.resources.experts && p.is_host_ram_ple();
    bindings.stage = [&](const speculative::RoundRoute& route) {
        const auto rows   = route.shape.rows, width = route.width;
        const bool verify = width > 1;
        p.resources.select_batch(rows);
        if (!observation.capturing() &&
            (!verify || p.parameters.draft || route.mtp_steps == p.shape.draft_tokens))
            warmup_readouts(p, *p.graph_inputs, buckets, route);
        main              = p.resources.main_batch(width, rows, p.shape.max_context);
        const auto active = p.resources.plan.batches->minimum_rows(rows);
        if (verify) {
            const auto depth = route.verification_limit(speculative);
            p.graph_inputs->stage_proposal(main, depth, p.shape.max_context);
            main.active_tokens =
                active * (p.parameters.draft && p.shape.max_context <= p.shape.draft_tokens
                              ? 1U
                              : std::min(depth, p.shape.max_context - 1) + 1);
        } else {
            if (speculative == SpeculativeBackend::Mtp)
                p.graph_inputs->batch(
                    p.resources.mtp_batch(p.resources.buffers().mtp->draft_steps[0], 1, rows,
                                          p.shape.max_context),
                    p.shape.max_context);
            p.graph_inputs->batch(main, p.shape.max_context);
            p.graph_inputs->stage();
            main.active_tokens = active;
        }
        if (p.parameters.draft ||
            (p.parameters.mtp && (!verify || route.mtp_steps == p.shape.draft_tokens)))
            p.graph_inputs->stage_commit(rows, width);
        draft_buckets.assign(route.head_columns ? 1U : route.mtp_steps, buckets.last);
        const auto slot = p.host_ple ? std::optional<std::uint32_t>{0} : std::nullopt;
        return TargetReplay{.bucket        = buckets.last,
                            .slot          = slot,
                            .readback      = verify && !p.host_ple,
                            .active_tokens = dimension(main.active_tokens),
                            .proposal      = {.buckets = draft_buckets, .slot = slot}};
    };
    bindings.warmup_proposal = [&](const speculative::RoundRoute& route) {
        p.install_decode(main.batch);
        if (!p.host_ple) p.gpu_timer.begin_draft();
        if (p.parameters.draft) {
            const auto steps = dimension(route.head_columns);
            if (p.shape.lookup_min_match) p.dflash2_lookup_bypass(main.batch, steps);
            p.dflash_forward(main.batch, buckets.last, steps);
        } else {
            for (std::uint32_t step = 0; step < route.mtp_steps; ++step)
                p.draft_forward(step, main.batch, p.shape.max_context);
            p.prepare_verify_ids(main, dimension(p.shape.draft_tokens));
        }
        if (!p.host_ple) p.gpu_timer.end_draft();
    };
    bindings.warmup_target = [&](const speculative::RoundRoute& route) {
        const auto steps =
            route.head_columns ? dimension(route.head_columns) : dimension(p.shape.draft_tokens);
        warmup_target(p, main, steps, overlay_plan);
    };
    bindings.proposal = [&](const speculative::RoundRoute& route) {
        return bind_proposal(p, buckets, route);
    };
    bindings.decision = [&](const speculative::RoundRoute& route) {
        const bool verify = route.width > 1;
        if (verify)
            p.accept_forward(main.batch, main.tokens, dimension(route.head_columns));
        else
            p.sample_forward(main.batch, false);
        p.copy_sample_result(main.batch, verify);
    };
    bindings.target = [&](const speculative::RoundRoute& route) -> TargetCapture {
        if (p.resources.experts) return bind_offloaded(p, buckets, main, route);
        auto capture = bind_resident(p, buckets, main, route, overlay_plan);
        // Distributed sampling includes collectives outside the switchable kernel/copy contract.
        if (!p.parallel) {
            capture.decision = [&, route] { bindings.decision(route); };
            if (!p.host_ple) {
                if (speculative == SpeculativeBackend::Mtp) {
                    capture.optimistic_commit = [&p, b = main.batch, w = main.tokens] {
                        p.execute_optimistic_mtp_commit(b, w);
                    };
                } else if (speculative == SpeculativeBackend::DFlash2) {
                    capture.optimistic_commit = [&p, b = main.batch, w = main.tokens] {
                        p.execute_optimistic_dflash_commit(b, w);
                    };
                }
            }
        }
        return capture;
    };
    if (p.parameters.draft)
        bindings.commit = [&](const speculative::RoundRoute&, const SectionRecorder&,
                              const SectionRecorder& counts) {
            p.execute_dflash_commit(main.batch, main.tokens, true, counts);
        };
    else if (p.parameters.mtp)
        bindings.commit = [&](const speculative::RoundRoute&, const SectionRecorder& repair,
                              const SectionRecorder& counts) {
            p.execute_mtp_commit(main.batch, main.tokens, true, true, repair, counts);
        };
    try {
        suite->prepare(*p.resources.plan.batches, *p.resources.plan.decode_routes, observation,
                       bindings);
        if (!overlay_plan) {
            auto prefill = std::make_unique<PrefillGraphSuite>();
            prefill->prepare(p, observation);
            if (prefill->graph_count() > 0) p.prefill_graphs = std::move(prefill);
            p.resources.workspace.reset_peak();
        }
        observation.checkpoint();
        p.graph_inputs.reset();
        p.initialize_shortlist();
        return observation.sample();
    } catch (...) {
        p.resources.synchronize();
        if (!overlay_plan) p.prefill_graphs.reset();
        suite.reset();
        p.resources.workspace.reset_peak();
        p.graph_inputs.reset();
        try {
            p.initialize_shortlist();
        } catch (...) {}
        throw;
    }
}

} // namespace

void PrefillGraphSuite::prepare(RankProgramImpl& p, GraphPreparation& observation) {
    if (!entries_.empty()) throw std::logic_error("Qwen4Exp prefill graphs are already prepared");
    const auto support = p.prefill_graph_support();
    if (!prefill_graphs_supported(support)) return;
    auto widths = prefill_graph_widths(p.shape.prefill_chunk);
    if (widths.empty()) return;
    p.resources.select_batch(1);
    if (!observation.capturing()) {
        for (const auto width : widths) warmup_prefill_width(p, width);
        return;
    }
    // On normal Device-PLE startup, GraphPreparationMode::Warmup already warmed every
    // representative (device, width, bucket) key so this loop is a no-op. If the engine started
    // with Host PLE and switched via set_ple_residency(Host -> Device), warm representative
    // buckets once per device before the first capture.
    for (const auto width : widths) warmup_prefill_width(p, width);

    std::map<PrefillGraphKey, Entry> built;
    const auto& io = p.resources.buffers();
    for (const auto width : widths) {
        const auto layout  = packed_input_view(*io.packed_main, dimension(width), 1);
        const auto buckets = prefill_graph_buckets(width, p.shape.max_context);
        buckets.for_each([&](ops::ContextBucket bucket) {
            const auto visible = std::min(p.shape.max_context, ops::context_bucket_tokens(bucket));
            ops::RaggedSequenceView ragged;
            const auto batch = p.graph_inputs->stage_packed_prefill(width, visible, ragged);
            p.resources.workspace.reset_peak();
            DecodeGraphDefinition definition;
            definition.capture(p.cuda.stream(),
                               [&] { prefill_graph_body(p, layout, batch, ragged); });
            Entry entry;
            entry.executable.instantiate(definition);
            definition.reset();
            entry.executable.upload(p.cuda.stream());
            entry.workspace_bytes = p.resources.workspace.peak_used();
            built.emplace(PrefillGraphKey{width, bucket}, std::move(entry));
        });
    }
    widths_         = std::move(widths);
    entries_        = std::move(built);
    workspace_peak_ = 0;
}

PrefillGraphSuite::Entry* PrefillGraphSuite::find(PrefillGraphKey key) noexcept {
    const auto it = entries_.find(key);
    return it == entries_.end() ? nullptr : &it->second;
}

const PrefillGraphSuite::Entry* PrefillGraphSuite::find(PrefillGraphKey key) const noexcept {
    const auto it = entries_.find(key);
    return it == entries_.end() ? nullptr : &it->second;
}

void PrefillGraphSuite::launch(Entry& entry, CudaExecutionView cuda) {
    entry.executable.launch(cuda.stream());
    workspace_peak_ = std::max(workspace_peak_, entry.workspace_bytes);
}

GraphPreparationSample RankProgramImpl::initialize_graphs(GraphPreparationMode mode) {
    if (!shape.cuda_graph) return {};
    if (graphs) throw std::logic_error("Qwen4Exp Graphs are already prepared");
    if (mode == GraphPreparationMode::Complete) {
        initialize_graphs(GraphPreparationMode::Warmup);
        return initialize_graphs(GraphPreparationMode::Capture);
    }
    const auto result = prepare_graph_suite(*this, graphs, mode, nullptr);
    if (!graph_memory) graph_memory.emplace();
    if (mode == GraphPreparationMode::Capture) {
        graph_memory->preparation_increment_bytes = result.increment_bytes;
        graph_memory->preparation_peak_bytes      = result.peak_bytes;
    } else {
        release_graphs();
        graph_memory->warmup_increment_bytes = result.increment_bytes;
    }
    return result;
}

bool RankProgramImpl::needs_overlay_graph_refresh() const {
    if (!shape.cuda_graph || !graphs || resources.experts || !parameters.model.overlays())
        return false;
    const auto required = parameters.model.overlays()->overlay_graph_plan();
    if (!required.any_loaded()) return false;
    return !overlay_graphs || !overlay_graph_plan || !overlay_graph_plan->covers(required);
}

void RankProgramImpl::prepare_overlay_graphs() {
    if (!needs_overlay_graph_refresh()) return;
    const auto required = parameters.model.overlays()->overlay_graph_plan();
    resources.synchronize();
    overlay_graphs.reset();
    overlay_graph_plan.reset();
    try {
        (void)prepare_graph_suite(*this, overlay_graphs, GraphPreparationMode::Capture, &required);
        overlay_graph_plan = required;
    } catch (...) {
        resources.synchronize();
        overlay_graphs.reset();
        overlay_graph_plan.reset();
        graph_inputs.reset();
        initialize_shortlist();
        throw;
    }
}

void RankProgramImpl::release_overlay_graphs_if_unused() {
    if (!overlay_graphs) return;
    const auto required = parameters.model.overlays()
                              ? parameters.model.overlays()->overlay_graph_plan()
                              : OverlayGraphPlan{};
    if (required.any_loaded()) return;
    resources.synchronize();
    overlay_graphs.reset();
    overlay_graph_plan.reset();
}

void RankProgramImpl::release_graphs() {
    resources.synchronize();
    overlay_graphs.reset();
    overlay_graph_plan.reset();
    prefill_graphs.reset();
    graphs.reset();
    graph_inputs.reset();
}

} // namespace ninfer::models::qwen4_exp::detail
