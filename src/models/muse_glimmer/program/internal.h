#pragma once

#include "models/common/grammar_mask_upload.h"
#include "models/common/graph/suite.h"
#include "models/muse_glimmer/execution/text.h"
#include "models/muse_glimmer/execution/dflash2.h"
#include "models/muse_glimmer/program/program.h"
#include "ninfer/ops/sampling.h"
#include "runtime/observability/gpu_timing.h"

#include <deque>
#include <memory>
#include <optional>
#include <vector>

namespace ninfer::models::muse_glimmer::detail {
class GraphInputs;

enum class ComputePhase {
    Forward,
    AwaitForward,
    Decision,
    AwaitResult,
    Score,
    AwaitScore,
    PendingCommit,
    Retiring
};

struct PackedPrefill {
    execution::PackedPrefillUpdate update;
    std::vector<std::uint32_t> sampled_members;
};

struct ComputeFrame {
    runtime::ExecutionRequest<ExecutionTypes> request;
    runtime::CommandSequence retirement;
    ComputePhase phase = ComputePhase::Forward;
    ComputeResult result;
    std::optional<runtime::DecisionRequest> requested;
    std::optional<runtime::DecisionInput> decision;
    std::optional<WorkRow> window;
    std::optional<PackedPrefill> packed;
    ops::RaggedSequenceView sequence_ragged;
    BatchPlan physical;
    std::optional<speculative::RoundRoute> graph_route;
    models::DecodeGraphSuite* active_graphs = nullptr;
    std::uint32_t control_row = 0, control_offset = 0, tokens = 0;
    std::uint32_t score_at = 0, score_count = 0;
    CausalScores scores;
    execution::BatchView batch;
    Tensor hidden;
    Tensor sampled_hidden;
    GpuExecutionObservation gpu;
    AttentionWorkCounters attention;
    bool sequence = false, timed_prefill = false, counts_pending = false;
    bool head_ready     = false;
    bool release_vision = false;
    // Fork: prompt readout indices enqueued by this frame, collected with its result.
    std::vector<std::size_t> prompt_indices;
    std::vector<std::uint16_t> hidden_capture;
    std::vector<models::GrammarMaskMode> row_mask_modes;

    [[nodiscard]] std::span<const std::uint32_t> sampling_members() const noexcept {
        return packed ? packed->sampled_members : physical.members;
    }
};

struct ContextFrame {
    runtime::ExecutionRequest<ExecutionTypes> request;
    bool submitted = false;
};

class RankProgramImpl {
public:
    RankProgramImpl(const execution::Parameters&, std::unique_ptr<Resources>, DeviceContext&);
    ~RankProgramImpl();

    void validate_work(const Work&, runtime::FrameKind) const;
    void start(runtime::ExecutionRequest<ExecutionTypes>&&);
    void validate_decision(runtime::ExecutionTicket, const runtime::DecisionInput&) const;
    void supply(runtime::ExecutionTicket, runtime::CommandSequence, runtime::DecisionInput&&);
    void prepare_commit(runtime::ExecutionTicket, const Commit&) const;
    void commit(runtime::ExecutionTicket, runtime::CommandSequence, Commit&&);
    void discard(runtime::ExecutionTicket, runtime::CommandSequence);
    [[nodiscard]] bool can_discard(runtime::ExecutionTicket) const;
    [[nodiscard]] std::optional<runtime::ExecutionEvent<ExecutionTypes>> poll();
    void drain();
    void wait_for_device() const;

    void advance_compute();
    void advance_context();
    void forward();
    void forward_packed_prefill(const ForwardWork&);
    [[nodiscard]] std::optional<models::vision::EmbeddingView>
    prepare_vision(const std::optional<vision::Work>&, std::uint32_t begin, std::uint32_t tokens);
    void collect_vision_timing();
    void retire_vision(runtime::ResidencyId) noexcept;
    GraphPreparationSample prepare_graphs(GraphPreparationMode);
    void release_graphs();
    [[nodiscard]] bool needs_overlay_graph_refresh() const;
    void prepare_overlay_graphs();
    void release_overlay_graphs_if_unused();

    void execute_target(const execution::BatchView&, bool head,
                        const SubspaceLayerPlan* overlay_plan = nullptr);
    void begin_target(const execution::BatchView&, bool capture);
    [[nodiscard]] Tensor target_hidden(const execution::BatchView&);
    void target_forward(const execution::BatchView&, Tensor hidden,
                        const SubspaceLayerPlan* overlay_plan = nullptr);
    void main_forward(const execution::BatchView&, execution::StateUpdate, Tensor hidden,
                      std::optional<models::vision::EmbeddingView> = {},
                      const SubspaceLayerPlan* overlay_plan        = nullptr);
    void project_head(Tensor hidden);

    [[nodiscard]] execution::StateUpdate target_update(const execution::BatchView&);
    [[nodiscard]] Tensor target_aux(const execution::BatchView&, bool prefill);
    [[nodiscard]] execution::DFlash2Execution dflash2_execution();
    [[nodiscard]] execution::DFlash2Proposal proposal(const execution::BatchView&, int steps);
    void prepare_speculative(const SpeculativeWork&);
    void prepare_verify(const execution::BatchView&, int steps);
    void execute_proposal(const execution::BatchView&, int steps, ops::ContextBucket,
                          bool readback);
    void readback_proposal(int rows, int steps, bool ids);
    void accept_dflash2(int rows, int width, int steps);
    void commit_speculative(const Commit&);
    void execute_speculative_commit(const execution::BatchView&, bool count_tokens,
                                    const SectionRecorder& record_counts = {});

    void copy_result(std::int32_t rows, int width, SampleKind kind = SampleKind::NextToken);
    [[nodiscard]] MemorySpan host_output(const TensorRegion&);
    void finish_forward();
    void await_result();
    void request_decision();
    void decide();
    void sample(std::int32_t rows, SampleKind);
    void score();
    void result();
    void control_counts();
    // Fork: distribution readouts over the softcapped logits the sampler consumed.
    void install_readouts();
    void enqueue_round_readout();
    void enqueue_prompt_readout();
    void collect_readout(std::size_t row, RowResult&);

    void prepare_inputs(std::span<const WorkRow>, const BatchPlan&, std::uint32_t tokens,
                        std::span<const std::uint32_t> drafts = {}, int steps = 0);
    void prepare_packed_inputs(const ForwardWork&);
    [[nodiscard]] ops::RaggedSequenceView upload_ragged(const RaggedLayout&, std::int32_t segments);
    void set_sampling_config(const WorkRow&, std::int32_t slot);
    void upload_sampling(bool pre_ingress = false);
    [[nodiscard]] execution::BatchView decode_batch(std::int32_t tokens, std::int32_t rows,
                                                    std::uint32_t visible);
    void select_frame(PhysicalBatchShape);
    [[nodiscard]] Tensor row(const TensorRegion&, std::int32_t rows);
    [[nodiscard]] MemorySpan host_region(const LayoutRegion&);
    [[nodiscard]] Tensor host(const TensorRegion&);
    void upload_region(const LayoutRegion&, std::size_t bytes);

    [[nodiscard]] WorkContract contract() const;
    [[nodiscard]] RankExecutionObservation observation() const;
    [[nodiscard]] RankMemoryUsage memory() const;
    [[nodiscard]] RankMemoryBudget budget() const;
    void reset_peaks();

    const execution::Parameters& parameters;
    DeviceContext& device;
    CudaExecutionView cuda;
    std::unique_ptr<Resources> owner;
    Resources& resources;
    const ExecutionShape shape;
    FrameLayout frame;
    std::unique_ptr<GraphInputs> graph_inputs;
    std::unique_ptr<models::DecodeGraphSuite> graphs;
    std::unique_ptr<models::DecodeGraphSuite> overlay_graphs;
    std::optional<SubspaceLayerPlan> overlay_graph_plan;
    GraphMemorySummary graph_memory;
    std::unique_ptr<ComputeFrame> compute;
    std::unique_ptr<ContextFrame> context;
    std::vector<std::optional<runtime::ExecutionMember>> bindings;
    std::deque<runtime::ExecutionEvent<ExecutionTypes>> events;
    models::GrammarMaskUploadCache mask_cache;
    PinnedHostBuffer sampling_config_staging;
    std::vector<const runtime::DecisionInput::Row*> masks_scratch_;
    runtime::ExecutionGpuTimer timer;
    std::optional<CudaEventTimer> prefill_timer;
    CudaCompletionEvent compute_done, context_done, drafts_done;
    std::size_t lifetime_peak = 0;
    bool drained              = false;
};

} // namespace ninfer::models::muse_glimmer::detail
