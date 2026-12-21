#pragma once

#include "models/common/batch.h"
#include "models/muse_glimmer/execution/profile.h"
#include "models/muse_glimmer/execution_shape.h"

#include <optional>

namespace ninfer::models::muse_glimmer {

struct BatchLayout {
    TensorRegion ids;
    TensorRegion positions;
};

struct RowLayout {
    TensorRegion live_rows;
    TensorRegion valid_columns;
    TensorRegion source_offsets;
    TensorRegion destination_offsets;
    TensorRegion main_tables;
    TensorRegion base_positions, proposal_rows, proposal_columns, draft_extents, snapshot_slots;
    TensorRegion count_slots;
    TensorRegion sampling_positions;
    TensorRegion count_columns;
    TensorRegion anchors;
    TensorRegion row_overlays;
};

struct RaggedLayout {
    TensorRegion cu_seqlens;
    TensorRegion seq_lengths;
    TensorRegion token_to_seq;
};

struct PackedPrefillLayout {
    RaggedLayout ragged;
    TensorRegion source_offsets;
    TensorRegion destination_offsets;
    TensorRegion tables;
    TensorRegion sampled_offsets;
    TensorRegion row_overlays;
};

struct VerifyLayerLayout {
    TensorRegion k, v;
};

struct DFlash2FrameLayout {
    TensorRegion prefill_aux, pending_aux;
    TensorRegion draft_ids, draft_probabilities, candidate_ids, proposal_q;
    TensorRegion accepted_columns, last_columns;
    LayoutRegion commit_ingress;
    std::vector<VerifyLayerLayout> layers;
};

struct FrameLayout {
    std::optional<DFlash2FrameLayout> dflash2;
    TensorRegion top1_probabilities;
    LayoutRegion draft_egress;
    BatchLayout main;
    BatchLayout decode;
    RowLayout rows;
    LayoutRegion ingress;
    LayoutRegion host_ingress;
    LayoutRegion sampling_ingress;
    LayoutRegion egress;
    TensorRegion prefill_hidden;
    TensorRegion pending_hidden;
    PackedPrefillLayout packed;
    std::optional<TensorRegion> visual_indices;
    std::optional<TensorRegion> logits;
    std::optional<TensorRegion> token_counts;
    // Fork: per-lane prompt-membership bitset of the repetition penalty.
    std::optional<TensorRegion> prompt_presence;
    std::optional<TensorRegion> sampling;
    std::optional<TensorRegion> grammar_masks;
    std::optional<TensorRegion> sampled_ids;
    std::optional<TensorRegion> output_counts;
};

void reshape_frame_controls(FrameLayout&, PhysicalBatchShape);

[[nodiscard]] FrameLayout plan_frame(LayoutBuilder&, const execution::ModelProfile&,
                                     const ExecutionShape&);

} // namespace ninfer::models::muse_glimmer
