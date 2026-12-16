#include "models/qwen4_exp/program/internal.h"

#include "core/nvtx.h"
#include "core/transfer.h"
#include "models/qwen4_exp/program/graph_kernels.h"
#include "models/qwen4_exp/shortlist.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <numeric>
#include <ranges>

namespace ninfer::models::qwen4_exp::detail {

Tensor RankProgramImpl::draft_features(const execution::BatchView& call) {
    if (!parameters.draft) return {};
    const auto& field = resources.buffers().dflash->features;
    return packed_tensor(field, {field.shape[0], call.tokens, call.batch});
}

execution::DFlashRun RankProgramImpl::dflash_run(int batch, ops::ContextBucket bucket, int steps) {
    const auto& io  = resources.buffers();
    const auto& d   = *io.dflash;
    const int width = dimension(shape.draft_tokens + 1);
    const int k     = dimension(parameters.profile->config.draft->dflash2->selector_top_k);
    const auto row  = [&](const TensorRegion& r) { return device_tensor(r).slice(0, 0, batch); };
    Tensor shortlist_tail_ids;
    if (parameters.draft->runtime_shortlist && io.shortlist_ids) {
        shortlist_tail_ids = device_tensor(*io.shortlist_ids)
                                 .slice(0, shortlist::base_rows,
                                        shortlist::rows - shortlist::base_rows)
                                 .slice(1, 0, batch);
    }
    return {parameters,
            {resources.workspace, *resources.states},
            {row(io.anchors), row(io.decode.base_positions), row(d.valid_columns),
             row(io.decode.source_offsets), row(d.proposal_rows),
             static_cast<const ops::SamplingConfig*>(device_tensor(*io.sampling).data), bucket,
             shortlist_tail_ids},
            {packed_tensor(d.ids, {width, batch}), packed_tensor(d.positions, {width, batch}),
             draft_proposals(batch, steps), packed_tensor(d.candidate_ids, {k, steps, batch}),
             packed_tensor(d.proposal_q, {k, steps, batch}),
             packed_tensor(*io.draft_confidences, {steps, batch})},
            cuda};
}

void RankProgramImpl::dflash_forward(int batch, ops::ContextBucket bucket, int steps,
                                     const execution::DraftSubmit& submit) {
    nvtx::ScopedRange range(nvtx::Name::DFlashProposal, nvtx::Category::DFlash);
    auto run = dflash_run(batch, bucket, steps);
    run.stem();
    for (std::uint32_t layer = 0; layer < parameters.draft->layers.size(); ++layer) {
        run.attention(layer, submit);
        run.mlp(layer);
    }
    run.finish();
}

void RankProgramImpl::prepare_verify_ids(const execution::BatchView& batch, int steps) {
    const auto& io = resources.buffers();
    auto ids       = batch.ids;
    ops::prepare_verify_ids(
        device_tensor(io.anchors).slice(0, 0, batch.batch), draft_proposals(batch.batch, steps),
        device_tensor(io.speculative->extents).slice(0, 0, batch.batch), ids, cuda);
}

void RankProgramImpl::stage_dflash2_lookup(const MtpWork& work) {
    const auto& d        = *resources.buffers().dflash;
    const auto src_steps = std::max<std::int32_t>(1, dimension(shape.draft_tokens));
    const auto dst_steps =
        std::max<std::int32_t>(1, dimension(work.speculative->head_columns));
    const auto batch = static_cast<std::int32_t>(compute->physical.rows);
    *static_cast<std::int32_t*>(host_tensor(d.skip_proposal).data) =
        work.bypass_neural_proposal ? 1 : 0;
    auto* lengths = static_cast<std::int32_t*>(host_tensor(d.lookup_lengths).data);
    auto* ids     = static_cast<TokenId*>(host_tensor(d.lookup_ids).data);
    std::fill_n(lengths, batch, 0);
    std::fill_n(ids, static_cast<std::size_t>(dst_steps) * batch,
                parameters.profile->config.text.ple.eos);
    if (work.lookup_drafts.empty()) return;
    for (std::size_t b = 0; b < work.rows.size(); ++b) {
        const auto* src  = work.lookup_drafts.data() + b * src_steps;
        std::int32_t len = 0;
        const auto limit =
            std::min<std::int32_t>(dst_steps, static_cast<std::int32_t>(work.draft_extents[b]));
        while (len < limit && src[len] >= 0) {
            ids[static_cast<std::size_t>(b) * dst_steps + len] = src[len];
            ++len;
        }
        lengths[b] = len;
    }
}

void RankProgramImpl::dflash2_lookup_bypass(std::int32_t batch, std::int32_t steps) {
    const auto& io   = resources.buffers();
    const auto& d    = *io.dflash;
    const auto top_k = dimension(parameters.profile->config.draft->dflash2->selector_top_k);
    const auto row   = [&](const TensorRegion& r) { return device_tensor(r).slice(0, 0, batch); };
    launch_dflash2_lookup_bypass(
        static_cast<const TokenId*>(packed_tensor(d.lookup_ids, {steps, batch}).data),
        static_cast<const std::int32_t*>(row(d.lookup_lengths).data),
        static_cast<const std::int32_t*>(row(io.batch.live_rows).data),
        static_cast<TokenId*>(packed_tensor(d.candidate_ids, {top_k, steps, batch}).data),
        static_cast<TokenId*>(draft_proposals(batch, steps).data),
        static_cast<float*>(packed_tensor(d.proposal_q, {top_k, steps, batch}).data),
        io.draft_confidences
            ? static_cast<float*>(packed_tensor(*io.draft_confidences, {steps, batch}).data)
            : nullptr,
        steps, top_k, batch, cuda);
}

void RankProgramImpl::prepare_dflash() {
    auto& f          = *compute;
    const auto& work = std::get<MtpWork>(f.request.work.operation);
    const auto width = work.speculative->verify_width;
    const auto steps = dimension(work.speculative->head_columns);
    const auto batch = dimension(f.physical.rows);
    if (host_ple) {
        for (std::size_t b = 0; b < f.rows.size(); ++b) {
            const auto& row = f.rows[b];
            input_rows[b]   = {{row.member.sequence.value, row.member.sequence.generation,
                                row.main_frontier, row.ple_raw_tail},
                               row.ids};
        }
        f.ple = host_ple->try_begin(f.request.ticket, width, f.physical.rows,
                                    {input_rows.data(), f.rows.size()});
        if (!f.ple) return;
    }
    f.verify   = VerifyRound{width, work.draft_extents};
    f.tokens   = width;
    f.sequence = false;
    prepare_main_inputs(f.rows, width);
    if (!work.shortlist_tails.empty()) stage_shortlist(work);
    stage_dflash2_lookup(work);

    const auto& d          = *resources.buffers().dflash;
    auto* columns          = static_cast<std::int32_t*>(host_tensor(d.valid_columns).data);
    auto* live             = static_cast<std::int32_t*>(host_tensor(d.proposal_rows).data);
    const auto block_width = shape.draft_tokens + 1;
    std::uint32_t visible  = 1;
    for (int b = 0; b < batch; ++b) {
        live[b]    = b < int(f.rows.size()) && work.draft_extents[b] != 0;
        columns[b] = live[b] ? dimension(block_width) : 0;
        if (live[b]) visible = std::max(visible, f.rows[b].main_frontier + block_width);
    }
    const auto bucket = ops::select_context_bucket(visible);
    f.draft_buckets   = {bucket};
    if (f.graph_route && !host_ple) {
        prepare_main();
        return;
    }
    const auto drafts = draft_proposals(batch, steps);
    if (f.graph_route) {
        f.active_graphs->launch_proposal(*f.graph_route,
                                         {.buckets = f.draft_buckets, .slot = f.ple->slot});
        host_ple->append_block_submitted(*f.ple, work.draft_extents, steps);
    } else {
        install_decode(batch);
        gpu_timer.begin_draft();
        if (work.bypass_neural_proposal)
            dflash2_lookup_bypass(batch, steps);
        else
            dflash_forward(batch, bucket, steps);
        gpu_timer.end_draft();
        if (host_ple) {
            host_ple->append_device_block(*f.ple, drafts, work.draft_extents);
            host_ple->progress();
        }
        prepare_verify_ids(f.batch, steps);
        if (!host_ple)
            prepare_device_ple(f.batch, std::ranges::any_of(f.rows, &WorkRow::constrained));
    }
    if (host_ple) {
        auto& valid = valid_rows;
        for (std::size_t b = 0; b < f.rows.size(); ++b) valid[b] = work.draft_extents[b] + 1;
        host_ple->seal(*f.ple, {valid.data(), f.rows.size()});
        host_ple->progress();
    }
    prepare_main();
}

void RankProgramImpl::accept_forward(std::int32_t batch, std::int32_t width,
                                     std::int32_t steps) {
    if (parameters.draft)
        accept_dflash(batch, width, steps);
    else
        accept_mtp(batch, width);
}

void RankProgramImpl::accept_dflash(int batch, int width, int steps) {
    const auto& io      = resources.buffers();
    const auto& d       = *io.dflash;
    const auto k        = dimension(parameters.profile->config.draft->dflash2->selector_top_k);
    const auto verified = std::min(steps, width - 1);
    const auto row = [&](const TensorRegion& r) { return device_tensor(r).slice(0, 0, batch); };
    const auto logits =
        packed_tensor(*io.logits, {dimension(parameters.profile->local.vocabulary), width, batch});
    auto licensed = packed_tensor(*io.sampled_ids, {width, batch});
    auto counts   = row(*io.output_counts);
    vocabulary().accept_sparse(
        logits, static_cast<const ops::SamplingConfig*>(device_tensor(*io.sampling).data),
        row(io.decode.valid_columns), row(io.decode.live_rows),
        draft_proposals(batch, steps).slice(0, 0, verified),
        packed_tensor(d.candidate_ids, {k, steps, batch}).slice(1, 0, verified),
        packed_tensor(d.proposal_q, {k, steps, batch}).slice(1, 0, verified),
        row(io.speculative->extents), row(io.decode.sampling_positions), licensed, counts);
}

void RankProgramImpl::append_dflash_context(const execution::BatchView& call, const Tensor& counts,
                                            ops::ContextKVMaterializeExecutionEnvelope envelope) {
    const auto capacity = parameters.profile->draft->context.capacity;
    auto features       = draft_features(call);
    auto positions      = call.positions;
    auto live           = counts;
    if (std::uint32_t(call.tokens) > capacity) {
        if (call.batch != 1 || envelope.min_count != std::uint32_t(call.tokens) ||
            envelope.max_count != std::uint32_t(call.tokens))
            throw std::logic_error("DFlash2 window replacement requires one fully committed row");
        const auto begin = call.tokens - dimension(capacity);
        features         = features.slice(1, begin, capacity);
        positions        = positions.slice(0, begin, capacity);
        live             = device_tensor(resources.buffers().dflash->window_count);
        envelope         = {capacity, capacity};
    }
    execution::draft_append_context(parameters, {resources.workspace, *resources.states}, features,
                                    positions, live, call.destination_offsets, envelope, cuda);
}

void RankProgramImpl::append_packed_dflash_context(const PackedPrefill& packed) {
    const auto& batch    = compute->batch;
    const auto capacity  = dimension(parameters.profile->draft->context.capacity);
    const auto& original = packed.ragged;
    auto ragged          = original;
    auto features        = compute->features.view({compute->features.ne[0], batch.tokens});
    auto positions       = batch.positions;
    auto scope           = resources.workspace.scope();
    if (std::ranges::any_of(std::views::iota(0, original.num_seqs()), [&](int row) {
            return original.host_cu_seqlens[row + 1] - original.host_cu_seqlens[row] > capacity;
        })) {
        const auto& layout = *resources.buffers().dflash->packed;
        const auto staging = [&](const TensorRegion& region) {
            return static_cast<std::int32_t*>(host_tensor(region).data);
        };
        auto* offsets = staging(layout.cu_seqlens);
        auto* lengths = staging(layout.seq_lengths);
        auto* indices = staging(layout.source_indices);
        int retained  = 0;
        for (int b = 0; b < original.num_seqs(); ++b) {
            const auto end = original.host_cu_seqlens[b + 1];
            lengths[b]     = std::min(end - original.host_cu_seqlens[b], capacity);
            std::iota(indices + retained, indices + retained + lengths[b], end - lengths[b]);
            retained += lengths[b];
        }
        ops::populate_ragged_host_metadata({lengths, std::size_t(original.num_seqs())},
                                           {offsets, std::size_t(original.num_seqs() + 1)},
                                           {lengths, std::size_t(original.num_seqs())},
                                           {staging(layout.token_to_seq), std::size_t(retained)});
        copy_bytes_async(layout.ingress.bind(resources.persistent()),
                         resources.ingress().subspan(layout.ingress.offset -
                                                         resources.buffers().host_region.offset,
                                                     layout.ingress.bytes),
                         cuda);
        const auto source = device_tensor(layout.source_indices).slice(0, 0, retained);
        ragged            = {device_tensor(layout.cu_seqlens).slice(0, 0, original.num_seqs() + 1),
                             device_tensor(layout.seq_lengths).slice(0, 0, original.num_seqs()),
                             device_tensor(layout.token_to_seq).slice(0, 0, retained),
                             {offsets, std::size_t(original.num_seqs() + 1)}};
        auto gathered     = resources.workspace.alloc(DType::BF16, {features.ne[0], retained});
        auto dst_features = gathered.view({features.ne[0], 1, retained});
        ops::gather_batch_rows(features.view({features.ne[0], 1, batch.tokens}), source,
                               dst_features, cuda);
        features           = gathered;
        auto ordinals      = resources.workspace.alloc(DType::I32, {retained});
        auto dst_positions = ordinals.view({1, 1, retained});
        ops::gather_batch_rows(positions.view({1, 1, batch.tokens}), source, dst_positions, cuda);
        positions = ordinals;
    }
    execution::draft_append_context(parameters, {resources.workspace, *resources.states}, features,
                                    positions, ragged, batch.destination_offsets, cuda);
}

} // namespace ninfer::models::qwen4_exp::detail
