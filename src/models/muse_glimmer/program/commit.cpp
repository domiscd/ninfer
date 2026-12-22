#include "models/muse_glimmer/program/internal.h"

#include "core/transfer.h"
#include "ninfer/ops/indexing.h"

#include "ninfer/ops/grouped_attention.h"

#include <algorithm>

namespace ninfer::models::muse_glimmer::detail {

void RankProgramImpl::commit(runtime::ExecutionTicket ticket, runtime::CommandSequence command,
                             Commit&& commit) {
    prepare_commit(ticket, commit);
    auto& f = *compute;
    timer.resolve();
    const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
    f.release_vision =
        std::ranges::any_of(commit.rows, [](const auto& row) { return row.terminal; });
    if (std::holds_alternative<SpeculativeWork>(f.request.work.operation) ||
        (forward && forward->speculative)) {
        commit_speculative(commit);
    } else if (forward && forward->sample != SampleKind::None) {
        const auto& io     = frame;
        const auto members = f.sampling_members();
        const int b        = extent(members.size());
        auto* values       = static_cast<std::int32_t*>(host(io.rows.count_columns).data);
        bool any           = false;
        for (int i = 0; i < b; ++i) {
            const auto logical   = members[i];
            const auto& sampling = forward->rows[logical].sampling;
            const bool counted   = sampling.presence_penalty || sampling.frequency_penalty ||
                                 sampling.repetition_penalty != 1.0F;
            values[i] = counted ? static_cast<std::int32_t>(commit.rows[logical].accepted) : 0;
            any |= values[i] != 0;
        }
        if (any) {
            upload_region(io.rows.count_columns.region, b * sizeof(std::int32_t));
            auto counts = resources.tensor(*io.token_counts);
            ops::increment_token_counts_batch(
                resources.packed(*io.sampled_ids, {1, b}),
                resources.tensor(io.rows.count_columns).slice(0, 0, b),
                resources.tensor(io.rows.count_slots).slice(0, 0, b), counts, cuda);
        }
    }
    resources.compute_actions->submit(
        local_actions(commit.actions, parameters.profile->local.rank));
    timer.record_retirement();
    compute_done.record(cuda.stream());
    f.retirement = command;
    f.phase      = ComputePhase::Retiring;
}

void RankProgramImpl::commit_speculative(const Commit& commit) {
    auto& f        = *compute;
    const int b    = f.batch.rows;
    const auto& io = *frame.dflash2;
    auto* accepted = static_cast<int*>(host(io.accepted_columns).data);
    auto* last     = static_cast<int*>(host(io.last_columns).data);
    auto* lengths  = static_cast<int*>(host(frame.rows.count_columns).data);
    const int live = extent(f.physical.members.size());
    std::fill_n(accepted + live, b - live, 0);
    std::fill_n(last + live, b - live, -1);
    std::fill_n(lengths + live, b - live, 0);
    bool any = false, count = false;
    const auto rows = work_rows(f.request.work);
    for (std::size_t i = 0; i < f.physical.members.size(); ++i) {
        const auto logical = f.physical.members[i];
        const auto n       = extent(commit.rows[logical].accepted);
        const auto& sample = rows[logical].sampling;
        accepted[i]        = n;
        last[i]            = n - 1;
        lengths[i] =
            sample.presence_penalty || sample.frequency_penalty || sample.repetition_penalty != 1.0F
                ? n
                : 0;
        any |= n > 0;
        count |= lengths[i] > 0;
    }
    if (!any || (f.batch.tokens == 1 && !count)) return;
    if (f.batch.tokens > 1) {
        upload_region(io.commit_ingress, io.commit_ingress.bytes);
    } else {
        upload_region(frame.rows.count_columns.region, b * sizeof(int));
    }
    if (f.graph_route)
        f.active_graphs->commit(*f.graph_route, false, count);
    else
        execute_speculative_commit(f.batch, count);
}

void RankProgramImpl::execute_speculative_commit(const execution::BatchView& call,
                                                 bool count_tokens,
                                                 const SectionRecorder& record_counts) {
    const int b = call.rows, w = call.tokens;
    if (w > 1) {
        auto update         = target_update(call);
        const auto& records = std::get<execution::RecordWindow>(update);
        const auto counts   = row(frame.dflash2->accepted_columns, b);
        const auto last     = row(frame.dflash2->last_columns, b);
        const auto& dst     = call.destination_offsets;
        const auto& states  = resources.states;
        const auto aux      = target_aux(call, false);
        const auto& c       = parameters.profile->config.text;
        const ops::StateColumnScatter hidden{target_hidden(call), last, states.hidden(dst)};
        ops::scatter_state_fields({&hidden, 1}, cuda);
        for (std::uint32_t slot = 0; slot < c.swa_layers; ++slot)
            ops::commit_sliding_kv(records.layers[slot].k, records.layers[slot].v,
                                   call.positions.view({w * b}), counts,
                                   states.swa_layer(slot, dst), cuda);
        execution::append_dflash2(parameters, dflash2_execution(), call, aux, counts, nullptr,
                                  cuda);
    }
    const auto update_counts = [&] {
        auto counts = resources.tensor(*frame.token_counts);
        ops::increment_token_counts_batch(resources.packed(*frame.sampled_ids, {w, b}),
                                          row(frame.rows.count_columns, b),
                                          row(frame.rows.count_slots, b), counts, cuda);
    };
    if (record_counts)
        record_counts(update_counts);
    else if (count_tokens)
        update_counts();
}

void RankProgramImpl::control_counts() {
    auto& f            = *compute;
    const auto& rows   = std::get<ForwardWork>(f.request.work.operation).rows;
    const auto& io     = frame;
    const auto cap     = static_cast<std::size_t>(resources.tensor(io.main.ids).numel());
    auto* ids          = static_cast<TokenId*>(host(io.main.ids).data);
    std::uint32_t used = 0;
    while (f.control_row < rows.size() && used < cap) {
        const auto& r = rows[f.control_row];
        const auto n  = std::min<std::size_t>(cap - used, r.ids.size() - f.control_offset);
        if (n) {
            ControlTokens{r.ids, *r.control_last_token}.copy({ids + used, n}, f.control_offset);
            auto input = resources.tensor(io.main.ids).slice(0, used, n);
            copy_bytes_async({input.data, input.bytes(), cuda.device()},
                             {ids + used, input.bytes(), Device::cpu(), true}, cuda);
            auto counts =
                resources.tensor(*io.token_counts).slice(1, r.member.residency.lane.value, 1);
            ops::increment_token_counts(input, counts, cuda);
            f.control_offset += static_cast<std::uint32_t>(n);
            used += static_cast<std::uint32_t>(n);
        }
        if (f.control_offset == r.ids.size()) {
            ++f.control_row;
            f.control_offset = 0;
        }
    }
    f.counts_pending = f.control_row < rows.size();
    timer.record_result();
    compute_done.record(cuda.stream());
    f.phase = ComputePhase::AwaitResult;
}

} // namespace ninfer::models::muse_glimmer::detail
