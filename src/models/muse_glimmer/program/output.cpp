#include "models/muse_glimmer/program/internal.h"

#include "core/transfer.h"
#include "models/common/vocabulary.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/logit_softcap.h"
#include "ninfer/ops/target_logprobs.h"

#include <algorithm>

namespace ninfer::models::muse_glimmer::detail {

MemorySpan RankProgramImpl::host_output(const TensorRegion& r) {
    const auto& backing = resources.plan.frame;
    if (r.region.offset >= backing.draft_egress.offset && backing.draft_egress.bytes)
        return resources.egress().subspan(
            backing.egress.bytes + r.region.offset - backing.draft_egress.offset, r.region.bytes);
    return resources.egress().subspan(r.region.offset - frame.egress.offset, r.region.bytes);
}

void RankProgramImpl::copy_result(std::int32_t rows, int width, SampleKind kind) {
    const auto begin = frame.sampled_ids->region.offset;
    const auto bytes = width > 1 || (parameters.dflash2 && kind == SampleKind::NextToken)
                           ? frame.egress.bytes
                           : std::size_t(rows) * sizeof(TokenId);
    copy_bytes_async(resources.egress().subspan(0, bytes), resources.fixed().subspan(begin, bytes),
                     cuda);
}

void RankProgramImpl::sample(std::int32_t b, SampleKind kind) {
    const auto& io    = frame;
    const auto& local = parameters.profile->local;
    auto logits       = resources.packed(*io.logits, {dimension(local.vocabulary.size), 1, b});
    auto ids          = resources.packed(*io.sampled_ids, {b});
    auto positions    = resources.tensor(io.rows.sampling_positions).slice(0, 0, b);
    const auto* configs =
        static_cast<const ops::SamplingConfig*>(resources.tensor(*io.sampling).data);
    const int purpose =
        kind == SampleKind::FirstToken ? ops::kSamplePurposePrefill : ops::kSamplePurposeDecode;
    const auto live      = row(io.rows.live_rows, b);
    Tensor probabilities = parameters.dflash2 && kind == SampleKind::NextToken
                               ? row(io.top1_probabilities, b)
                               : Tensor{};
    Vocabulary{local.vocabulary.begin, parameters.profile->public_tokens, resources.workspace, cuda}
        .sample(logits, configs, live, live, positions, purpose, ids, probabilities);
}

void RankProgramImpl::score() {
    auto& f          = *compute;
    const auto& work = std::get<ScoreWork>(f.request.work.operation);
    if (f.score_at == work.targets.size()) {
        timer.observe_result(f.gpu);
        if (resources.compute_actions->occupied()) resources.compute_actions->finish();
        events.emplace_back(runtime::ResultReady<ExecutionTypes>{
            f.request.ticket, Result(ScoreResult{static_cast<std::uint32_t>(work.row.ids.size()),
                                                 std::move(f.scores)})});
        f.phase = ComputePhase::PendingCommit;
        return;
    }
    const int n = static_cast<int>(std::min<std::size_t>(1024, work.targets.size() - f.score_at));
    const auto& local = parameters.profile->local;
    const auto domain = extent(parameters.profile->public_tokens);
    // Fork: slot 0 of a column is its next token, slots 1..k its reference tokens.
    const auto k    = work.readout.reference_count;
    const int slots = dimension(k + 1ULL);
    auto scope      = resources.workspace.scope();
    auto logits     = resources.workspace.alloc(DType::BF16, {dimension(local.vocabulary.size), n});
    auto targets    = resources.workspace.alloc(DType::I32, {slots, n});
    auto output     = resources.workspace.alloc(DType::FP32, {slots, n});
    auto best       = resources.workspace.alloc(DType::I32, {n});
    auto best_logprob = resources.workspace.alloc(DType::FP32, {n});
    auto* input       = static_cast<TokenId*>(resources.score_targets().data);
    for (int column = 0; column < n; ++column) {
        const auto index      = f.score_at + static_cast<std::size_t>(column);
        input[column * slots] = work.targets[index];
        std::copy_n(work.readout.reference_tokens.begin() + static_cast<std::ptrdiff_t>(index * k),
                    k, input + column * slots + 1);
    }
    copy_bytes_async({targets.data, targets.bytes(), cuda.device()},
                     {input, targets.bytes(), Device::cpu(), true}, cuda);
    const auto hidden = f.hidden.slice(1, work.first_target_column + f.score_at, n);
    if (work.readout.capture_hidden_rows) {
        const auto at        = f.scores.hidden_rows.size();
        f.scores.hidden_size = static_cast<std::uint32_t>(hidden.ne[0]);
        f.scores.hidden_rows.resize(at + hidden.numel());
        copy_bytes({f.scores.hidden_rows.data() + at, hidden.bytes(), Device::cpu()},
                   {hidden.data, hidden.bytes(), cuda.device()}, cuda);
    }
    ops::linear(hidden, parameters.text.head.weight, logits, parameters.text.head.policy,
                resources.workspace, cuda);
    ops::logit_softcap(logits, parameters.profile->config.text.final_logit_softcapping, logits,
                       cuda, parameters.profile->config.text.output_multiplier);
    // Every readout below reads these same softcapped logits.
    ops::target_logprobs(logits, targets, domain, output, cuda);
    copy_bytes_async(resources.egress().subspan(0, output.bytes()),
                     {output.data, output.bytes(), cuda.device()}, cuda);
    if (k) {
        {
            // Greedy top-1 per scored column; ties prefer the lower id.
            auto greedy = resources.workspace.scope();
            auto top1   = resources.workspace.alloc(DType::FP32, {n});
            Vocabulary{local.vocabulary.begin, parameters.profile->public_tokens,
                       resources.workspace, cuda}
                .propose_greedy(logits.view({logits.ne[0], 1, n}), {}, best, top1);
        }
        ops::target_logprobs(logits, best, domain, best_logprob, cuda);
        auto offset = output.bytes();
        copy_bytes_async(resources.egress().subspan(offset, best.bytes()),
                         {best.data, best.bytes(), cuda.device()}, cuda);
        offset += best.bytes();
        copy_bytes_async(resources.egress().subspan(offset, best_logprob.bytes()),
                         {best_logprob.data, best_logprob.bytes(), cuda.device()}, cuda);
    }
    f.score_count = static_cast<std::uint32_t>(n);
    timer.record_result();
    compute_done.record(cuda.stream());
    f.phase = ComputePhase::AwaitScore;
}

} // namespace ninfer::models::muse_glimmer::detail
