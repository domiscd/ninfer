#include "models/muse_glimmer/program/internal.h"

#include <algorithm>
#include <iterator>
#include <optional>
#include <stdexcept>

// Fork: token distribution readouts. Each readout reads the BF16 logits the sampler or the
// DFlash2 acceptance consumed (head projection followed by the final logit softcap, in place),
// over the public vocabulary, with the row's grammar mask when the row is constrained.

namespace ninfer::models::muse_glimmer::detail {

void RankProgramImpl::install_readouts() {
    const auto& work    = compute->request.work;
    const auto rows     = work_rows(work);
    const auto* forward = std::get_if<ForwardWork>(&work.operation);
    const bool prompt   = forward && forward->readout && !forward->readout->next_ids.empty();
    if (!prompt &&
        std::ranges::none_of(rows, [](const WorkRow& row) { return row.logprobs.enabled; }))
        return;
    if (!resources.readout)
        throw std::logic_error("MuseGlimmer distribution readout was not planned");
    for (std::size_t b = 0; b < rows.size(); ++b)
        if (rows[b].logprobs.enabled) resources.readout->install(extent(b), rows[b].logprobs, cuda);
    if (prompt) {
        resources.readout->install(0, forward->readout->options, cuda);
        resources.readout->install_prompt(forward->readout->next_ids, cuda);
    }
}

// Sampled slot i of every route owns logits column i ({V,1,i} for one sampled token, {V,j,i}
// for DFlash2 verify column j), sampled-id slot i and grammar-mask slot i; the readout row is
// the logical Work row.
void RankProgramImpl::enqueue_round_readout() {
    auto& f = *compute;
    if (!resources.readout) return;
    const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
    const auto* spec    = std::get_if<SpeculativeWork>(&f.request.work.operation);
    if (!spec && (!forward || forward->sample == SampleKind::None)) return;
    const auto rows    = work_rows(f.request.work);
    const auto members = f.sampling_members();
    if (std::ranges::none_of(members, [&](auto m) { return rows[m].logprobs.enabled; })) return;
    const int width       = spec ? f.batch.tokens : 1;
    const int slots       = f.packed ? extent(members.size()) : f.batch.rows;
    const auto vocabulary = dimension(parameters.profile->local.vocabulary.size);
    auto logits           = resources.packed(*frame.logits, {vocabulary, width, slots});
    auto ids              = resources.packed(*frame.sampled_ids, {width, slots});
    const auto masks      = resources.tensor(*frame.grammar_masks);
    for (std::size_t slot = 0; slot < members.size(); ++slot) {
        const auto logical = members[slot];
        const auto& row    = rows[logical];
        if (!row.logprobs.enabled) continue;
        const int b     = extent(slot);
        const int count = spec ? dimension(spec->draft_extents[logical] + 1ULL) : 1;
        auto columns    = logits.slice(2, b, 1).slice(1, 0, count).view({vocabulary, count});
        auto sampled    = ids.slice(1, b, 1).slice(0, 0, count).view({count});
        std::optional<Tensor> allowed;
        if (row.constrained && slot < f.row_mask_modes.size() &&
            f.row_mask_modes[slot] != models::GrammarMaskMode::Unconstrained) {
            const int mask_cols =
                f.row_mask_modes[slot] == models::GrammarMaskMode::Broadcast ? 1 : count;
            allowed = masks.slice(2, b, 1).slice(1, 0, mask_cols).view({masks.ne[0], mask_cols});
        }
        resources.readout->enqueue_round(
            extent(logical), columns, sampled, allowed ? &*allowed : nullptr,
            extent(parameters.profile->public_tokens), row.logprobs, cuda);
    }
}

// Projects each requested prompt position of the exclusive window through the head and the
// softcap. Runs before the window's own sampling head, which reuses the logits buffer.
void RankProgramImpl::enqueue_prompt_readout() {
    auto& f = *compute;
    f.prompt_indices.clear();
    const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
    if (!forward || !forward->readout || !f.tokens) return;
    if (forward->rows.size() != 1)
        throw std::logic_error("MuseGlimmer prompt readout window is not exclusive");
    const auto& requested = *forward->readout;
    const auto begin      = forward->rows.front().main_frontier;
    if (requested.feature_position) {
        const auto column = extent(*requested.feature_position - begin);
        resources.readout->enqueue_feature(
            f.hidden.slice(1, column, 1).view({dimension(parameters.profile->config.text.hidden)}),
            cuda);
    }
    const auto vocabulary = dimension(parameters.profile->local.vocabulary.size);
    for (std::size_t i = 0; i < requested.options.prompt_positions.size(); ++i) {
        const auto position = requested.options.prompt_positions[i];
        if (position < begin || position - begin >= f.tokens) continue;
        auto scope = resources.workspace.scope();
        project_head(f.hidden.slice(1, extent(position - begin), 1));
        resources.readout->enqueue_prompt(i, resources.packed(*frame.logits, {vocabulary, 1}),
                                          extent(parameters.profile->public_tokens),
                                          requested.options, cuda);
        f.prompt_indices.push_back(i);
    }
}

void RankProgramImpl::collect_readout(std::size_t b, RowResult& output) {
    const auto& f    = *compute;
    const auto& work = f.request.work;
    const auto& row  = work_rows(work)[b];
    if (!output.tokens.empty() && row.logprobs.enabled) {
        const auto* spec = std::get_if<SpeculativeWork>(&work.operation);
        output.logprobs  = resources.readout->collect_round(
            extent(b), spec ? spec->draft_extents[b] + 1U : 1U, output.tokens, row.logprobs);
    }
    const auto* forward = std::get_if<ForwardWork>(&work.operation);
    if (b != 0 || !forward || !forward->readout) return;
    const auto& requested = *forward->readout;
    if (requested.feature_position)
        output.reasoning_features = resources.readout->collect_feature();
    if (const auto layers = requested.hidden_layers.size(); layers && f.tokens) {
        const auto width          = parameters.profile->config.text.hidden;
        output.prompt_hidden_size = width;
        if (layers == 1) {
            output.prompt_hidden_rows = std::move(compute->hidden_capture);
        } else {
            output.prompt_hidden_rows.resize(f.hidden_capture.size());
            for (std::size_t t = 0; t < f.tokens; ++t)
                for (std::size_t k = 0; k < layers; ++k)
                    std::copy_n(f.hidden_capture.data() + (k * f.tokens + t) * width, width,
                                output.prompt_hidden_rows.data() + (t * layers + k) * width);
        }
    }
    for (const auto index : f.prompt_indices)
        output.prompt_logprobs.push_back(resources.readout->collect_prompt(
            index, forward->readout->next_ids.at(index), forward->readout->options));
}

} // namespace ninfer::models::muse_glimmer::detail
