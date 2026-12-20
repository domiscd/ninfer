#include "models/muse_glimmer/execution/profile.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ninfer::models::muse_glimmer::execution {
namespace {

class Describe {
public:
    explicit Describe(std::span<const BoundWeight> weights) : weights_(weights) {}

    ops::LinearProfile linear(WeightId id, std::uint32_t use_index = 0) const {
        const auto input = weight_input(weights_, WeightUseId{id, use_index});
        return ops::describe_linear_weight({&input, 1});
    }

    ops::LinearProfile linear(std::initializer_list<WeightId> ids) const {
        std::vector<ops::WeightInput> inputs;
        inputs.reserve(ids.size());
        for (const auto id : ids) inputs.push_back(weight_input(weights_, id));
        return ops::describe_linear_weight(inputs);
    }

private:
    std::span<const BoundWeight> weights_;
};

} // namespace

std::shared_ptr<const ModelProfile> describe_model(const ModelDefinition& definition,
                                                   std::span<const BoundWeight> weights,
                                                   const RankPlan& rank) {
    if (rank.size != 1)
        throw std::invalid_argument("MuseGlimmer currently supports single-rank only");
    auto out                 = std::make_shared<ModelProfile>();
    out->config              = definition.config();
    out->options             = definition.options();
    out->local               = {rank.rank, rank.size, rank.vocabulary};
    const auto& res          = definition.resources();
    out->public_tokens       = res.text.public_token_count;
    out->control_token_limit = res.control_token_limit();

    const auto& w = definition.weights();
    const Describe d(weights);
    out->text.head = d.linear(w.text.head);
    out->text.layers.reserve(w.text.layers.size());
    for (const auto& l : w.text.layers) {
        out->text.layers.push_back({d.linear({l.q, l.k, l.v, l.gate}), d.linear(l.output),
                                    d.linear({l.gate_proj, l.up_proj}), d.linear(l.down_proj)});
    }
    if (w.vision) {
        const auto& raw = *w.vision;
        auto& v         = out->vision.emplace();
        v.patch         = d.linear(raw.patch_embedding);
        v.adapter_in    = d.linear(raw.adapter_in);
        v.adapter_out   = d.linear(raw.adapter_out);
        v.projection    = d.linear(raw.projection);
        for (const auto& l : raw.layers)
            v.layers.push_back({d.linear({l.query, l.key, l.value}), d.linear(l.output),
                                d.linear(l.fc1), d.linear(l.fc2)});
    }
    if (w.dflash2) {
        const auto& draft    = *w.dflash2;
        auto& v              = out->dflash2.emplace();
        v.feature_projection = d.linear(draft.feature_projection);
        v.hidden_projection  = d.linear(draft.selector->hidden_projection);
        for (const auto& l : draft.layers) {
            const auto& a = l.attention;
            v.layers.push_back({
                d.linear({a.query, a.key, a.value}),
                d.linear({a.context_key, a.context_value}),
                d.linear(a.output),
                d.linear({l.mlp.gate, l.mlp.up}),
                d.linear(l.mlp.down),
                d.linear(l.attention_conv->kernel_projection),
                d.linear(l.mlp_conv->kernel_projection),
            });
        }
    }
    return out;
}

} // namespace ninfer::models::muse_glimmer::execution
