#include "models/muse_glimmer/execution/parameters.h"

#include <stdexcept>

namespace ninfer::models::muse_glimmer::execution {
namespace {

class Prepare {
public:
    explicit Prepare(const ModelShard& model) : model_(model) {}

    LinearParameters linear(WeightId id, std::uint32_t use_index = 0) const {
        const auto input = model_.input(WeightUseId{id, use_index});
        return ops::prepare_linear_weight({&input, 1});
    }

    LinearParameters linear(std::initializer_list<WeightId> ids) const {
        std::vector<ops::WeightInput> inputs;
        inputs.reserve(ids.size());
        for (const auto id : ids) inputs.push_back(model_.input(id));
        return ops::prepare_linear_weight(inputs);
    }

    Tensor tensor(WeightId id) const { return parameter_tensor(model_.weight(id)); }

private:
    const ModelShard& model_;
};

} // namespace

Parameters::Parameters(const ModelShard& model, std::shared_ptr<const ModelProfile> profile)
    : profile(std::move(profile)), overlays(model.overlays()),
      device_weight_bytes(model.storage_stats().device_capacity_bytes),
      host_weight_bytes(model.storage_stats().host_capacity_bytes) {
    if (!this->profile || this->profile->local.rank != model.rank_plan().rank ||
        this->profile->local.size != model.rank_plan().size ||
        this->profile->options != model.definition().options()) {
        throw std::invalid_argument("MuseGlimmer Parameters require their selected rank profile");
    }
    const Prepare p(model);
    const auto& w   = model.definition().weights();
    text.embedding  = native_weight(model.weight(w.text.embedding).view);
    text.final_norm = p.tensor(w.text.final_norm);
    text.head       = p.linear(w.text.head);
    text.layers.reserve(w.text.layers.size());
    for (const auto& l : w.text.layers) {
        text.layers.push_back({p.tensor(l.input_norm), p.tensor(l.post_attn_norm),
                               p.tensor(l.pre_ffn_norm), p.tensor(l.post_ffn_norm),
                               p.linear({l.q, l.k, l.v, l.gate}), p.linear(l.output),
                               p.linear({l.gate_proj, l.up_proj}), p.linear(l.down_proj)});
    }
    if (w.vision) {
        const auto& raw      = *w.vision;
        auto& v              = vision.emplace();
        v.patch              = p.linear(raw.patch_embedding);
        v.position_embedding = p.tensor(raw.position_embedding);
        v.pre_norm_weight    = p.tensor(raw.pre_norm_weight);
        v.pre_norm_bias      = p.tensor(raw.pre_norm_bias);
        v.post_norm_weight   = p.tensor(raw.post_norm_weight);
        v.post_norm_bias     = p.tensor(raw.post_norm_bias);
        v.adapter_in         = p.linear(raw.adapter_in);
        v.adapter_out        = p.linear(raw.adapter_out);
        v.projection         = p.linear(raw.projection);
        for (const auto& l : raw.layers)
            v.layers.push_back(
                {p.tensor(l.ln_1_weight), p.tensor(l.ln_1_bias), p.tensor(l.ln_2_weight),
                 p.tensor(l.ln_2_bias), p.linear({l.query, l.key, l.value}), p.linear(l.output),
                 p.linear(l.fc1), p.linear(l.fc2), p.tensor(l.query_bias), p.tensor(l.key_bias),
                 p.tensor(l.value_bias), p.tensor(l.output_bias), p.tensor(l.fc1_bias),
                 p.tensor(l.fc2_bias)});
    }
    if (w.dflash2) {
        const auto& draft      = *w.dflash2;
        auto& v                = dflash2.emplace();
        v.feature_projection   = p.linear(draft.feature_projection);
        v.hidden_projection    = p.linear(draft.selector->hidden_projection);
        v.context_norm         = p.tensor(draft.context_norm);
        v.final_norm           = p.tensor(draft.final_norm);
        v.predecessor_codebook = p.tensor(draft.selector->predecessor_codebook);
        v.successor_codebook   = p.tensor(draft.selector->successor_codebook);
        for (const auto& l : draft.layers) {
            const auto& a = l.attention;
            v.layers.push_back({
                p.linear({a.query, a.key, a.value}),
                p.linear({a.context_key, a.context_value}),
                p.linear(a.output),
                p.linear({l.mlp.gate, l.mlp.up}),
                p.linear(l.mlp.down),
                p.linear(l.attention_conv->kernel_projection),
                p.linear(l.mlp_conv->kernel_projection),
                p.tensor(l.input_norm),
                p.tensor(l.post_attention_norm),
                p.tensor(a.query_norm),
                p.tensor(a.key_norm),
                p.tensor(l.attention_conv->base_kernel),
                p.tensor(l.mlp_conv->base_kernel),
            });
        }
    }
}

} // namespace ninfer::models::muse_glimmer::execution
