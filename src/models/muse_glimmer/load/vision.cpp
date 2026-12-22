#include "models/muse_glimmer/load/bindings.h"

#include <string>

namespace ninfer::models::muse_glimmer::loading {

VisionWeights bind_vision(Bindings& b, const VisionConfig& c) {
    const auto h      = c.hidden;
    const auto grid   = std::uint64_t(c.posemb_grid_size) * c.posemb_grid_size;
    const auto linear = [&](const std::string& name, std::uint64_t output, std::uint64_t input,
                            const std::string& use) {
        return b.parameter(name, {output, input}, {use});
    };

    VisionWeights out;
    out.patch_embedding    = linear("vision/patch", h, c.patch_width(), "vision/pixels");
    out.position_embedding = b.direct("vision/position", {grid, h}, QType::BF16);
    out.pre_norm_weight    = b.direct("vision/ln_pre_weight", {h}, QType::BF16);
    out.pre_norm_bias      = b.direct("vision/ln_pre_bias", {h}, QType::BF16);

    out.layers.reserve(c.depth);
    for (std::uint32_t i = 0; i < c.depth; ++i) {
        const auto p = "vision/layers/" + std::to_string(i) + "/";
        VisionBlockWeights layer;
        layer.ln_1_weight = b.direct(p + "norm1_weight", {h}, QType::BF16);
        layer.ln_1_bias   = b.direct(p + "norm1_bias", {h}, QType::BF16);
        layer.ln_2_weight = b.direct(p + "norm2_weight", {h}, QType::BF16);
        layer.ln_2_bias   = b.direct(p + "norm2_bias", {h}, QType::BF16);
        layer.query       = linear(p + "attention/q", h, h, p + "attention_input");
        layer.key         = linear(p + "attention/k", h, h, p + "attention_input");
        layer.value       = linear(p + "attention/v", h, h, p + "attention_input");
        layer.query_bias  = b.direct(p + "attention/q_bias", {h}, QType::BF16);
        layer.key_bias    = b.direct(p + "attention/k_bias", {h}, QType::BF16);
        layer.value_bias  = b.direct(p + "attention/v_bias", {h}, QType::BF16);
        layer.output      = linear(p + "attention/o", h, h, p + "attended");
        layer.output_bias = b.direct(p + "attention/o_bias", {h}, QType::BF16);
        layer.fc1         = linear(p + "mlp/fc1", c.intermediate, h, p + "mlp_input");
        layer.fc1_bias    = b.direct(p + "mlp/fc1_bias", {c.intermediate}, QType::BF16);
        layer.fc2         = linear(p + "mlp/fc2", h, c.intermediate, p + "activated");
        layer.fc2_bias    = b.direct(p + "mlp/fc2_bias", {h}, QType::BF16);
        out.layers.push_back(layer);
    }

    out.post_norm_weight = b.direct("vision/ln_post_weight", {h}, QType::BF16);
    out.post_norm_bias   = b.direct("vision/ln_post_bias", {h}, QType::BF16);
    out.adapter_in =
        linear("vision/adapter/fc1", c.projection_hidden_dim, c.merge_width(), "vision/shuffled");
    out.adapter_out = linear("vision/adapter/fc2", c.projection_hidden_dim, c.projection_hidden_dim,
                             "vision/adapter/activated");
    out.projection  = linear("vision/projection", c.text_hidden, c.projection_hidden_dim,
                             "vision/adapter/output");
    return out;
}

} // namespace ninfer::models::muse_glimmer::loading
