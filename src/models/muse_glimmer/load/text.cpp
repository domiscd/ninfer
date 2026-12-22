#include "models/muse_glimmer/load/bindings.h"

namespace ninfer::models::muse_glimmer::loading {

TextWeights bind_text(Bindings& b, const TextConfig& c) {
    const auto h = c.hidden, f = c.intermediate;
    const auto q = c.full_attention.query_width(), kv = c.full_attention.kv_width();
    TextWeights out;
    out.embedding  = b.parameter("text/token_embedding", {c.vocabulary, h}, {});
    out.head       = b.parameter("text/output_head", {c.vocabulary, h}, {"text/normalized"});
    out.final_norm = b.direct("text/norm", {h}, QType::BF16);
    for (std::size_t i = 0; i < c.layers.size(); ++i) {
        const auto p     = "text/layers/" + std::to_string(i) + "/";
        const auto norm  = [&](const char* role) { return b.direct(p + role, {h}, QType::BF16); };
        const auto input = p + "attention_input";
        out.layers.push_back({
            norm("input_layernorm"),
            norm("post_attention_layernorm"),
            norm("pre_feedforward_layernorm"),
            norm("post_feedforward_layernorm"),
            b.parameter(p + "attention/q", {q, h}, {input}),
            b.parameter(p + "attention/k", {kv, h}, {input}),
            b.parameter(p + "attention/v", {kv, h}, {input}),
            b.parameter(p + "attention/gate", {q, h}, {input}),
            b.parameter(p + "attention/o", {h, q}, {p + "gated"}),
            b.parameter(p + "mlp/gate", {f, h}, {p + "mlp_input"}),
            b.parameter(p + "mlp/up", {f, h}, {p + "mlp_input"}),
            b.parameter(p + "mlp/down", {h, f}, {p + "swiglu"}),
        });
    }
    return out;
}

} // namespace ninfer::models::muse_glimmer::loading
