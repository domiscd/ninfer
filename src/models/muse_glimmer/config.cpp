#include "models/muse_glimmer/config.h"

#include "artifact/schema.h"

#include <cmath>
#include <string>

namespace ninfer::models::muse_glimmer {
namespace {
using artifact::ArtifactError;
using artifact::Json;

std::uint32_t uint_field(const Json& object, const char* name, bool positive = true) {
    const auto value = artifact::require_u64(object.at(name), name, positive);
    if (value > UINT32_MAX) throw ArtifactError(std::string(name) + ": value exceeds uint32");
    return static_cast<std::uint32_t>(value);
}

float float_field(const Json& object, const char* name) {
    if (!object.at(name).is_number())
        throw ArtifactError(std::string(name) + ": expected a finite number");
    const auto value = object.at(name).get<float>();
    if (!std::isfinite(value))
        throw ArtifactError(std::string(name) + ": expected a finite number");
    return value;
}

float positive_float(const Json& object, const char* name) {
    const auto value = float_field(object, name);
    if (value <= 0.0F) throw ArtifactError(std::string(name) + ": expected a positive number");
    return value;
}

void expect(const Json& object, const char* name, const Json& value) {
    if (object.at(name) != value)
        throw ArtifactError(std::string("MuseGlimmer ") + name + ": unsupported model semantics");
}

const Json& companion(const artifact::Directory& directory, const char* name) {
    const auto& component = directory.component(name);
    if (component.target != "text")
        throw ArtifactError(std::string("MuseGlimmer ") + name + ": target must be text");
    return component.config;
}

VisionConfig parse_vision(const Json& c, std::uint32_t text_hidden) {
    expect(c, "model_type", "muse_glimmer_vision");
    expect(c, "hidden_act", "gelu");
    expect(c, "projector_hidden_act", "gelu");
    expect(c, "use_ij_pos_encoding", true);
    expect(c, "video_compression_ratio", 4);
    expect(c, "image_token_id", 200092);
    expect(c, "video_token_id", 200091);
    expect(c, "max_position_embeddings", 1024);
    expect(c.at("rope_parameters"), "rope_type", "default");
    expect(c.at("rope_parameters"), "rope_theta", 10000.0);
    VisionConfig out{};
    out.depth                 = uint_field(c, "num_hidden_layers");
    out.hidden                = uint_field(c, "hidden_size");
    out.heads                 = uint_field(c, "num_attention_heads");
    out.head_dim              = out.hidden / out.heads;
    out.intermediate          = uint_field(c, "intermediate_size");
    out.native_patch_size     = uint_field(c, "patch_size");
    out.temporal_patch_size   = uint_field(c, "patch_temporal");
    out.merge_size            = uint_field(c, "merge_size");
    out.posemb_grid_size      = uint_field(c, "pos_emb_height");
    out.projection_hidden_dim = uint_field(c, "projector_hidden_size");
    out.text_hidden           = text_hidden;
    out.norm_epsilon          = positive_float(c, "layer_norm_eps");
    if (out.depth != 50 || out.hidden != 1536 || out.heads != 16 || out.intermediate != 8960 ||
        out.native_patch_size != 14 || out.temporal_patch_size != 2 || out.merge_size != 2 ||
        out.posemb_grid_size != 32 || uint_field(c, "pos_emb_width") != 32 ||
        out.projection_hidden_dim != 4096 || out.norm_epsilon != 1e-5f ||
        c.at("layer_types").size() != out.depth)
        throw ArtifactError("unsupported Muse Glimmer vision geometry");
    for (std::uint32_t i = 0; i < out.depth; ++i) {
        const bool full = i % 4 == 3 || i == 49;
        if (c.at("layer_types").at(i) != (full ? "full_attention" : "window_attention"))
            throw ArtifactError("unsupported Muse Glimmer vision schedule");
        out.global.push_back(full);
    }
    return out;
}

TextConfig parse_text(const Json& c) {
    expect(c, "architectures", Json::array({"MuseGlimmerForConditionalGeneration"}));
    expect(c, "model_type", "muse_glimmer_text");
    expect(c, "hidden_activation", "silu");
    expect(c, "attention_bias", false);
    expect(c, "tie_word_embeddings", false);
    expect(c, "bos_token_id", 200000);
    expect(c, "eos_token_id", 200001);
    expect(c, "pad_token_id", 200018);
    TextConfig t{};
    t.hidden                  = uint_field(c, "hidden_size");
    t.intermediate            = uint_field(c, "intermediate_size");
    t.vocabulary              = uint_field(c, "vocab_size");
    t.unpadded_vocabulary     = uint_field(c, "unpadded_vocab_size");
    t.max_context             = uint_field(c, "max_position_embeddings");
    t.norm_epsilon            = positive_float(c, "rms_norm_eps");
    t.post_epsilon            = positive_float(c, "post_norm_eps");
    t.query_scale             = positive_float(c, "qk_scale_factor");
    t.final_logit_softcapping = positive_float(c, "final_logit_softcapping");
    t.output_multiplier       = positive_float(c, "output_multiplier");
    t.full_attention  = {uint_field(c, "num_attention_heads"), uint_field(c, "num_key_value_heads"),
                         uint_field(c, "head_dim")};
    t.sliding_window  = uint_field(c, "sliding_window");
    const auto depth  = uint_field(c, "num_hidden_layers");
    const auto& types = c.at("layer_types");
    const auto& theta = c.at("layer_rope_theta");
    if (t.hidden != 6656 || t.intermediate != 19968 || t.vocabulary != 202112 ||
        t.unpadded_vocabulary != 202048 || t.max_context > 1048576 ||
        t.full_attention.heads != 32 || t.full_attention.kv_heads != 2 ||
        t.full_attention.head_dim != 128 || t.sliding_window != 2048 || depth != 52 ||
        !types.is_array() || !theta.is_array() || types.size() != depth || theta.size() != depth)
        throw ArtifactError("unsupported Muse Glimmer text geometry");
    t.theta = 500000.f;
    for (std::uint32_t i = 0; i < depth; ++i) {
        const bool local = i % 4 != 3;
        if (types[i] != (local ? "sliding_attention" : "full_attention") ||
            theta[i] != (local ? t.theta : 0.f))
            throw ArtifactError("Muse Glimmer requires sliding RoPE and global NoPE layers");
        t.layers.push_back({local, local ? t.swa_layers++ : t.full_layers++});
    }
    return t;
}
} // namespace

Config parse_config(const artifact::Directory& directory, const LoadOptions& options) {
    if (options.yarn_factor) throw ArtifactError("Muse Glimmer does not support YaRN");
    if ((options.speculative != SpeculativeBackend::None && !options.dflash2()) ||
        !options.draft_model_path.empty() || options.proposal_head != ProposalHead::Full)
        throw ArtifactError("unsupported Muse Glimmer draft configuration");
    try {
        Config out{};
        out.text = parse_text(directory.component("text").config);
        if (options.dflash2()) {
            const auto& c = out.text;
            auto d        = dflash::parse_config(directory.component("dflash2"),
                                                 {c.hidden, c.unpadded_vocabulary, 52}, true);
            if (d.is_causal || d.num_hidden_layers != 5 || d.full_layer_count() ||
                d.sliding_window != c.sliding_window || d.training_block_size != 16 ||
                d.attention.num_key_value_heads != 8 || d.attention.head_dim != 128 ||
                d.attention.num_attention_heads != 32 || d.intermediate_size != c.intermediate ||
                d.target_layer_ids != std::vector<std::uint32_t>{1, 13, 25, 37, 49} ||
                d.mask_token_id != 201818 || d.dflash2->conv_kernel_size != 2 ||
                d.dflash2->conv_group_size != 16 || d.dflash2->selector_rank != 256 ||
                d.dflash2->selector_top_k != 16 || d.rope_theta != c.theta ||
                d.max_position_embeddings < c.max_context)
                throw ArtifactError("unsupported Muse Glimmer assistant geometry");
            out.dflash2 = std::move(d);
        }
        if (options.vision) {
            out.vision = parse_vision(companion(directory, "vision"), out.text.hidden);
            out.vision->perception_epsilon = out.text.norm_epsilon;
        }
        return out;
    } catch (const Json::exception& error) {
        throw ArtifactError(std::string("invalid Muse Glimmer config: ") + error.what());
    }
}

} // namespace ninfer::models::muse_glimmer
