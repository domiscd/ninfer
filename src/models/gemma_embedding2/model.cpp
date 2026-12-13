#include "models/gemma_embedding2/model.h"

#include "core/weight_view.h"
#include "ninfer/ops/weight_input.h"

#include <array>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::gemma_embedding2 {
namespace {

template <class Fn>
auto with_context(const std::string& name, Fn&& fn) {
    try {
        return fn();
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(name + ": " + error.what());
    }
}

ops::SingleProjectionWeight prepare_single(const ModelShard& model, WeightId id) {
    return with_context(model.weight(id).name,
                        [&] { return ops::prepare_linear_weight(model.input(id)); });
}

Tensor prepare_tensor(const ModelShard& model, WeightId id) {
    const auto& bound = model.weight(id);
    return with_context(bound.name, [&] { return parameter_tensor(bound); });
}

} // namespace

ModelShard::ModelShard(std::shared_ptr<const ModelDefinition> definition,
                       artifact::MaterializedArtifact backing, std::vector<BoundWeight> weights)
    : definition_(std::move(definition)), backing_(std::move(backing)),
      weights_(std::move(weights)) {}

Parameters::Parameters(const ModelShard& source)
    : model(source), config(source.config()),
      device_weight_bytes(source.storage_stats().device_capacity_bytes) {
    const auto& def    = source.definition();
    const auto& w      = def.weights();
    const auto scales  = def.layer_output_scales();

    embedding            = native_weight(source.weight(w.embedding).view);
    per_layer_model_proj = prepare_single(source, w.per_layer_model_proj);
    per_layer_proj_norm  = prepare_tensor(source, w.per_layer_proj_norm);
    final_norm           = prepare_tensor(source, w.final_norm);
    output_proj          = prepare_single(source, w.output_proj);

    layers.reserve(config.num_hidden_layers);
    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        const auto& lw       = w.layers[i];
        const std::string p  = "text/layers/" + std::to_string(i);
        LayerParameters lp{};
        lp.is_full_attention = config.is_full_attention(i);
        lp.attn_input_norm   = prepare_tensor(source, lw.attn_input_norm);
        lp.attn_qkv          = with_context(p + "/attention/qkv", [&] {
            const std::array qkv{
                source.input(lw.attn_query),
                source.input(lw.attn_key),
                source.input(lw.attn_value),
            };
            return ops::prepare_linear_weight(qkv);
        });
        lp.attn_q_norm    = prepare_tensor(source, lw.attn_q_norm);
        lp.attn_k_norm    = prepare_tensor(source, lw.attn_k_norm);
        lp.attn_output    = prepare_single(source, lw.attn_output);
        lp.attn_post_norm = prepare_tensor(source, lw.attn_post_norm);
        lp.ffn_input_norm = prepare_tensor(source, lw.ffn_input_norm);
        lp.ffn_gate_up    = with_context(p + "/ffn/gate_up", [&] {
            const std::array gate_up{
                source.input(lw.ffn_gate),
                source.input(lw.ffn_up),
            };
            return ops::prepare_linear_weight(gate_up);
        });
        lp.ffn_down           = prepare_single(source, lw.ffn_down);
        lp.ffn_post_norm      = prepare_tensor(source, lw.ffn_post_norm);
        lp.ple_input_gate     = prepare_single(source, lw.ple_input_gate);
        lp.ple_proj           = prepare_single(source, lw.ple_proj);
        lp.ple_post_norm      = prepare_tensor(source, lw.ple_post_norm);
        lp.layer_output_scale = scales[i];
        layers.push_back(std::move(lp));
    }

    if (w.vision && config.vision) {
        const auto& vw = *w.vision;
        VisionParameters vp{};
        vp.patch_input_proj  = prepare_single(source, vw.patch_input_proj);
        vp.patch_pos_table   = prepare_tensor(source, vw.patch_pos_table);
        vp.embed_vision_proj = prepare_single(source, vw.embed_vision_proj);
        vp.layers.reserve(vw.layers.size());
        for (std::uint32_t i = 0; i < vw.layers.size(); ++i) {
            const auto& vlw     = vw.layers[i];
            const std::string p = "vision/layers/" + std::to_string(i);
            VisionLayerParameters vlp{};
            vlp.attn_input_norm = prepare_tensor(source, vlw.attn_input_norm);
            vlp.attn_qkv        = with_context(p + "/attention/qkv", [&] {
                const std::array qkv{
                    source.input(vlw.attn_query),
                    source.input(vlw.attn_key),
                    source.input(vlw.attn_value),
                };
                return ops::prepare_linear_weight(qkv);
            });
            vlp.attn_q_norm    = prepare_tensor(source, vlw.attn_q_norm);
            vlp.attn_k_norm    = prepare_tensor(source, vlw.attn_k_norm);
            vlp.attn_output    = prepare_single(source, vlw.attn_output);
            vlp.attn_post_norm = prepare_tensor(source, vlw.attn_post_norm);
            vlp.ffn_input_norm = prepare_tensor(source, vlw.ffn_input_norm);
            vlp.ffn_gate_up    = with_context(p + "/ffn/gate_up", [&] {
                const std::array gate_up{
                    source.input(vlw.ffn_gate),
                    source.input(vlw.ffn_up),
                };
                return ops::prepare_linear_weight(gate_up);
            });
            vlp.ffn_down      = prepare_single(source, vlw.ffn_down);
            vlp.ffn_post_norm = prepare_tensor(source, vlw.ffn_post_norm);
            vp.layers.push_back(std::move(vlp));
        }
        vision = std::move(vp);
    }

    if (w.audio && config.audio) {
        const auto& aw          = *w.audio;
        const auto audio_clips  = def.audio_layer_clip_bounds();
        AudioParameters ap{};
        ap.sscp_l0_conv       = prepare_tensor(source, aw.sscp_l0_conv);
        ap.sscp_l0_norm       = prepare_tensor(source, aw.sscp_l0_norm);
        ap.sscp_l1_conv       = prepare_tensor(source, aw.sscp_l1_conv);
        ap.sscp_l1_norm       = prepare_tensor(source, aw.sscp_l1_norm);
        ap.sscp_input_proj    = prepare_single(source, aw.sscp_input_proj);
        ap.output_proj_weight = prepare_single(source, aw.output_proj_weight);
        ap.output_proj_bias   = prepare_tensor(source, aw.output_proj_bias);
        ap.embed_audio_proj   = prepare_single(source, aw.embed_audio_proj);
        ap.layers.reserve(aw.layers.size());
        for (std::uint32_t i = 0; i < aw.layers.size(); ++i) {
            const auto& alw     = aw.layers[i];
            const std::string p = "audio/layers/" + std::to_string(i);
            AudioLayerParameters alp{};
            alp.ff1_pre_norm  = prepare_tensor(source, alw.ff1_pre_norm);
            alp.ff1_linear1   = prepare_single(source, alw.ff1_linear1);
            alp.ff1_linear2   = prepare_single(source, alw.ff1_linear2);
            alp.ff1_post_norm = prepare_tensor(source, alw.ff1_post_norm);
            alp.attn_pre_norm = prepare_tensor(source, alw.attn_pre_norm);
            alp.attn_qkv      = with_context(p + "/attention/qkv", [&] {
                const std::array qkv{
                    source.input(alw.attn_query),
                    source.input(alw.attn_key),
                    source.input(alw.attn_value),
                };
                return ops::prepare_linear_weight(qkv);
            });
            alp.attn_query           = prepare_single(source, alw.attn_query);
            alp.attn_key             = prepare_single(source, alw.attn_key);
            alp.attn_value           = prepare_single(source, alw.attn_value);
            alp.attn_relative_k_proj = prepare_single(source, alw.attn_relative_k_proj);
            alp.attn_per_dim_scale   = prepare_tensor(source, alw.attn_per_dim_scale);
            alp.attn_post            = prepare_single(source, alw.attn_post);
            alp.attn_post_norm       = prepare_tensor(source, alw.attn_post_norm);
            alp.lconv_pre_norm       = prepare_tensor(source, alw.lconv_pre_norm);
            alp.lconv_linear_start   = prepare_single(source, alw.lconv_linear_start);
            alp.lconv_depthwise_conv = prepare_tensor(source, alw.lconv_depthwise_conv);
            alp.lconv_conv_norm      = prepare_tensor(source, alw.lconv_conv_norm);
            alp.lconv_linear_end     = prepare_single(source, alw.lconv_linear_end);
            alp.ff2_pre_norm         = prepare_tensor(source, alw.ff2_pre_norm);
            alp.ff2_linear1          = prepare_single(source, alw.ff2_linear1);
            alp.ff2_linear2          = prepare_single(source, alw.ff2_linear2);
            alp.ff2_post_norm        = prepare_tensor(source, alw.ff2_post_norm);
            alp.norm_out             = prepare_tensor(source, alw.norm_out);
            alp.clip_bounds          = audio_clips[i];
            const auto& cq           = alp.clip_bounds.at(spec::audio::kClipAttnQuery);
            const auto& ck           = alp.clip_bounds.at(spec::audio::kClipAttnKey);
            const auto& cv           = alp.clip_bounds.at(spec::audio::kClipAttnValue);
            alp.qkv_shared_input_clip =
                (cq.input_min == ck.input_min && cq.input_min == cv.input_min &&
                 cq.input_max == ck.input_max && cq.input_max == cv.input_max);
            ap.layers.push_back(std::move(alp));
        }
        audio = std::move(ap);
    }
}

} // namespace ninfer::models::gemma_embedding2
