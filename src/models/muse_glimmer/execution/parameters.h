#pragma once

#include "models/muse_glimmer/execution/profile.h"
#include "models/muse_glimmer/model.h"
#include "ninfer/ops/projection_weights.h"

#include <memory>
#include <optional>
#include <vector>

namespace ninfer::models::muse_glimmer::execution {

using LinearParameters = ops::SingleProjectionWeight;

struct LayerParameters {
    Tensor input_norm, post_attn_norm, pre_ffn_norm, post_ffn_norm;
    LinearParameters qkvg, output, gate_up, down;
};

struct TextParameters {
    Weight embedding;
    Tensor final_norm;
    LinearParameters head;
    std::vector<LayerParameters> layers;
};

struct VisionLayerParameters {
    Tensor ln_1_weight, ln_1_bias, ln_2_weight, ln_2_bias;
    LinearParameters qkv, output, fc1, fc2;
    Tensor query_bias, key_bias, value_bias, output_bias, fc1_bias, fc2_bias;
};

struct VisionParameters {
    LinearParameters patch, adapter_in, adapter_out, projection;
    Tensor position_embedding;
    Tensor pre_norm_weight, pre_norm_bias, post_norm_weight, post_norm_bias;
    std::vector<VisionLayerParameters> layers;
};

struct DraftLayerParameters {
    LinearParameters qkv, context_kv, output, gate_up, down;
    LinearParameters attention_kernel, mlp_kernel;
    Tensor input_norm, post_attention_norm, query_norm, key_norm;
    Tensor attention_base, mlp_base;
};

struct DraftParameters {
    LinearParameters feature_projection, hidden_projection;
    std::vector<DraftLayerParameters> layers;
    Tensor context_norm, final_norm, predecessor_codebook, successor_codebook;
};

// Prepared views borrow their weight backing, which must outlive execution.
struct Parameters {
    Parameters(const ModelShard&, std::shared_ptr<const ModelProfile>);

    std::shared_ptr<const ModelProfile> profile;
    const OverlayRegistry* overlays = nullptr;
    std::size_t device_weight_bytes = 0;
    std::size_t host_weight_bytes   = 0;
    TextParameters text;
    std::optional<VisionParameters> vision;
    std::optional<DraftParameters> dflash2;
};

} // namespace ninfer::models::muse_glimmer::execution
