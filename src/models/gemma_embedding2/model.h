#pragma once

#include "artifact/materializer.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "models/common/weights.h"
#include "models/gemma_embedding2/definition.h"
#include "ninfer/ops/projection_weights.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::gemma_embedding2 {

class ModelShard {
public:
    ~ModelShard() = default;

    ModelShard(const ModelShard&)            = delete;
    ModelShard& operator=(const ModelShard&) = delete;

    [[nodiscard]] const ModelDefinition& definition() const noexcept { return *definition_; }
    [[nodiscard]] const Config& config() const noexcept { return definition_->config(); }
    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept {
        return backing_.stats();
    }
    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return weights_.at(id.index); }
    [[nodiscard]] std::span<const BoundWeight> weight_data() const noexcept { return weights_; }
    [[nodiscard]] ops::WeightInput input(WeightId id) const { return weight_input(weights_, id); }

private:
    friend std::unique_ptr<ModelShard> materialize_model(class ResolvedLoadPlan&&, DeviceContext&,
                                                         const StartupObserver*);

    ModelShard(std::shared_ptr<const ModelDefinition> definition,
               artifact::MaterializedArtifact backing, std::vector<BoundWeight> weights);

    std::shared_ptr<const ModelDefinition> definition_;
    artifact::MaterializedArtifact backing_;
    std::vector<BoundWeight> weights_;
};

struct LayerParameters {
    bool is_full_attention = false;
    Tensor attn_input_norm;
    ops::SingleProjectionWeight attn_qkv;
    Tensor attn_q_norm;
    Tensor attn_k_norm;
    ops::SingleProjectionWeight attn_output;
    Tensor attn_post_norm;
    Tensor ffn_input_norm;
    ops::SingleProjectionWeight ffn_gate_up;
    ops::SingleProjectionWeight ffn_down;
    Tensor ffn_post_norm;
    ops::SingleProjectionWeight ple_input_gate;
    ops::SingleProjectionWeight ple_proj;
    Tensor ple_post_norm;
    float layer_output_scale = 1.0F;
};

struct VisionLayerParameters {
    Tensor attn_input_norm;
    ops::SingleProjectionWeight attn_qkv;
    Tensor attn_q_norm;
    Tensor attn_k_norm;
    ops::SingleProjectionWeight attn_output;
    Tensor attn_post_norm;
    Tensor ffn_input_norm;
    ops::SingleProjectionWeight ffn_gate_up;
    ops::SingleProjectionWeight ffn_down;
    Tensor ffn_post_norm;
};

struct VisionParameters {
    ops::SingleProjectionWeight patch_input_proj;
    Tensor patch_pos_table; // BF16 [768, 10240, 2] (row-major [2, 10240, 768])
    ops::SingleProjectionWeight embed_vision_proj;
    std::vector<VisionLayerParameters> layers;
};

struct AudioLayerParameters {
    Tensor ff1_pre_norm;
    ops::SingleProjectionWeight ff1_linear1;
    ops::SingleProjectionWeight ff1_linear2;
    Tensor ff1_post_norm;
    Tensor attn_pre_norm;
    ops::SingleProjectionWeight attn_qkv;
    ops::SingleProjectionWeight attn_query;
    ops::SingleProjectionWeight attn_key;
    ops::SingleProjectionWeight attn_value;
    ops::SingleProjectionWeight attn_relative_k_proj;
    Tensor attn_per_dim_scale;
    ops::SingleProjectionWeight attn_post;
    Tensor attn_post_norm;
    Tensor lconv_pre_norm;
    ops::SingleProjectionWeight lconv_linear_start;
    Tensor lconv_depthwise_conv; // BF16 [5, 1, 1024]
    Tensor lconv_conv_norm;
    ops::SingleProjectionWeight lconv_linear_end;
    Tensor ff2_pre_norm;
    ops::SingleProjectionWeight ff2_linear1;
    ops::SingleProjectionWeight ff2_linear2;
    Tensor ff2_post_norm;
    Tensor norm_out;
    AudioLayerClipBounds clip_bounds;
    bool qkv_shared_input_clip = false;
};

struct AudioParameters {
    Tensor sscp_l0_conv; // BF16 [3, 3, 1, 128]
    Tensor sscp_l0_norm; // BF16 [128]
    Tensor sscp_l1_conv; // BF16 [3, 3, 128, 32]
    Tensor sscp_l1_norm; // BF16 [32]
    ops::SingleProjectionWeight sscp_input_proj;
    ops::SingleProjectionWeight output_proj_weight;
    Tensor output_proj_bias; // BF16 [1536]
    ops::SingleProjectionWeight embed_audio_proj;
    std::vector<AudioLayerParameters> layers;
};

struct Parameters {
    explicit Parameters(const ModelShard& model);

    const ModelShard& model;
    Config config;
    std::size_t device_weight_bytes = 0;

    Weight embedding;
    ops::SingleProjectionWeight per_layer_model_proj;
    Tensor per_layer_proj_norm;
    Tensor final_norm;
    ops::SingleProjectionWeight output_proj;
    std::vector<LayerParameters> layers;
    std::optional<VisionParameters> vision;
    std::optional<AudioParameters> audio;
};

} // namespace ninfer::models::gemma_embedding2
