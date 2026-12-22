#pragma once

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "models/common/weights.h"
#include "models/gemma_embedding2/config.h"
#include "models/gemma_embedding2/spec.h"
#include "text/tokenizer.h"

#include <array>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::gemma_embedding2 {

struct LayerWeights {
    WeightId attn_input_norm;
    WeightId attn_query;
    WeightId attn_key;
    WeightId attn_value;
    WeightId attn_q_norm;
    WeightId attn_k_norm;
    WeightId attn_output;
    WeightId attn_post_norm;
    WeightId ffn_input_norm;
    WeightId ffn_gate;
    WeightId ffn_up;
    WeightId ffn_down;
    WeightId ffn_post_norm;
    WeightId ple_input_gate;
    WeightId ple_proj;
    WeightId ple_post_norm;
    WeightId layer_output_scale;
};

struct VisionLayerWeights {
    WeightId attn_input_norm;
    WeightId attn_query;
    WeightId attn_key;
    WeightId attn_value;
    WeightId attn_q_norm;
    WeightId attn_k_norm;
    WeightId attn_output;
    WeightId attn_post_norm;
    WeightId ffn_input_norm;
    WeightId ffn_gate;
    WeightId ffn_up;
    WeightId ffn_down;
    WeightId ffn_post_norm;
};

struct VisionWeights {
    WeightId patch_input_proj;
    WeightId patch_pos_table;
    WeightId embed_vision_proj;
    std::vector<VisionLayerWeights> layers;
};

struct ClipBounds {
    float input_min  = 0.0F;
    float input_max  = 0.0F;
    float output_min = 0.0F;
    float output_max = 0.0F;
};

struct AudioLayerClipBounds {
    std::array<ClipBounds, spec::audio::kClipLinearCount> linears{};

    [[nodiscard]] const ClipBounds& at(spec::audio::ClipLinearIndex idx) const noexcept {
        return linears[static_cast<std::size_t>(idx)];
    }
};

struct AudioLayerWeights {
    WeightId ff1_pre_norm;
    WeightId ff1_linear1;
    WeightId ff1_linear2;
    WeightId ff1_post_norm;
    WeightId attn_pre_norm;
    WeightId attn_query;
    WeightId attn_key;
    WeightId attn_value;
    WeightId attn_relative_k_proj;
    WeightId attn_per_dim_scale;
    WeightId attn_post;
    WeightId attn_post_norm;
    WeightId lconv_pre_norm;
    WeightId lconv_linear_start;
    WeightId lconv_depthwise_conv;
    WeightId lconv_conv_norm;
    WeightId lconv_linear_end;
    WeightId ff2_pre_norm;
    WeightId ff2_linear1;
    WeightId ff2_linear2;
    WeightId ff2_post_norm;
    WeightId norm_out;
    WeightId clip_bounds;
};

struct AudioWeights {
    WeightId sscp_l0_conv;
    WeightId sscp_l0_norm;
    WeightId sscp_l1_conv;
    WeightId sscp_l1_norm;
    WeightId sscp_input_proj;
    WeightId output_proj_weight;
    WeightId output_proj_bias;
    WeightId embed_audio_proj;
    std::vector<AudioLayerWeights> layers;
};

struct ModelWeights {
    WeightId embedding;
    WeightId per_layer_model_proj;
    WeightId per_layer_proj_norm;
    WeightId final_norm;
    WeightId output_proj;
    std::vector<LayerWeights> layers;
    std::optional<VisionWeights> vision;
    std::optional<AudioWeights> audio;
};

struct FrontendResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    std::string_view processor_config_json;    // nonempty when vision is loaded
    std::string_view preprocessor_config_json; // nonempty when audio is loaded
    std::shared_ptr<const text::Tokenizer> tokenizer;
    std::uint32_t public_token_count = 0;
};

struct DefinitionOptions {
    bool load_vision = true;
    bool load_audio  = true;
};

struct InstanceInfo {
    std::string name;
    std::uint32_t native_context    = 0;
    std::uint32_t position_capacity = 0;
    std::uint32_t embedding_dim     = 0;
    bool supports_vision            = false;
    bool supports_audio             = false;
};

class ModelDefinition {
public:
    ~ModelDefinition();

    ModelDefinition(const ModelDefinition&)            = delete;
    ModelDefinition& operator=(const ModelDefinition&) = delete;

    [[nodiscard]] const Config& config() const noexcept;
    [[nodiscard]] const ModelWeights& weights() const noexcept;
    [[nodiscard]] const FrontendResources& resources() const noexcept;
    [[nodiscard]] const InstanceInfo& info() const noexcept;
    [[nodiscard]] const artifact::ArtifactId& artifact_id() const noexcept;
    [[nodiscard]] const artifact::MaterializationStats& resource_stats() const noexcept;
    [[nodiscard]] const artifact::ParameterReference& parameter(WeightId id) const;
    [[nodiscard]] std::span<const BoundWeight> weight_data() const noexcept;
    [[nodiscard]] std::span<const float> layer_output_scales() const noexcept;
    [[nodiscard]] std::span<const AudioLayerClipBounds> audio_layer_clip_bounds() const noexcept;
    [[nodiscard]] std::size_t expected_physical_objects() const noexcept;
    [[nodiscard]] ops::WeightInput input(WeightId id) const;

private:
    struct Impl;
    explicit ModelDefinition(std::unique_ptr<Impl> impl);
    friend std::shared_ptr<const ModelDefinition> read_definition(const artifact::Reader& reader,
                                                                  DefinitionOptions options);

    std::unique_ptr<Impl> impl_;
};

[[nodiscard]] std::shared_ptr<const ModelDefinition>
read_definition(const artifact::Reader& reader, DefinitionOptions options = {});

} // namespace ninfer::models::gemma_embedding2
