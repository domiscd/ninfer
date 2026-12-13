#pragma once

#include "artifact/schema.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer::models::gemma_embedding2 {

enum class LayerAttentionKind : std::uint8_t {
    Sliding,
    Full,
};

struct VisionConfig {
    std::uint32_t hidden_size                 = 0;
    std::uint32_t intermediate_size           = 0;
    std::uint32_t num_hidden_layers           = 0;
    std::uint32_t num_attention_heads         = 0;
    std::uint32_t num_key_value_heads         = 0;
    std::uint32_t head_dim                    = 0;
    std::uint32_t patch_size                  = 0;
    std::uint32_t pooling_kernel_size         = 0;
    std::uint32_t position_embedding_size     = 0;
    std::uint32_t default_output_length       = 0;
    std::uint32_t video_default_output_length = 0;
    float rope_theta                          = 0.0F;
    float attention_scale                     = 0.0F;
    float rms_norm_eps                        = 0.0F;
    std::uint32_t text_hidden_size            = 0;
    std::int32_t boi_token_id                 = 0;
    std::int32_t eoi_token_id                 = 0;
    std::int32_t image_token_id               = 0;
    std::int32_t video_token_id               = 0;

    [[nodiscard]] std::uint32_t patch_features() const noexcept {
        return patch_size * patch_size * 3U;
    }

    [[nodiscard]] std::uint32_t qkv_dim() const noexcept {
        return (num_attention_heads + 2U * num_key_value_heads) * head_dim;
    }
};

struct Config {
    std::uint32_t vocab_size                  = 0;
    std::uint32_t hidden_size                 = 0;
    std::uint32_t intermediate_size           = 0;
    std::uint32_t num_hidden_layers           = 0;
    std::uint32_t num_attention_heads         = 0;
    std::uint32_t swa_num_key_value_heads     = 0;
    std::uint32_t full_num_key_value_heads    = 0;
    std::uint32_t swa_head_dim                = 0;
    std::uint32_t full_head_dim               = 0;
    std::int32_t sliding_window_half          = 0;
    std::vector<LayerAttentionKind> layer_types;
    std::uint32_t swa_layer_count             = 0;
    std::uint32_t full_layer_count            = 0;
    float rope_theta_local                    = 0.0F;
    float rope_theta_global                   = 0.0F;
    float attention_scale                     = 0.0F;
    float rms_norm_eps                        = 0.0F;
    std::uint32_t hidden_size_per_layer_input = 0;
    std::uint32_t output_dim                  = 0;
    bool l2_normalize                         = true;
    std::uint32_t trained_context_length      = 0;
    std::uint32_t max_position_embeddings     = 0;
    std::int32_t pad_token_id                 = 0;
    std::int32_t bos_token_id                 = 0;
    std::int32_t eos_token_id                 = 0;
    std::int32_t unk_token_id                 = 0;
    bool add_bos_token                        = true;
    bool add_eos_token                        = true;
    std::optional<VisionConfig> vision;

    [[nodiscard]] bool is_full_attention(std::uint32_t layer) const {
        return layer_types.at(layer) == LayerAttentionKind::Full;
    }

    [[nodiscard]] std::uint32_t head_dim(std::uint32_t layer) const {
        return is_full_attention(layer) ? full_head_dim : swa_head_dim;
    }

    [[nodiscard]] std::uint32_t num_key_value_heads(std::uint32_t layer) const {
        return is_full_attention(layer) ? full_num_key_value_heads : swa_num_key_value_heads;
    }

    [[nodiscard]] float rope_theta(std::uint32_t layer) const {
        return is_full_attention(layer) ? rope_theta_global : rope_theta_local;
    }

    [[nodiscard]] std::uint32_t query_dim(std::uint32_t layer) const {
        return num_attention_heads * head_dim(layer);
    }

    [[nodiscard]] std::uint32_t kv_dim(std::uint32_t layer) const {
        return num_key_value_heads(layer) * head_dim(layer);
    }

    [[nodiscard]] std::uint32_t qkv_dim(std::uint32_t layer) const {
        return query_dim(layer) + 2U * kv_dim(layer);
    }

    [[nodiscard]] std::uint32_t min_wrapped_tokens() const noexcept {
        return (add_bos_token ? 1U : 0U) + (add_eos_token ? 1U : 0U);
    }
};

[[nodiscard]] Config parse_text_config(const artifact::Json& json);
[[nodiscard]] VisionConfig parse_vision_config(const artifact::Json& json,
                                               std::uint32_t vocab_size,
                                               std::uint32_t text_hidden_size);
[[nodiscard]] Config parse_config(const artifact::Directory& directory, bool load_vision = true);

} // namespace ninfer::models::gemma_embedding2
