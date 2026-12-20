#pragma once

#include "models/load_options.h"
#include "models/common/dflash/config.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace ninfer::artifact {
struct Directory;
}

namespace ninfer::models::muse_glimmer {

[[nodiscard]] inline std::int32_t extent(std::uint64_t value) {
    if (value > std::uint64_t(std::numeric_limits<std::int32_t>::max()))
        throw std::overflow_error("MuseGlimmer tensor extent is outside int32");
    return static_cast<std::int32_t>(value);
}

[[nodiscard]] inline std::int32_t dimension(std::uint64_t value) {
    if (!value) throw std::overflow_error("MuseGlimmer tensor extent is outside int32");
    return extent(value);
}

struct AttentionGeometry {
    std::uint32_t heads    = 0;
    std::uint32_t kv_heads = 0;
    std::uint32_t head_dim = 0;

    [[nodiscard]] std::uint64_t query_width() const noexcept {
        return std::uint64_t(heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t kv_width() const noexcept {
        return std::uint64_t(kv_heads) * head_dim;
    }
};

struct LayerConfig {
    bool is_swa;
    std::uint32_t slot;
};

struct TextConfig {
    std::uint32_t hidden, intermediate, vocabulary, unpadded_vocabulary, max_context;
    float norm_epsilon, post_epsilon, query_scale, theta;
    float final_logit_softcapping, output_multiplier;
    AttentionGeometry full_attention;
    std::uint32_t sliding_window, swa_layers = 0, full_layers = 0;
    std::vector<LayerConfig> layers;
};

struct VisionConfig {
    std::uint32_t depth, hidden, heads, head_dim, intermediate;
    std::uint32_t native_patch_size, merge_size, temporal_patch_size, posemb_grid_size;
    std::uint32_t projection_hidden_dim, text_hidden;
    float norm_epsilon, perception_epsilon;
    std::vector<bool> global;

    [[nodiscard]] std::uint64_t patch_width() const {
        return std::uint64_t(native_patch_size) * native_patch_size * temporal_patch_size * 3;
    }

    [[nodiscard]] std::uint64_t merge_width() const {
        return std::uint64_t(hidden) * merge_size * merge_size;
    }
};

struct Config {
    TextConfig text;
    std::optional<VisionConfig> vision;
    std::optional<dflash::Config> dflash2;
};

[[nodiscard]] Config parse_config(const artifact::Directory&, const LoadOptions&);

} // namespace ninfer::models::muse_glimmer
