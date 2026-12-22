#pragma once

#include "models/common/weights.h"
#include "models/common/dflash/weights.h"

#include <optional>
#include <vector>

namespace ninfer::models::muse_glimmer {

struct LayerWeights {
    WeightId input_norm, post_attn_norm, pre_ffn_norm, post_ffn_norm;
    WeightId q, k, v, gate, output;
    WeightId gate_proj, up_proj, down_proj;
};

struct TextWeights {
    WeightId embedding, final_norm, head;
    std::vector<LayerWeights> layers;
};

struct VisionBlockWeights {
    WeightId ln_1_weight, ln_1_bias, ln_2_weight, ln_2_bias;
    WeightId query, key, value, query_bias, key_bias, value_bias;
    WeightId output, output_bias, fc1, fc1_bias, fc2, fc2_bias;
};

struct VisionWeights {
    WeightId patch_embedding, position_embedding;
    WeightId pre_norm_weight, pre_norm_bias, post_norm_weight, post_norm_bias;
    WeightId adapter_in, adapter_out, projection;
    std::vector<VisionBlockWeights> layers;
};

struct ModelWeights {
    std::optional<VisionWeights> vision;
    TextWeights text;
    std::optional<dflash::Weights> dflash2;
};

} // namespace ninfer::models::muse_glimmer
