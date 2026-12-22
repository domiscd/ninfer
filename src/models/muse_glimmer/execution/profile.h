#pragma once

#include "models/muse_glimmer/definition.h"
#include "models/muse_glimmer/parallel/plan.h"
#include "ninfer/ops/projection_weights.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::muse_glimmer::execution {

struct LayerProfile {
    ops::LinearProfile qkvg, output, gate_up, down;
};

struct TextProfile {
    ops::LinearProfile head;
    std::vector<LayerProfile> layers;
};

struct VisionLayerProfile {
    ops::LinearProfile qkv, output, fc1, fc2;
};

struct VisionProfile {
    ops::LinearProfile patch, adapter_in, adapter_out, projection;
    std::vector<VisionLayerProfile> layers;
};

struct LocalGeometry {
    std::uint32_t rank = 0;
    std::uint32_t size = 1;
    IndexRange vocabulary;
};

struct DraftLayerProfile {
    ops::LinearProfile qkv, context_kv, output, gate_up, down;
    ops::LinearProfile attention_kernel, mlp_kernel;
};

struct DraftProfile {
    ops::LinearProfile feature_projection, hidden_projection;
    std::vector<DraftLayerProfile> layers;
};

struct ModelProfile {
    Config config;
    LoadOptions options;
    LocalGeometry local;
    std::uint32_t public_tokens       = 0;
    std::uint32_t control_token_limit = 0;
    TextProfile text;
    std::optional<VisionProfile> vision;
    std::optional<DraftProfile> dflash2;
};

[[nodiscard]] std::shared_ptr<const ModelProfile>
describe_model(const ModelDefinition&, std::span<const BoundWeight>, const RankPlan&);

} // namespace ninfer::models::muse_glimmer::execution
