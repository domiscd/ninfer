#pragma once

#include "models/common/frontend/resources.h"
#include "models/muse_glimmer/frontend/processor_config.h"

#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace ninfer::artifact {
class Binder;
}

namespace ninfer::models::muse_glimmer {

inline constexpr std::string_view kStart                = "<|start|>";
inline constexpr std::string_view kMessage              = "<|message|>";
inline constexpr std::string_view kEndMessage           = "<|eom|>";
inline constexpr std::string_view kEndTurn              = "<|eot|>";
inline constexpr std::string_view kDefaultImagePadToken = "<|patch|>";
inline constexpr std::string_view kVideoToken           = "<|video|>";
inline constexpr std::uint32_t kMinimumMediaSpanTokens  = 3;

struct FramingTokens {
    TokenId start, message, end_message, end_turn;
};

struct FrontendResources {
    models::frontend::TextResources text;
    std::string_view processor_config_json;
    SamplingPreset sampling;
    FramingTokens framing;
    std::shared_ptr<const std::vector<TokenId>> control_to_text;
    std::shared_ptr<const std::vector<TokenId>> control_to_header;
    std::optional<ProcessorConfig> processor;

    [[nodiscard]] std::uint32_t control_token_limit() const;
};

void parse_resources(FrontendResources& resources, std::uint32_t embedding_rows);
FrontendResources bind_resources(artifact::Binder& binder, std::uint32_t embedding_rows,
                                 bool vision);

} // namespace ninfer::models::muse_glimmer
