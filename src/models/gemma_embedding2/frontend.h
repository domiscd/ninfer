#pragma once

#include "models/gemma_embedding2/audio_preprocess.h"
#include "models/gemma_embedding2/config.h"
#include "models/gemma_embedding2/definition.h"
#include "models/gemma_embedding2/vision_preprocess.h"
#include "ninfer/types.h"
#include "text/tokenizer.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::gemma_embedding2 {

struct PreparedEmbeddingRequest {
    std::vector<std::vector<TokenId>> sequences;
    std::vector<PreparedSequenceVision> sequence_vision;
    std::vector<PreparedSequenceAudio> sequence_audio;
    std::vector<std::uint32_t> input_tokens;
    std::uint64_t total_tokens = 0;
    std::uint32_t dimensions   = 0;
    bool normalize             = true;
};

class Frontend {
public:
    Frontend(std::shared_ptr<const ModelDefinition> definition, std::uint32_t max_context);
    Frontend(std::shared_ptr<const text::Tokenizer> tokenizer, Config config,
             std::uint32_t max_context);

    [[nodiscard]] std::vector<TokenId> encode_input(const EmbeddingInput& input,
                                                    bool truncate) const;
    [[nodiscard]] PreparedEmbeddingRequest
    prepare(const EmbeddingRequest& request, const PreparationControl& control = {}) const;

    // Raw tokenizer encoding/decoding without implicit BOS/EOS injection (Engine::tokenize_text).
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;
    [[nodiscard]] std::string token_bytes(TokenId token) const;

    [[nodiscard]] std::shared_ptr<const void> identity() const noexcept { return identity_; }
    [[nodiscard]] MediaCacheSummary media_cache_summary() const noexcept { return {}; }
    [[nodiscard]] std::uint32_t max_context() const noexcept { return max_context_; }
    [[nodiscard]] std::uint32_t output_dim() const noexcept { return config_.output_dim; }
    [[nodiscard]] bool supports_vision() const noexcept { return config_.vision.has_value(); }
    [[nodiscard]] bool supports_audio() const noexcept { return config_.audio.has_value(); }
    [[nodiscard]] const Config& config() const noexcept { return config_; }

private:
    struct EncodedMultimodalInput {
        std::vector<TokenId> tokens;
        PreparedSequenceVision vision;
        PreparedSequenceAudio audio;
    };

    EncodedMultimodalInput encode_multimodal_input(const MultimodalEmbeddingInput& input,
                                                   bool truncate,
                                                   const PreparationControl& control) const;

    std::shared_ptr<const ModelDefinition> definition_;
    std::shared_ptr<const text::Tokenizer> tokenizer_;
    Config config_;
    std::optional<VisionProcessorConfig> vision_processor_;
    std::optional<AudioProcessorConfig> audio_processor_;
    std::uint32_t max_context_ = 0;
    std::shared_ptr<const void> identity_;
};

} // namespace ninfer::models::gemma_embedding2
