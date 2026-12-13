#include "models/gemma_embedding2/frontend.h"
#include "models/gemma_embedding2/spec.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::gemma_embedding2 {
namespace {

std::string overflow_message(std::size_t tokens, std::uint32_t max_context, bool at_least = false) {
    return std::string("embedding input has ") + (at_least ? "more than " : "") +
           std::to_string(tokens) + " tokens, exceeding Engine max_context " +
           std::to_string(max_context);
}

} // namespace

Frontend::Frontend(std::shared_ptr<const ModelDefinition> definition, std::uint32_t max_context)
    : Frontend(definition ? definition->resources().tokenizer : nullptr,
               definition ? definition->config() : Config{}, max_context) {
    definition_ = std::move(definition);
    if (definition_ && config_.vision) {
        vision_processor_ = parse_vision_processor_config(
            definition_->resources().processor_config_json, *config_.vision);
    }
    if (definition_ && config_.audio) {
        audio_processor_ = parse_audio_processor_config(
            definition_->resources().preprocessor_config_json, *config_.audio);
    }
}

Frontend::Frontend(std::shared_ptr<const text::Tokenizer> tokenizer, Config config,
                   std::uint32_t max_context)
    : tokenizer_(std::move(tokenizer)), config_(std::move(config)), max_context_(max_context),
      identity_(std::make_shared<int>(0)) {
    if (!tokenizer_) {
        throw std::invalid_argument("GemmaEmbedding2 Frontend requires a valid tokenizer");
    }
    const std::uint32_t min_ctx = std::max<std::uint32_t>(1U, config_.min_wrapped_tokens());
    if (max_context_ < min_ctx) {
        throw std::invalid_argument("GemmaEmbedding2 max_context (" +
                                    std::to_string(max_context_) +
                                    ") must be at least " + std::to_string(min_ctx));
    }
    if (config_.max_position_embeddings > 0 && max_context_ > config_.max_position_embeddings) {
        throw std::invalid_argument("GemmaEmbedding2 max_context (" +
                                    std::to_string(max_context_) +
                                    ") exceeds max_position_embeddings (" +
                                    std::to_string(config_.max_position_embeddings) + ")");
    }
    if (config_.vision) {
        vision_processor_ = parse_vision_processor_config({}, *config_.vision);
    }
    if (config_.audio) {
        audio_processor_ = parse_audio_processor_config({}, *config_.audio);
    }
}

Frontend::EncodedMultimodalInput
Frontend::encode_multimodal_input(const MultimodalEmbeddingInput& input, bool truncate,
                                  const PreparationControl& control) const {
    if (input.parts.empty()) {
        throw std::invalid_argument("multimodal embedding input must contain at least one part");
    }

    bool has_vision_media       = false;
    bool has_audio_media        = false;
    bool has_manual_placeholder = false;
    for (const auto& part : input.parts) {
        if (part.kind == MessagePartKind::Media) {
            if (part.media.kind == MediaKind::Audio) {
                has_audio_media = true;
            } else {
                has_vision_media = true;
            }
        } else {
            if (part.text.find(spec::vision::kImagePlaceholder) != std::string::npos ||
                part.text.find(spec::vision::kVideoPlaceholder) != std::string::npos ||
                part.text.find(spec::vision::kAudioPlaceholder) != std::string::npos) {
                has_manual_placeholder = true;
            }
        }
    }

    if (has_vision_media && (!config_.vision || !vision_processor_)) {
        throw RequestError(
            RequestErrorKind::InvalidMedia,
            "vision encoder is not loaded (start without --no-vision on a multimodal artifact)");
    }
    if (has_audio_media && (!config_.audio || !audio_processor_)) {
        throw RequestError(
            RequestErrorKind::InvalidMedia,
            "audio encoder is not loaded (start without --no-audio on a multimodal artifact)");
    }

    std::vector<TokenId> out;
    PreparedSequenceVision seq_vis;
    PreparedSequenceAudio seq_aud;

    if (config_.add_bos_token) { out.push_back(config_.bos_token_id); }

    auto append_text_segment = [&](std::string_view text) {
        if (text.empty()) { return; }
        text::EncodeOptions opts;
        opts.parse_added_tokens = true;
        const std::vector<int> raw = tokenizer_->encode(text, opts);
        for (const int id : raw) {
            if (id < 0 || static_cast<std::uint32_t>(id) >= config_.vocab_size) {
                throw std::runtime_error("GemmaEmbedding2 tokenizer emitted out-of-range token id");
            }
            out.push_back(static_cast<TokenId>(id));
        }
    };

    auto append_image_part = [&](const EmbeddingPart& part) {
        const auto& vc   = *config_.vision;
        const auto mst   = part.max_soft_tokens ? part.max_soft_tokens : input.max_soft_tokens;
        auto frame       = preprocess_image_bytes(part.media.bytes, *vision_processor_, mst, control);
        out.push_back(vc.boi_token_id);
        for (std::int32_t i = 0; i < frame.soft_tokens; ++i) {
            seq_vis.splice_token_positions.push_back(static_cast<std::int32_t>(out.size()));
            out.push_back(vc.image_token_id);
        }
        out.push_back(vc.eoi_token_id);
        seq_vis.frames.push_back(std::move(frame));
    };

    auto append_video_part = [&](const EmbeddingPart& part) {
        const auto& vc   = *config_.vision;
        const auto mst   = part.max_soft_tokens ? part.max_soft_tokens : input.max_soft_tokens;
        const auto fps   = part.video_fps ? part.video_fps : input.video_fps;
        const auto mfrm  = part.video_max_frames ? part.video_max_frames : input.video_max_frames;
        auto frames =
            preprocess_video_bytes(part.media.bytes, *vision_processor_, mst, fps, mfrm, control);
        // Video frames expand as consecutive (<boi> + N*<video> + <eoi>) blocks with NO separator.
        for (auto& frame : frames) {
            out.push_back(vc.boi_token_id);
            for (std::int32_t i = 0; i < frame.soft_tokens; ++i) {
                seq_vis.splice_token_positions.push_back(static_cast<std::int32_t>(out.size()));
                out.push_back(vc.video_token_id);
            }
            out.push_back(vc.eoi_token_id);
            seq_vis.frames.push_back(std::move(frame));
        }
    };

    auto append_audio_part = [&](const EmbeddingPart& part) {
        const auto& ac = *config_.audio;
        auto clip      = preprocess_audio_bytes(part.media.bytes, *audio_processor_, control);
        out.push_back(ac.boa_token_id);
        for (std::int32_t i = 0; i < clip.soft_tokens; ++i) {
            seq_aud.splice_token_positions.push_back(static_cast<std::int32_t>(out.size()));
            out.push_back(ac.audio_token_id);
        }
        out.push_back(ac.eoa_token_id);
        seq_aud.clips.push_back(std::move(clip));
    };

    if ((has_vision_media || has_audio_media) && has_manual_placeholder) {
        std::vector<const EmbeddingPart*> images;
        std::vector<const EmbeddingPart*> videos;
        std::vector<const EmbeddingPart*> audios;
        for (const auto& part : input.parts) {
            if (part.kind == MessagePartKind::Media) {
                if (part.media.kind == MediaKind::Image) {
                    images.push_back(&part);
                } else if (part.media.kind == MediaKind::Video) {
                    videos.push_back(&part);
                } else if (part.media.kind == MediaKind::Audio) {
                    audios.push_back(&part);
                }
            }
        }
        std::size_t img_idx = 0;
        std::size_t vid_idx = 0;
        std::size_t aud_idx = 0;

        for (const auto& part : input.parts) {
            if (part.kind != MessagePartKind::Text) { continue; }
            std::string_view rem = part.text;
            while (!rem.empty()) {
                const std::size_t ipos = rem.find(spec::vision::kImagePlaceholder);
                const std::size_t vpos = rem.find(spec::vision::kVideoPlaceholder);
                const std::size_t apos = rem.find(spec::vision::kAudioPlaceholder);
                const std::size_t next = std::min({ipos, vpos, apos});
                if (next == std::string_view::npos) {
                    append_text_segment(rem);
                    break;
                }
                append_text_segment(rem.substr(0, next));
                if (next == ipos) {
                    if (img_idx >= images.size()) {
                        throw RequestError(
                            RequestErrorKind::InvalidMedia,
                            "more <|image|> placeholders than image items provided");
                    }
                    append_image_part(*images[img_idx++]);
                    rem.remove_prefix(next + spec::vision::kImagePlaceholder.size());
                } else if (next == vpos) {
                    if (vid_idx >= videos.size()) {
                        throw RequestError(
                            RequestErrorKind::InvalidMedia,
                            "more <|video|> placeholders than video items provided");
                    }
                    append_video_part(*videos[vid_idx++]);
                    rem.remove_prefix(next + spec::vision::kVideoPlaceholder.size());
                } else {
                    if (aud_idx >= audios.size()) {
                        throw RequestError(
                            RequestErrorKind::InvalidMedia,
                            "more <|audio|> placeholders than audio items provided");
                    }
                    append_audio_part(*audios[aud_idx++]);
                    rem.remove_prefix(next + spec::vision::kAudioPlaceholder.size());
                }
            }
        }
        if (img_idx != images.size()) {
            throw RequestError(RequestErrorKind::InvalidMedia,
                               "image item count exceeds <|image|> placeholder count");
        }
        if (vid_idx != videos.size()) {
            throw RequestError(RequestErrorKind::InvalidMedia,
                               "video item count exceeds <|video|> placeholder count");
        }
        if (aud_idx != audios.size()) {
            throw RequestError(RequestErrorKind::InvalidMedia,
                               "audio item count exceeds <|audio|> placeholder count");
        }
    } else {
        for (const auto& part : input.parts) {
            if (part.kind == MessagePartKind::Text) {
                append_text_segment(part.text);
            } else if (part.media.kind == MediaKind::Image) {
                append_image_part(part);
            } else if (part.media.kind == MediaKind::Video) {
                append_video_part(part);
            } else if (part.media.kind == MediaKind::Audio) {
                append_audio_part(part);
            }
        }
    }

    if (config_.add_eos_token) { out.push_back(config_.eos_token_id); }
    if (out.empty()) {
        throw std::invalid_argument("multimodal embedding input produced zero tokens");
    }
    if (out.size() > max_context_) {
        if (!truncate || !seq_vis.empty() || !seq_aud.empty()) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               overflow_message(out.size(), max_context_));
        }
        // Text-only multimodal parts: safe to truncate preserving trailing EOS.
        const std::size_t keep = max_context_ - (config_.add_eos_token ? 1U : 0U);
        out.resize(keep);
        if (config_.add_eos_token) { out.push_back(config_.eos_token_id); }
    }
    return EncodedMultimodalInput{std::move(out), std::move(seq_vis), std::move(seq_aud)};
}

std::vector<TokenId> Frontend::encode_input(const EmbeddingInput& input, bool truncate) const {
    if (const auto* text_ptr = std::get_if<std::string>(&input)) {
        const std::uint32_t special_count = config_.min_wrapped_tokens();
        const std::size_t max_body        = static_cast<std::size_t>(max_context_ - special_count);

        text::EncodeOptions opts;
        opts.parse_added_tokens = true;
        // When strict, stop as soon as we prove overflow (> max_body) to avoid scanning huge text.
        opts.max_tokens = truncate ? max_body : (max_body + 1U);

        std::vector<int> raw = tokenizer_->encode(*text_ptr, opts);
        if (!truncate && raw.size() > max_body) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               overflow_message(max_context_, max_context_, /*at_least=*/true));
        }
        if (raw.size() > max_body) {
            raw.resize(max_body);
        }

        std::vector<TokenId> out;
        out.reserve(raw.size() + special_count);
        if (config_.add_bos_token) {
            out.push_back(config_.bos_token_id);
        }
        for (const int id : raw) {
            if (id < 0 || static_cast<std::uint32_t>(id) >= config_.vocab_size) {
                throw std::runtime_error("GemmaEmbedding2 tokenizer emitted out-of-range token id");
            }
            out.push_back(static_cast<TokenId>(id));
        }
        if (config_.add_eos_token) {
            out.push_back(config_.eos_token_id);
        }
        if (out.empty()) {
            throw std::invalid_argument("embedding text input produced zero tokens");
        }
        return out;
    }

    if (const auto* mm_ptr = std::get_if<MultimodalEmbeddingInput>(&input)) {
        return encode_multimodal_input(*mm_ptr, truncate, {}).tokens;
    }

    const auto& tokens = std::get<std::vector<TokenId>>(input);
    if (tokens.empty()) {
        throw std::invalid_argument("embedding token input must not be empty");
    }
    for (const TokenId id : tokens) {
        if (id < 0 || static_cast<std::uint32_t>(id) >= config_.vocab_size) {
            throw std::invalid_argument("embedding token id " + std::to_string(id) +
                                        " is outside vocab_size " +
                                        std::to_string(config_.vocab_size));
        }
    }
    if (tokens.size() > max_context_) {
        if (!truncate) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               overflow_message(tokens.size(), max_context_));
        }
        return std::vector<TokenId>(tokens.begin(),
                                    tokens.begin() + static_cast<std::ptrdiff_t>(max_context_));
    }
    return tokens;
}

PreparedEmbeddingRequest Frontend::prepare(const EmbeddingRequest& request,
                                           const PreparationControl& control) const {
    if (request.inputs.empty()) {
        throw std::invalid_argument("embedding request inputs must not be empty");
    }

    std::uint32_t resolved_dim = config_.output_dim;
    if (request.dimensions) {
        if (*request.dimensions == 0 || *request.dimensions > config_.output_dim) {
            throw std::invalid_argument("embedding dimensions (" +
                                        std::to_string(*request.dimensions) +
                                        ") must be in [1, " +
                                        std::to_string(config_.output_dim) + "]");
        }
        resolved_dim = *request.dimensions;
    }

    PreparedEmbeddingRequest out;
    out.dimensions = resolved_dim;
    out.normalize  = request.normalize;
    out.sequences.reserve(request.inputs.size());
    out.sequence_vision.reserve(request.inputs.size());
    out.sequence_audio.reserve(request.inputs.size());
    out.input_tokens.reserve(request.inputs.size());

    for (const auto& item : request.inputs) {
        if (const auto* mm_ptr = std::get_if<MultimodalEmbeddingInput>(&item)) {
            auto encoded     = encode_multimodal_input(*mm_ptr, request.truncate, control);
            const auto count = static_cast<std::uint32_t>(encoded.tokens.size());
            out.input_tokens.push_back(count);
            out.total_tokens += count;
            out.sequences.push_back(std::move(encoded.tokens));
            out.sequence_vision.push_back(std::move(encoded.vision));
            out.sequence_audio.push_back(std::move(encoded.audio));
        } else {
            auto ids         = encode_input(item, request.truncate);
            const auto count = static_cast<std::uint32_t>(ids.size());
            out.input_tokens.push_back(count);
            out.total_tokens += count;
            out.sequences.push_back(std::move(ids));
            out.sequence_vision.emplace_back();
            out.sequence_audio.emplace_back();
        }
    }
    return out;
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    text::EncodeOptions opts;
    opts.parse_added_tokens = false;
    auto ids                = tokenizer_->encode(text, opts);
    return std::vector<TokenId>(ids.begin(), ids.end());
}

std::string Frontend::token_bytes(TokenId token) const {
    if (!tokenizer_->is_valid_token(token)) {
        throw std::out_of_range("token id is outside tokenizer domain");
    }
    return std::string(tokenizer_->decode_token_bytes(token));
}

} // namespace ninfer::models::gemma_embedding2
