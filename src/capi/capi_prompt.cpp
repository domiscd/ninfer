#include "capi_internal.h"

namespace ninfer::capi {
namespace {

std::optional<bool> opt_tri_bool(uint8_t v) {
    if (v == NINFER_OPT_UNSET) { return std::nullopt; }
    return v != 0;
}

std::optional<ninfer::ReasoningEffort> opt_effort(uint8_t v) {
    switch (v) {
    case NINFER_EFFORT_UNSET:
        return std::nullopt;
    case NINFER_EFFORT_NONE:
        return ninfer::ReasoningEffort::None;
    case NINFER_EFFORT_MINIMAL:
        return ninfer::ReasoningEffort::Minimal;
    case NINFER_EFFORT_LOW:
        return ninfer::ReasoningEffort::Low;
    case NINFER_EFFORT_MEDIUM:
        return ninfer::ReasoningEffort::Medium;
    case NINFER_EFFORT_HIGH:
        return ninfer::ReasoningEffort::High;
    case NINFER_EFFORT_XHIGH:
        return ninfer::ReasoningEffort::XHigh;
    case NINFER_EFFORT_MAX:
        return ninfer::ReasoningEffort::Max;
    default:
        throw std::invalid_argument("unknown NinferReasoningEffort value");
    }
}

ninfer::ChatRole convert_role(uint8_t v) {
    switch (v) {
    case NINFER_ROLE_SYSTEM:
        return ninfer::ChatRole::System;
    case NINFER_ROLE_DEVELOPER:
        return ninfer::ChatRole::Developer;
    case NINFER_ROLE_USER:
        return ninfer::ChatRole::User;
    case NINFER_ROLE_ASSISTANT:
        return ninfer::ChatRole::Assistant;
    case NINFER_ROLE_TOOL:
        return ninfer::ChatRole::Tool;
    default:
        throw std::invalid_argument("unknown NinferChatRole value");
    }
}

NinferSamplingPreset to_c_preset(const ninfer::SamplingPreset& p) noexcept {
    NinferSamplingPreset out{};
    out.temperature        = p.temperature;
    out.top_k              = p.top_k;
    out.top_p              = p.top_p;
    out.min_p              = p.min_p;
    out.presence_penalty   = p.presence_penalty;
    out.frequency_penalty  = p.frequency_penalty;
    out.repetition_penalty = p.repetition_penalty;
    return out;
}

} // namespace

void fill_prompt_summary(const ninfer::PromptSummary& src, NinferPromptSummary* dst) noexcept {
    if (!dst) { return; }
    std::memset(dst, 0, sizeof(*dst));
    dst->prompt_tokens             = src.prompt_tokens;
    dst->starts_in_reasoning       = src.starts_in_reasoning ? 1u : 0u;
    dst->thinking_enabled          = src.thinking_enabled ? 1u : 0u;
    dst->has_media                 = src.has_media ? 1u : 0u;
    dst->has_reasoning_frontier    = src.reasoning_frontier.has_value() ? 1u : 0u;
    dst->has_continuation_frontier = src.continuation_frontier.has_value() ? 1u : 0u;
    dst->reasoning_frontier        = src.reasoning_frontier.value_or(0u);
    dst->continuation_frontier     = src.continuation_frontier.value_or(0u);
}

ninfer::PromptInput convert_prompt_input(const NinferPromptInput& in) {
    if (in.struct_size != sizeof(NinferPromptInput) ||
        in.options.struct_size != sizeof(NinferPromptOptions)) {
        throw std::invalid_argument("NinferPromptInput/Options struct_size mismatch");
    }
    ninfer::PromptInput out;
    if (in.message_count > 0 && !in.messages) {
        throw std::invalid_argument("messages is null with non-zero message_count");
    }
    out.messages.reserve(in.message_count);
    for (size_t i = 0; i < in.message_count; ++i) {
        const NinferChatMessage& cm = in.messages[i];
        ninfer::ChatMessage msg;
        msg.role                 = convert_role(cm.role);
        msg.tool_result_is_error = cm.tool_result_is_error != 0;
        msg.reasoning_content    = std::string(to_sv(cm.reasoning_content));
        msg.tool_call_id         = std::string(to_sv(cm.tool_call_id));
        if (cm.part_count > 0 && !cm.parts) {
            throw std::invalid_argument("parts is null with non-zero part_count");
        }
        msg.parts.reserve(cm.part_count);
        for (size_t p = 0; p < cm.part_count; ++p) {
            const NinferMessagePart& cp = cm.parts[p];
            ninfer::MessagePart part;
            if (cp.kind == 0) {
                part.kind = ninfer::MessagePartKind::Text;
                part.text = std::string(to_sv(cp.text));
            } else {
                part.kind = ninfer::MessagePartKind::Media;
                part.media.kind = cp.media.kind == NINFER_MEDIA_VIDEO ? ninfer::MediaKind::Video
                                                                      : ninfer::MediaKind::Image;
                part.media.image_resize_policy =
                    cp.media.image_resize_policy == NINFER_IMG_REJECT_OVERSIZED
                        ? ninfer::ImageResizePolicy::RejectOversized
                        : ninfer::ImageResizePolicy::Downsize;
                if (cp.media.bytes.len > 0) {
                    if (!cp.media.bytes.ptr) {
                        throw std::invalid_argument("media.bytes.ptr is null with non-zero len");
                    }
                    part.media.bytes.assign(cp.media.bytes.ptr,
                                            cp.media.bytes.ptr + cp.media.bytes.len);
                }
                part.media.media_type  = std::string(to_sv(cp.media.media_type));
                part.media.source_name = std::string(to_sv(cp.media.source_name));
            }
            msg.parts.push_back(std::move(part));
        }
        if (cm.tool_call_count > 0 && !cm.tool_calls) {
            throw std::invalid_argument("tool_calls is null with non-zero tool_call_count");
        }
        msg.tool_calls.reserve(cm.tool_call_count);
        for (size_t t = 0; t < cm.tool_call_count; ++t) {
            const NinferToolCallInput& tc = cm.tool_calls[t];
            msg.tool_calls.push_back(ninfer::ToolCall{
                .id             = std::string(to_sv(tc.id)),
                .name           = std::string(to_sv(tc.name)),
                .arguments_json = std::string(to_sv(tc.arguments_json)),
            });
        }
        out.messages.push_back(std::move(msg));
    }

    out.options.continuation =
        in.options.continuation == NINFER_CONT_CONTINUE_FINAL_ASSISTANT
            ? ninfer::PromptContinuationMode::ContinueFinalAssistant
            : ninfer::PromptContinuationMode::NewAssistantTurn;
    out.options.enable_thinking            = opt_tri_bool(in.options.enable_thinking);
    out.options.reasoning_effort           = opt_effort(in.options.reasoning_effort);
    out.options.preserve_thinking          = opt_tri_bool(in.options.preserve_thinking);
    out.options.defaults.enable_thinking   = opt_tri_bool(in.options.default_enable_thinking);
    out.options.defaults.preserve_thinking = opt_tri_bool(in.options.default_preserve_thinking);
    out.options.add_vision_id              = in.options.add_vision_id != 0;
    out.options.chat_template_kwargs_json  = std::string(to_sv(in.options.chat_template_kwargs_json));
    if (in.options.tool_json_count > 0 && !in.options.tool_jsons) {
        throw std::invalid_argument("tool_jsons is null with non-zero tool_json_count");
    }
    out.options.tool_jsons.reserve(in.options.tool_json_count);
    for (size_t t = 0; t < in.options.tool_json_count; ++t) {
        out.options.tool_jsons.emplace_back(to_sv(in.options.tool_jsons[t]));
    }

    if (const auto sk = to_sv(in.context_cache.session_key); !sk.empty()) {
        out.context_cache.session_key = std::string(sk);
    }
    out.context_cache.allow_engine_automatic_shared_prefixes =
        in.context_cache.allow_engine_automatic_shared_prefixes != 0;
    out.context_cache.update_session_index = in.context_cache.update_session_index != 0;
    if (in.context_cache.marker_count > 0 && !in.context_cache.markers) {
        throw std::invalid_argument("markers is null with non-zero marker_count");
    }
    out.context_cache.markers.reserve(in.context_cache.marker_count);
    for (size_t m = 0; m < in.context_cache.marker_count; ++m) {
        const NinferPromptCacheMarker& cm = in.context_cache.markers[m];
        ninfer::PromptCacheMarker mk;
        mk.after_message_count       = cm.after_message_count;
        mk.kind                      = static_cast<ninfer::PromptCacheMarkerKind>(cm.kind);
        mk.evidence                  = static_cast<ninfer::SharedCandidateEvidence>(cm.evidence);
        mk.location                  = static_cast<ninfer::PromptCacheMarkerLocation>(cm.location);
        mk.leading_instruction_bytes = cm.leading_instruction_bytes;
        mk.after_tool_count          = cm.after_tool_count;
        mk.after_message_part_count  = cm.after_message_part_count;
        mk.after_tool_call_count     = cm.after_tool_call_count;
        mk.reasoning_bytes           = cm.reasoning_bytes;
        out.context_cache.markers.push_back(mk);
    }
    return out;
}

} // namespace ninfer::capi

extern "C" {

NINFER_API uint32_t NINFER_CALL ninfer_engine_vocab_size(const NinferEngine*) {
    // TODO(strangler §1.4 item 2): Expose vocab_size on EngineDescription without a probe.
    return 0u;
}

NINFER_API uint32_t NINFER_CALL ninfer_engine_hidden_size(const NinferEngine*) {
    // TODO(strangler §1.4 item 2): Expose hidden_size on EngineDescription without a probe.
    return 0u;
}

NINFER_API uint32_t NINFER_CALL ninfer_engine_num_layers(const NinferEngine*) {
    // TODO(strangler §1.4 item 2): Expose num_layers on EngineDescription without a probe.
    return 0u;
}

NINFER_API int32_t NINFER_CALL ninfer_engine_sampling_defaults(
    const NinferEngine* engine, NinferModelSamplingDefaults* out_defaults, NinferError* err) {
    if (!engine || !engine->engine || !out_defaults) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT,
                                "engine and out_defaults must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    NINFER_CAPI_TRY
    const auto d               = engine->engine->sampling_defaults();
    out_defaults->thinking     = ninfer::capi::to_c_preset(d.thinking);
    out_defaults->non_thinking = ninfer::capi::to_c_preset(d.non_thinking);
    return NINFER_OK;
    NINFER_CAPI_CATCH(err)
}

NINFER_API int32_t NINFER_CALL ninfer_engine_prompt_capabilities(
    const NinferEngine* engine, NinferPromptCapabilities* out_caps, NinferError* err) {
    if (!engine || !engine->engine || !out_caps) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT,
                                "engine and out_caps must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    NINFER_CAPI_TRY
    const auto& caps = engine->engine->prompt_capabilities();
    std::memset(out_caps, 0, sizeof(*out_caps));
    uint32_t mask = 0;
    for (const auto effort : caps.reasoning_effort.supported) {
        mask |= (1u << static_cast<uint32_t>(effort));
    }
    out_caps->supported_efforts_mask = mask;
    out_caps->default_effort =
        caps.reasoning_effort.default_effort
            ? static_cast<uint8_t>(*caps.reasoning_effort.default_effort)
            : static_cast<uint8_t>(NINFER_EFFORT_UNSET);
    return NINFER_OK;
    NINFER_CAPI_CATCH(err)
}

NINFER_API int32_t NINFER_CALL ninfer_engine_chat_template_source(const NinferEngine* engine,
                                                                  NinferOwnedBuffer* out_utf8,
                                                                  NinferError* err) {
    if (!engine || !engine->engine) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT, "engine must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    NINFER_CAPI_TRY
    return ninfer::capi::alloc_owned_text(engine->engine->chat_template_source(), out_utf8, err);
    NINFER_CAPI_CATCH(err)
}

NINFER_API int32_t NINFER_CALL ninfer_engine_tokenize_text(const NinferEngine* engine,
                                                           NinferStrView text,
                                                           uint8_t allow_special,
                                                           NinferTokenId* out_tokens,
                                                           size_t out_capacity, size_t* out_count,
                                                           NinferError* err) {
    if (!engine || !engine->engine || !out_count) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT,
                                "engine and out_count must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    if (allow_special == 0) {
        // TODO(strangler §1.4 item 1): Thread EncodeOptions::parse_added_tokens = false through
        // Engine::tokenize_text(sv, allow_special) in Wave 2B so native Rust encoding_qwen4 runs
        // directly against the artifact's embedded BPE vocabulary with anti-injection guarantees.
        ninfer::capi::set_error(
            err, NINFER_ERR_UNSUPPORTED,
            "allow_special=0 awaits Engine::tokenize_text(text, allow_special) plumbing", 501);
        return NINFER_ERR_UNSUPPORTED;
    }
    NINFER_CAPI_TRY
    const auto ids = engine->engine->tokenize_text(ninfer::capi::to_sv(text));
    *out_count     = ids.size();
    if (ids.size() > out_capacity) {
        ninfer::capi::set_error(err, NINFER_ERR_BUFFER_TOO_SMALL,
                                "out_tokens capacity smaller than token count", 400);
        return NINFER_ERR_BUFFER_TOO_SMALL;
    }
    if (!ids.empty()) {
        if (!out_tokens) {
            ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT, "out_tokens is null", 400);
            return NINFER_ERR_INVALID_ARGUMENT;
        }
        std::memcpy(out_tokens, ids.data(), ids.size() * sizeof(NinferTokenId));
    }
    return NINFER_OK;
    NINFER_CAPI_CATCH(err)
}

NINFER_API int32_t NINFER_CALL ninfer_engine_token_bytes(const NinferEngine* engine,
                                                         NinferTokenId token_id, uint8_t* out_buf,
                                                         size_t out_capacity, size_t* out_len,
                                                         NinferError* err) {
    if (!engine || !engine->engine || !out_len) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT,
                                "engine and out_len must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    NINFER_CAPI_TRY
    const std::string bytes = engine->engine->token_bytes(token_id);
    *out_len                = bytes.size();
    if (bytes.size() > out_capacity) {
        ninfer::capi::set_error(err, NINFER_ERR_BUFFER_TOO_SMALL,
                                "out_buf capacity smaller than token byte length", 400);
        return NINFER_ERR_BUFFER_TOO_SMALL;
    }
    if (!bytes.empty()) {
        if (!out_buf) {
            ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT, "out_buf is null", 400);
            return NINFER_ERR_INVALID_ARGUMENT;
        }
        std::memcpy(out_buf, bytes.data(), bytes.size());
    }
    return NINFER_OK;
    NINFER_CAPI_CATCH(err)
}

NINFER_API int32_t NINFER_CALL ninfer_prompt_prepare_chat(const NinferEngine* engine,
                                                          const NinferPromptInput* input,
                                                          uint64_t deadline_timeout_ms,
                                                          const NinferCancelToken* cancel,
                                                          NinferPrompt** out_prompt,
                                                          NinferError* err) {
    if (!engine || !engine->engine || !input || !out_prompt) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT,
                                "engine, input, and out_prompt must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    *out_prompt = nullptr;
    NINFER_CAPI_TRY
    auto cpp_input  = ninfer::capi::convert_prompt_input(*input);
    auto control    = ninfer::capi::make_prep_control(deadline_timeout_ms, cancel);
    auto wrapper    = std::make_unique<NinferPrompt>();
    wrapper->prompt = engine->engine->prepare(std::move(cpp_input), control);
    *out_prompt     = wrapper.release();
    return NINFER_OK;
    NINFER_CAPI_CATCH(err)
}

NINFER_API int32_t NINFER_CALL ninfer_prompt_prepare_tokens(const NinferEngine* engine,
                                                            const NinferTokenId* tokens,
                                                            size_t token_count,
                                                            const NinferTokenPromptMeta* meta,
                                                            NinferPrompt** out_prompt,
                                                            NinferError* err) {
    if (!engine || !engine->engine || !out_prompt || (token_count > 0 && !tokens)) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT, "invalid arguments", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    *out_prompt = nullptr;
    bool allow_prefix_identity = true;
    if (meta) {
        if (meta->struct_size != sizeof(NinferTokenPromptMeta)) {
            ninfer::capi::set_error(err, NINFER_ERR_ABI_MISMATCH,
                                    "NinferTokenPromptMeta.struct_size mismatch", 400);
            return NINFER_ERR_ABI_MISMATCH;
        }
        allow_prefix_identity = meta->allow_prefix_identity != 0;
        if ((meta->tool_json_count > 0 && !meta->tool_jsons) ||
            (meta->boundary_count > 0 && !meta->boundaries) ||
            (meta->session_key.len > 0 && !meta->session_key.ptr) ||
            (meta->continuation_content.len > 0 && !meta->continuation_content.ptr)) {
            ninfer::capi::set_error(
                err, NINFER_ERR_INVALID_ARGUMENT,
                "null pointer with non-zero length/count in NinferTokenPromptMeta", 400);
            return NINFER_ERR_INVALID_ARGUMENT;
        }
        // TODO(strangler §1.4 item 3): Forward full PreparedOutput & cache boundary metadata
        // (starts_in_reasoning, thinking_enabled, enable_thinking, tool_jsons, has_tool_history,
        // session_key, frontiers, continuation_content, boundaries) once Engine::prepare_tokens
        // accepts meta.
        if (meta->starts_in_reasoning != 0 || meta->thinking_enabled != 0 ||
            meta->enable_thinking != NINFER_OPT_UNSET || meta->has_tool_history != 0 ||
            meta->has_reasoning_frontier != 0 || meta->has_continuation_frontier != 0 ||
            !ninfer::capi::to_sv(meta->session_key).empty() ||
            !ninfer::capi::to_sv(meta->continuation_content).empty() ||
            meta->tool_json_count > 0 || meta->boundary_count > 0) {
            ninfer::capi::set_error(
                err, NINFER_ERR_UNSUPPORTED,
                "extended NinferTokenPromptMeta fields await Engine::prepare_tokens(meta) plumbing",
                501);
            return NINFER_ERR_UNSUPPORTED;
        }
    }
    NINFER_CAPI_TRY
    std::vector<ninfer::TokenId> ids(tokens, tokens + token_count);
    auto wrapper    = std::make_unique<NinferPrompt>();
    wrapper->prompt = engine->engine->prepare_tokens(std::move(ids), allow_prefix_identity);
    *out_prompt     = wrapper.release();
    return NINFER_OK;
    NINFER_CAPI_CATCH(err)
}

NINFER_API int32_t NINFER_CALL ninfer_prompt_prepare_segments(
    const NinferEngine* engine, const NinferPromptSegment* segments, size_t segment_count,
    const NinferTokenPromptMeta* meta, uint64_t deadline_timeout_ms,
    const NinferCancelToken* cancel, NinferPrompt** out_prompt, NinferError* err) {
    (void)engine;
    (void)segments;
    (void)segment_count;
    (void)meta;
    (void)deadline_timeout_ms;
    (void)cancel;
    if (out_prompt) { *out_prompt = nullptr; }
    // TODO(strangler §1.4 item 3): Wire Engine::prepare_segments once Frontend multimodal
    // token-ID-space expansion lands in Wave 2B.
    ninfer::capi::set_error(
        err, NINFER_ERR_UNSUPPORTED,
        "ninfer_prompt_prepare_segments awaits Engine::prepare_segments plumbing (Phase 2)", 501);
    return NINFER_ERR_UNSUPPORTED;
}

NINFER_API int32_t NINFER_CALL ninfer_engine_count_tokens(const NinferEngine* engine,
                                                          const NinferPromptInput* input,
                                                          uint64_t deadline_timeout_ms,
                                                          const NinferCancelToken* cancel,
                                                          uint32_t* out_token_count,
                                                          NinferError* err) {
    if (!engine || !engine->engine || !input || !out_token_count) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT,
                                "engine, input, and out_token_count must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    NINFER_CAPI_TRY
    auto cpp_input   = ninfer::capi::convert_prompt_input(*input);
    auto control     = ninfer::capi::make_prep_control(deadline_timeout_ms, cancel);
    *out_token_count = engine->engine->count_tokens(std::move(cpp_input), control);
    return NINFER_OK;
    NINFER_CAPI_CATCH(err)
}

NINFER_API void NINFER_CALL ninfer_prompt_summary(const NinferPrompt* prompt,
                                                  NinferPromptSummary* out_summary) {
    if (!prompt || !out_summary) { return; }
    ninfer::capi::fill_prompt_summary(prompt->prompt.summary(), out_summary);
}

NINFER_API void NINFER_CALL ninfer_prompt_prep_stats(const NinferPrompt* prompt,
                                                     NinferPromptPrepStats* out_stats) {
    if (!prompt || !out_stats) { return; }
    const auto& s                            = prompt->prompt.preparation_stats();
    out_stats->seconds                       = s.seconds;
    out_stats->media_preprocess_seconds      = s.media_preprocess_seconds;
    out_stats->media_preprocess_work_seconds = s.media_preprocess_work_seconds;
    out_stats->tokenize_seconds              = s.tokenize_seconds;
    out_stats->media_items                   = s.media_items;
    out_stats->media_bytes                   = s.media_bytes;
    out_stats->raw_patches                   = s.raw_patches;
    out_stats->vision_tokens                 = s.vision_tokens;
    out_stats->patch_bytes                   = s.patch_bytes;
    out_stats->media_cache_hits              = s.media_cache_hits;
    out_stats->media_cache_misses            = s.media_cache_misses;
    out_stats->media_singleflight_waits      = s.media_singleflight_waits;
    out_stats->built_patch_bytes             = s.built_patch_bytes;
    out_stats->reused_patch_bytes            = s.reused_patch_bytes;
}

NINFER_API void NINFER_CALL ninfer_prompt_destroy(NinferPrompt* prompt) { delete prompt; }

} // extern "C"
