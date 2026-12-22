#include "capi_internal.h"

extern "C" {

NINFER_API int32_t NINFER_CALL ninfer_engine_score_tokens(NinferEngine* engine,
                                                          const NinferTokenId* tokens,
                                                          size_t token_count,
                                                          const NinferCausalScoreOptions* opts,
                                                          NinferCausalScores** out_scores,
                                                          NinferError* err) {
    if (!engine || !engine->engine || !tokens || token_count < 2 || !opts || !out_scores) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT,
                                "engine, tokens (>=2), opts, and out_scores are required", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    *out_scores = nullptr;
    if (opts->struct_size != sizeof(NinferCausalScoreOptions)) {
        ninfer::capi::set_error(err, NINFER_ERR_ABI_MISMATCH,
                                "NinferCausalScoreOptions.struct_size mismatch", 400);
        return NINFER_ERR_ABI_MISMATCH;
    }
    if (opts->reference_token_len > 0 && !opts->reference_tokens) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT,
                                "reference_tokens is null with non-zero reference_token_len", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    if (opts->capture_hidden_rows != 0 && opts->caller_hidden_capacity_words > 0 &&
        !opts->caller_hidden_out) {
        ninfer::capi::set_error(
            err, NINFER_ERR_INVALID_ARGUMENT,
            "caller_hidden_out is null with non-zero caller_hidden_capacity_words", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    NINFER_CAPI_TRY
    std::vector<ninfer::TokenId> tok_vec(tokens, tokens + token_count);
    ninfer::CausalScoreReadout readout{};
    readout.reference_count     = opts->reference_count;
    readout.capture_hidden_rows = opts->capture_hidden_rows != 0;
    if (opts->reference_tokens && opts->reference_token_len > 0) {
        readout.reference_tokens.assign(opts->reference_tokens,
                                        opts->reference_tokens + opts->reference_token_len);
    }

    auto wrapper    = std::make_unique<NinferCausalScores>();
    wrapper->scores = engine->engine->score_tokens(std::move(tok_vec), opts->first_target, readout);

    // Stage 1 copy into caller-owned/pinned buffer (Stage 2 threads direct DMA sink into Engine).
    if (opts->capture_hidden_rows != 0 && opts->caller_hidden_out != nullptr) {
        const size_t needed = wrapper->scores.hidden_rows.size();
        if (needed > opts->caller_hidden_capacity_words) {
            ninfer::capi::set_error(err, NINFER_ERR_BUFFER_TOO_SMALL,
                                    "caller_hidden_out capacity smaller than hidden_rows words",
                                    400);
            return NINFER_ERR_BUFFER_TOO_SMALL;
        }
        if (needed > 0) {
            std::memcpy(opts->caller_hidden_out, wrapper->scores.hidden_rows.data(),
                        needed * sizeof(uint16_t));
        }
        wrapper->caller_hidden_ptr   = opts->caller_hidden_out;
        wrapper->caller_hidden_words = needed;
        wrapper->scores.hidden_rows.clear();
        wrapper->scores.hidden_rows.shrink_to_fit();
    }

    *out_scores = wrapper.release();
    return NINFER_OK;
    NINFER_CAPI_CATCH(err)
}

NINFER_API void NINFER_CALL ninfer_causal_scores_view(const NinferCausalScores* scores,
                                                      NinferCausalScoresView* out_view) {
    if (!scores || !out_view) { return; }
    std::memset(out_view, 0, sizeof(*out_view));
    const auto& s             = scores->scores;
    out_view->target_logprobs = s.target_logprobs.empty() ? nullptr : s.target_logprobs.data();
    out_view->target_count    = s.target_logprobs.size();
    out_view->reference_logprobs =
        s.reference_logprobs.empty() ? nullptr : s.reference_logprobs.data();
    out_view->reference_logprob_count = s.reference_logprobs.size();
    out_view->argmax_tokens           = s.argmax_tokens.empty() ? nullptr : s.argmax_tokens.data();
    out_view->argmax_logprobs = s.argmax_logprobs.empty() ? nullptr : s.argmax_logprobs.data();
    out_view->argmax_count    = s.argmax_tokens.size();
    out_view->hidden_size     = s.hidden_size;
    if (scores->caller_hidden_ptr) {
        out_view->hidden_rows      = scores->caller_hidden_ptr;
        out_view->hidden_row_words = scores->caller_hidden_words;
    } else {
        out_view->hidden_rows      = s.hidden_rows.empty() ? nullptr : s.hidden_rows.data();
        out_view->hidden_row_words = s.hidden_rows.size();
    }
}

NINFER_API void NINFER_CALL ninfer_causal_scores_destroy(NinferCausalScores* scores) {
    delete scores;
}

NINFER_API int32_t NINFER_CALL ninfer_engine_score_candidates(
    NinferEngine* engine, const NinferCandidateScoreRequest* req, const NinferCancelToken* cancel,
    NinferCandidateScores** out_scores, NinferError* err) {
    (void)engine;
    (void)cancel;
    if (out_scores) { *out_scores = nullptr; }
    if (!req) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT, "req must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    if (req->struct_size != sizeof(NinferCandidateScoreRequest)) {
        ninfer::capi::set_error(err, NINFER_ERR_ABI_MISMATCH,
                                "NinferCandidateScoreRequest.struct_size mismatch", 400);
        return NINFER_ERR_ABI_MISMATCH;
    }
    // TODO(strangler Phase 3 / Wave 2B): Implement shared-prefix batched candidate scoring over
    // Engine prefix-cache + ops::linear_indexed_gather (RELATIVE_ONLY) / full-vocab (FULL_VOCAB).
    ninfer::capi::set_error(
        err, NINFER_ERR_UNSUPPORTED,
        "ninfer_engine_score_candidates awaits Phase 3 batched gather-GEMV / shared-prefix hook",
        501);
    return NINFER_ERR_UNSUPPORTED;
}

NINFER_API size_t NINFER_CALL ninfer_candidate_scores_count(const NinferCandidateScores* scores) {
    return scores ? scores->branches.size() : 0u;
}

NINFER_API void NINFER_CALL ninfer_candidate_scores_branch(
    const NinferCandidateScores* scores, size_t branch_index,
    NinferCandidateBranchResultView* out_view) {
    if (!scores || !out_view || branch_index >= scores->branches.size()) { return; }
    std::memset(out_view, 0, sizeof(*out_view));
    const auto& b                  = scores->branches[branch_index];
    out_view->status               = b.status;
    out_view->prompt_tokens        = b.prompt_tokens;
    out_view->reused_prompt_tokens = b.reused_prompt_tokens;
    out_view->vision_tokens        = b.vision_tokens;
    out_view->candidates           = b.candidates.empty() ? nullptr : b.candidates.data();
    out_view->candidate_count      = b.candidates.size();
    out_view->top                  = b.top.empty() ? nullptr : b.top.data();
    out_view->top_count            = b.top.size();
    out_view->prompt_pos_sampled =
        b.prompt_pos_sampled.empty() ? nullptr : b.prompt_pos_sampled.data();
    out_view->prompt_pos_count = b.prompt_pos_sampled.size();
    out_view->error_message    = ninfer::capi::from_str(b.error_message);
}

NINFER_API void NINFER_CALL ninfer_candidate_scores_destroy(NinferCandidateScores* scores) {
    delete scores;
}

NINFER_API int32_t NINFER_CALL ninfer_engine_export_hidden_states(
    NinferEngine* engine, NinferPrompt* prompt, const NinferHiddenStatesRequest* req,
    const NinferCancelToken* cancel, NinferHiddenStatesMeta* out_meta, NinferError* err) {
    if (!engine || !engine->engine || !prompt || !req || !out_meta) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT,
                                "engine, prompt, req, and out_meta must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_meta, 0, sizeof(*out_meta));
    if (!static_cast<bool>(prompt->prompt)) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT,
                                "prompt has already been consumed", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    if (req->struct_size != sizeof(NinferHiddenStatesRequest)) {
        ninfer::capi::set_error(err, NINFER_ERR_ABI_MISMATCH,
                                "NinferHiddenStatesRequest.struct_size mismatch", 400);
        return NINFER_ERR_ABI_MISMATCH;
    }
    if (req->layer_count > NINFER_MAX_HIDDEN_TAP_LAYERS) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT,
                                "layer_count exceeds NINFER_MAX_HIDDEN_TAP_LAYERS (8)", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    if (req->out_bf16_capacity_words > 0 && !req->out_bf16_buf) {
        ninfer::capi::set_error(
            err, NINFER_ERR_INVALID_ARGUMENT,
            "out_bf16_buf is null with non-zero out_bf16_capacity_words", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }

    const uint32_t prompt_tokens    = prompt->prompt.summary().prompt_tokens;
    const uint32_t effective_layers = req->layer_count == 0 ? 1u : req->layer_count;
    const uint32_t known_hidden     = ninfer_engine_hidden_size(engine);
    out_meta->seq_len               = prompt_tokens;
    out_meta->num_layers            = effective_layers;
    out_meta->hidden_size           = known_hidden;

    if (prompt_tokens > 0) {
        if (known_hidden > 0) {
            const size_t per_layer = static_cast<size_t>(prompt_tokens) *
                                     static_cast<size_t>(known_hidden);
            if (per_layer / static_cast<size_t>(known_hidden) !=
                    static_cast<size_t>(prompt_tokens) ||
                per_layer > (SIZE_MAX / static_cast<size_t>(effective_layers))) {
                ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT,
                                        "hidden states buffer size overflow", 400);
                return NINFER_ERR_INVALID_ARGUMENT;
            }
            const size_t expected_words   = per_layer * static_cast<size_t>(effective_layers);
            out_meta->required_bf16_words = expected_words;
            if (!req->out_bf16_buf || expected_words > req->out_bf16_capacity_words) {
                ninfer::capi::set_error(err, NINFER_ERR_BUFFER_TOO_SMALL,
                                        "out_bf16_buf capacity smaller than required_bf16_words",
                                        400);
                return NINFER_ERR_BUFFER_TOO_SMALL;
            }
        } else if (!req->out_bf16_buf || req->out_bf16_capacity_words == 0) {
            ninfer::capi::set_error(
                err,
                !req->out_bf16_buf ? NINFER_ERR_INVALID_ARGUMENT : NINFER_ERR_BUFFER_TOO_SMALL,
                !req->out_bf16_buf ? "out_bf16_buf must not be null for non-empty prompt"
                                   : "out_bf16_capacity_words must be > 0 for non-empty prompt",
                400);
            return !req->out_bf16_buf ? NINFER_ERR_INVALID_ARGUMENT : NINFER_ERR_BUFFER_TOO_SMALL;
        }
    }

    NINFER_CAPI_TRY
    ninfer::RequestOptions ropts{};
    ropts.execution.requested_output_tokens      = 1;
    ropts.execution.sampling.temperature         = 0.0f;
    ropts.execution.allow_prefix_reuse           = false;
    ropts.execution.allow_prefix_publication     = false;
    ropts.execution.capture_prompt_hidden_states = true;
    if (req->layer_count == 0) {
        ropts.execution.hidden_states_layers.push_back(NINFER_HIDDEN_TAP_FINAL_NORM);
    } else {
        ropts.execution.hidden_states_layers.assign(req->layers, req->layers + req->layer_count);
    }

    ninfer::GenerationObservationOptions obs{};
    obs.route_tag = req->route_tag;
    auto handle   = engine->engine->submit(std::move(prompt->prompt), std::move(ropts),
                                           ninfer::OutputConsumerMode::Aggregate, std::move(obs));
    const auto res = handle.wait(nullptr, ninfer::capi::make_cancel_view(cancel));

    const uint32_t seq_len     = res.prompt.prompt_tokens;
    const uint32_t hidden_size = res.prompt_hidden_size;
    const size_t needed_words  = res.prompt_hidden_rows.size();
    out_meta->seq_len             = seq_len;
    out_meta->num_layers          = effective_layers;
    out_meta->hidden_size         = hidden_size;
    out_meta->required_bf16_words = needed_words;
    out_meta->prefill_seconds     = res.stats.timings.prefill_seconds;
    out_meta->vision_seconds      = res.stats.timings.vision_seconds;

    if (needed_words > req->out_bf16_capacity_words ||
        (needed_words > 0 && !req->out_bf16_buf)) {
        // Do NOT delete prompt on any error return; caller always owns ninfer_prompt_destroy on
        // status != NINFER_OK (prompt->prompt is now moved-from and cannot be reused).
        ninfer::capi::set_error(err, NINFER_ERR_BUFFER_TOO_SMALL,
                                "out_bf16_buf capacity smaller than required_bf16_words", 400);
        return NINFER_ERR_BUFFER_TOO_SMALL;
    }
    if (needed_words > 0) {
        // Stage 1 single copy into caller-provided/pinned buffer (Stage 2 adds direct D2H DMA).
        std::memcpy(req->out_bf16_buf, res.prompt_hidden_rows.data(),
                    needed_words * sizeof(uint16_t));
    }
    if (req->out_token_ids && req->out_token_capacity >= res.prompt_token_ids.size() &&
        !res.prompt_token_ids.empty()) {
        std::memcpy(req->out_token_ids, res.prompt_token_ids.data(),
                    res.prompt_token_ids.size() * sizeof(NinferTokenId));
    }
    if (req->out_token_types && req->out_token_capacity >= res.prompt_token_types.size() &&
        !res.prompt_token_types.empty()) {
        std::memcpy(req->out_token_types, res.prompt_token_types.data(),
                    res.prompt_token_types.size() * sizeof(uint8_t));
    }
    delete prompt;
    return NINFER_OK;
    NINFER_CAPI_CATCH(err)
}

} // extern "C"
