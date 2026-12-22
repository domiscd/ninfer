#include "capi_internal.h"

namespace ninfer::capi {
namespace {

class CapiOutputSink final : public ninfer::OutputSink {
public:
    CapiOutputSink(const NinferStreamCallbacks& cb, NinferCancelToken* cancel_tok)
        : cb_(cb), cancel_tok_(cancel_tok) {}

    [[nodiscard]] bool callback_cancelled() const noexcept { return cancelled_; }

    void start(ninfer::GenerationStart start) override {
        if (!cb_.on_start || cancelled_) { return; }
        NinferGenerationStart c{};
        fill_prompt_summary(start.prompt, &c.prompt);
        c.reused_prompt_tokens = start.reused_prompt_tokens;
        if (cb_.on_start(&c, cb_.user_data) != 0) { trigger_cancel(); }
    }

    void progress(ninfer::PromptProgress progress) override {
        if (!cb_.on_progress || cancelled_) { return; }
        NinferPromptProgress c{};
        c.total_prompt_tokens     = progress.total_prompt_tokens;
        c.reused_prompt_tokens    = progress.reused_prompt_tokens;
        c.processed_prompt_tokens = progress.processed_prompt_tokens;
        c.elapsed_ns              = progress.elapsed_ns;
        if (cb_.on_progress(&c, cb_.user_data) != 0) { trigger_cancel(); }
    }

    void timing(ninfer::GenerationTimingObservation timing) override {
        if (!cb_.on_timing || cancelled_) { return; }
        NinferTimingObs c{};
        c.generated_tokens      = timing.generated_tokens;
        c.prompt_elapsed_ns     = timing.prompt_elapsed_ns;
        c.generation_elapsed_ns = timing.generation_elapsed_ns;
        if (cb_.on_timing(&c, cb_.user_data) != 0) { trigger_cancel(); }
    }

    void publish(ninfer::OutputEvent event) override {
        if (!cb_.on_event || cancelled_) { return; }
        NinferStreamEvent c{};
        if (const auto* delta = std::get_if<ninfer::OutputDelta>(&event)) {
            c.kind = static_cast<uint8_t>(delta->channel == ninfer::OutputChannel::Reasoning
                                              ? NINFER_EVENT_REASONING_DELTA
                                              : NINFER_EVENT_CONTENT_DELTA);
            c.text = from_str(delta->text);
        } else if (const auto* ts = std::get_if<ninfer::ToolCallStart>(&event)) {
            c.kind       = static_cast<uint8_t>(NINFER_EVENT_TOOL_CALL_START);
            c.tool_index = ts->index;
            c.text       = from_str(ts->name);
        } else if (const auto* ta = std::get_if<ninfer::ToolArgumentsDelta>(&event)) {
            c.kind               = static_cast<uint8_t>(NINFER_EVENT_TOOL_ARGS_DELTA);
            c.tool_index         = ta->index;
            c.parameter_complete = ta->parameter_complete ? 1u : 0u;
            c.text               = from_str(ta->text);
        } else if (const auto* te = std::get_if<ninfer::ToolCallEnd>(&event)) {
            c.kind        = static_cast<uint8_t>(NINFER_EVENT_TOOL_CALL_END);
            c.tool_index  = te->index;
            c.tool_status = static_cast<uint8_t>(te->status);
        }
        if (cb_.on_event(&c, cb_.user_data) != 0) { trigger_cancel(); }
    }

private:
    void trigger_cancel() noexcept {
        cancelled_ = true;
        if (cancel_tok_) { cancel_tok_->cancelled.store(1u, std::memory_order_release); }
    }

    NinferStreamCallbacks cb_;
    NinferCancelToken* cancel_tok_ = nullptr;
    bool cancelled_                = false;
};

void build_logprobs_views(const std::vector<ninfer::TokenLogprobs>& src,
                          std::vector<std::vector<NinferTokenLogprob>>& top_bufs,
                          std::vector<std::vector<NinferTokenLogprob>>& cand_bufs,
                          std::vector<NinferTokenLogprobsView>& out_views) {
    top_bufs.resize(src.size());
    cand_bufs.resize(src.size());
    out_views.resize(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        const auto& pos = src[i];
        auto& tops      = top_bufs[i];
        tops.resize(pos.top.size());
        for (size_t k = 0; k < pos.top.size(); ++k) {
            tops[k] = NinferTokenLogprob{pos.top[k].token, pos.top[k].logprob,
                                         pos.top[k].raw_logprob};
        }
        auto& cands = cand_bufs[i];
        cands.resize(pos.candidates.size());
        for (size_t k = 0; k < pos.candidates.size(); ++k) {
            cands[k] = NinferTokenLogprob{pos.candidates[k].token, pos.candidates[k].logprob,
                                          pos.candidates[k].raw_logprob};
        }
        NinferTokenLogprobsView v{};
        v.forced          = pos.forced ? 1u : 0u;
        v.sampled         = NinferTokenLogprob{pos.sampled.token, pos.sampled.logprob,
                                       pos.sampled.raw_logprob};
        v.top             = tops.empty() ? nullptr : tops.data();
        v.top_count       = tops.size();
        v.candidates      = cands.empty() ? nullptr : cands.data();
        v.candidate_count = cands.size();
        out_views[i]      = v;
    }
}

} // namespace

ninfer::OutputConstraint convert_constraint(const NinferOutputConstraint& c) {
    switch (c.kind) {
    case NINFER_CONSTRAINT_GRAMMAR:
        return ninfer::OutputConstraint::grammar(std::string(to_sv(c.source)));
    case NINFER_CONSTRAINT_JSON_OBJECT:
        return ninfer::OutputConstraint::json_object();
    case NINFER_CONSTRAINT_JSON_SCHEMA:
        return ninfer::OutputConstraint::json_schema(std::string(to_sv(c.source)));
    case NINFER_CONSTRAINT_CHOICE: {
        if (c.choice_count > 0 && !c.choices) {
            throw std::invalid_argument("choices is null with non-zero choice_count");
        }
        std::vector<std::string> vals;
        vals.reserve(c.choice_count);
        for (size_t i = 0; i < c.choice_count; ++i) { vals.emplace_back(to_sv(c.choices[i])); }
        return ninfer::OutputConstraint::choice(std::move(vals));
    }
    case NINFER_CONSTRAINT_REGEX:
        return ninfer::OutputConstraint::regex(std::string(to_sv(c.source)));
    default:
        throw std::invalid_argument("unknown NinferOutputConstraintKind value");
    }
}

} // namespace ninfer::capi

extern "C" {

NINFER_API void NINFER_CALL ninfer_request_options_default(NinferRequestOptions* opts) {
    if (!opts) { return; }
    std::memset(opts, 0, sizeof(*opts));
    opts->struct_size                 = static_cast<uint32_t>(sizeof(NinferRequestOptions));
    opts->tool_name_max_length        = 128u;
    opts->allow_prefix_reuse          = 1u;
    opts->allow_prefix_publication    = 1u;
    opts->include_model_default_stops = 1u;
    opts->consumer_mode               = NINFER_CONSUMER_AGGREGATE;
    opts->tool_choice.mode            = NINFER_TOOL_CHOICE_AUTO;
    opts->tool_choice.parallel        = 1u;
    opts->tool_choice.constraints     = NINFER_TOOL_CONSTRAINT_BASIC;
}

NINFER_API int32_t NINFER_CALL ninfer_engine_submit(
    NinferEngine* engine, NinferPrompt* prompt, const NinferRequestOptions* opts,
    const NinferObservationCallbacks* obs_callbacks, NinferRequest** out_request,
    NinferError* err) {
    if (!engine || !engine->engine || !prompt || !opts || !out_request) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT,
                                "engine, prompt, opts, and out_request must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    *out_request = nullptr;
    if (!static_cast<bool>(prompt->prompt)) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT,
                                "prompt has already been consumed", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    if (opts->struct_size != sizeof(NinferRequestOptions)) {
        ninfer::capi::set_error(err, NINFER_ERR_ABI_MISMATCH,
                                "NinferRequestOptions.struct_size mismatch", 400);
        return NINFER_ERR_ABI_MISMATCH;
    }
    NINFER_CAPI_TRY
    ninfer::RequestOptions req{};
    if (opts->constraint.kind != NINFER_CONSTRAINT_NONE) {
        req.constraint = ninfer::capi::convert_constraint(opts->constraint);
    }
    req.tool_choice.mode        = static_cast<ninfer::ToolChoiceMode>(opts->tool_choice.mode);
    req.tool_choice.parallel    = opts->tool_choice.parallel != 0;
    req.tool_choice.constraints = static_cast<ninfer::ToolConstraintMode>(
        opts->tool_choice.constraints);
    if (opts->tool_choice.has_allowed_names != 0) {
        if (opts->tool_choice.allowed_name_count > 0 && !opts->tool_choice.allowed_names) {
            throw std::invalid_argument("allowed_names is null with non-zero allowed_name_count");
        }
        std::vector<std::string> names;
        names.reserve(opts->tool_choice.allowed_name_count);
        for (size_t i = 0; i < opts->tool_choice.allowed_name_count; ++i) {
            names.emplace_back(ninfer::capi::to_sv(opts->tool_choice.allowed_names[i]));
        }
        req.tool_choice.allowed_names = std::move(names);
    }

    auto& ex = req.execution;
    const uint32_t smask = opts->sampling.present_mask;
    if (smask & NINFER_SAMP_HAS_TEMPERATURE) { ex.sampling.temperature = opts->sampling.temperature; }
    if (smask & NINFER_SAMP_HAS_TOP_K) { ex.sampling.top_k = opts->sampling.top_k; }
    if (smask & NINFER_SAMP_HAS_TOP_P) { ex.sampling.top_p = opts->sampling.top_p; }
    if (smask & NINFER_SAMP_HAS_MIN_P) { ex.sampling.min_p = opts->sampling.min_p; }
    if (smask & NINFER_SAMP_HAS_PRESENCE_PENALTY) {
        ex.sampling.presence_penalty = opts->sampling.presence_penalty;
    }
    if (smask & NINFER_SAMP_HAS_FREQUENCY_PENALTY) {
        ex.sampling.frequency_penalty = opts->sampling.frequency_penalty;
    }
    if (smask & NINFER_SAMP_HAS_REPETITION_PENALTY) {
        ex.sampling.repetition_penalty = opts->sampling.repetition_penalty;
    }
    if (smask & NINFER_SAMP_HAS_SEED) { ex.sampling.seed = opts->sampling.seed; }

    ex.logprobs.enabled = opts->logprobs_enabled != 0;
    ex.logprobs.top     = opts->top_logprobs;
    if (opts->logprob_candidate_count > 0) {
        if (!opts->logprob_candidates) {
            throw std::invalid_argument(
                "logprob_candidates is null with non-zero logprob_candidate_count");
        }
        ex.logprobs.candidates.assign(opts->logprob_candidates,
                                      opts->logprob_candidates + opts->logprob_candidate_count);
    }
    if (opts->logprob_prompt_position_count > 0) {
        if (!opts->logprob_prompt_positions) {
            throw std::invalid_argument(
                "logprob_prompt_positions is null with non-zero logprob_prompt_position_count");
        }
        ex.logprobs.prompt_positions.assign(
            opts->logprob_prompt_positions,
            opts->logprob_prompt_positions + opts->logprob_prompt_position_count);
    }
    ex.capture_reasoning_features   = opts->capture_reasoning_features != 0;
    ex.capture_prompt_hidden_states = opts->capture_prompt_hidden_states != 0;
    if (opts->hidden_states_layer_count > 0) {
        if (!opts->hidden_states_layers) {
            throw std::invalid_argument(
                "hidden_states_layers is null with non-zero hidden_states_layer_count");
        }
        ex.hidden_states_layers.assign(
            opts->hidden_states_layers,
            opts->hidden_states_layers + opts->hidden_states_layer_count);
    }
    ex.requested_output_tokens  = opts->requested_output_tokens;
    ex.allow_prefix_reuse       = opts->allow_prefix_reuse != 0;
    ex.allow_prefix_publication = opts->allow_prefix_publication != 0;
    if (opts->has_thinking_budget != 0) { ex.thinking.budget = opts->thinking_budget; }

    req.stop.include_model_defaults = opts->include_model_default_stops != 0;
    req.stop.publish_stop_token     = opts->publish_stop_token != 0;
    if (opts->stop_token_id_count > 0) {
        if (!opts->stop_token_ids) {
            throw std::invalid_argument("stop_token_ids is null with non-zero stop_token_id_count");
        }
        req.stop.token_ids.assign(opts->stop_token_ids,
                                  opts->stop_token_ids + opts->stop_token_id_count);
    }
    if (opts->stop_string_count > 0 && !opts->stop_strings) {
        throw std::invalid_argument("stop_strings is null with non-zero stop_string_count");
    }
    req.stop.strings.reserve(opts->stop_string_count);
    for (size_t i = 0; i < opts->stop_string_count; ++i) {
        const auto& s = opts->stop_strings[i];
        req.stop.strings.push_back(ninfer::StopString{
            .text              = std::string(ninfer::capi::to_sv(s.text)),
            .channel           = s.channel == NINFER_CHANNEL_REASONING
                                     ? ninfer::OutputChannel::Reasoning
                                     : ninfer::OutputChannel::Content,
            .include_in_output = s.include_in_output != 0,
        });
    }

    req.output.raw                     = opts->output_raw != 0;
    req.output.preserve_special_tokens = opts->preserve_special_tokens != 0;
    req.output.tool_name_max_length    = opts->tool_name_max_length;

    auto wrapper = std::make_unique<NinferRequest>();
    ninfer::GenerationObservationOptions obs{};
    obs.constraint_timings = opts->obs_constraint_timings != 0;
    obs.live_timings       = opts->obs_live_timings != 0;
    obs.prompt_progress    = opts->obs_prompt_progress != 0;
    obs.route_tag          = opts->obs_route_tag;
    if (obs_callbacks) {
        wrapper->obs = *obs_callbacks; // Copied by value; user_data must outlive wait()/destroy().
        if (wrapper->obs.on_first_token) {
            const auto fn = wrapper->obs.on_first_token;
            void* ud      = wrapper->obs.user_data;
            obs.first_token = [fn, ud](const ninfer::GenerationFirstTokenObservation& o) {
                NinferFirstTokenObs c{o.prepare_seconds, o.elapsed_since_submit_seconds,
                                      o.queue_wait_seconds};
                fn(&c, ud);
            };
        }
        if (wrapper->obs.on_scheduling) {
            const auto fn = wrapper->obs.on_scheduling;
            void* ud      = wrapper->obs.user_data;
            obs.scheduling = [fn, ud](const ninfer::GenerationSchedulingObservation& o) {
                NinferSchedulingObs c{};
                c.transition              = static_cast<uint8_t>(o.transition);
                c.route                   = static_cast<uint8_t>(o.route);
                c.phase                   = static_cast<uint8_t>(o.phase);
                c.engine_request_id       = o.engine_request_id;
                c.steady_ns               = o.steady_ns;
                c.elapsed_ns              = o.elapsed_ns;
                c.preemption_index        = o.preemption_index;
                c.global_prefill_tokens   = o.global_prefill_tokens;
                c.global_decode_tokens    = o.global_decode_tokens;
                c.global_replayed_tokens  = o.global_replayed_tokens;
                c.request_prefill_tokens  = o.request_prefill_tokens;
                c.request_decode_tokens   = o.request_decode_tokens;
                c.request_replayed_tokens = o.request_replayed_tokens;
                fn(&c, ud);
            };
        }
    }

    const auto mode = opts->consumer_mode == NINFER_CONSUMER_STREAMING
                          ? ninfer::OutputConsumerMode::Streaming
                          : ninfer::OutputConsumerMode::Aggregate;
    std::chrono::steady_clock::time_point deadline{};
    if (opts->pending_timeout_ms > 0) {
        deadline = std::chrono::steady_clock::now() +
                   std::chrono::milliseconds(opts->pending_timeout_ms);
    }

    // Consume prompt only once Engine::submit succeeds.
    wrapper->handle = engine->engine->submit(std::move(prompt->prompt), std::move(req), mode,
                                             std::move(obs), deadline);
    delete prompt;
    *out_request = wrapper.release();
    return NINFER_OK;
    NINFER_CAPI_CATCH(err)
}

NINFER_API uint64_t NINFER_CALL ninfer_request_id(const NinferRequest* req) {
    return req ? req->handle.request_id() : 0u;
}

NINFER_API void NINFER_CALL ninfer_request_resolved_sampling(
    const NinferRequest* req, NinferResolvedSampling* out_sampling) {
    if (!req || !out_sampling) { return; }
    const auto& s                    = req->handle.resolved_sampling();
    out_sampling->temperature        = s.temperature;
    out_sampling->top_k              = s.top_k;
    out_sampling->top_p              = s.top_p;
    out_sampling->min_p              = s.min_p;
    out_sampling->presence_penalty   = s.presence_penalty;
    out_sampling->frequency_penalty  = s.frequency_penalty;
    out_sampling->repetition_penalty = s.repetition_penalty;
    out_sampling->_pad               = 0u;
    out_sampling->seed               = s.seed;
}

NINFER_API int32_t NINFER_CALL ninfer_request_wait_for_admission(
    NinferRequest* req, const NinferCancelToken* cancel, NinferError* err) {
    if (!req) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT, "req must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    NINFER_CAPI_TRY
    req->handle.wait_for_admission(ninfer::capi::make_cancel_view(cancel));
    return NINFER_OK;
    NINFER_CAPI_CATCH(err)
}

NINFER_API int32_t NINFER_CALL ninfer_request_wait(NinferRequest* req,
                                                   const NinferStreamCallbacks* stream_callbacks,
                                                   const NinferCancelToken* cancel,
                                                   NinferGenerationResult** out_result,
                                                   NinferError* err) {
    if (!req || !out_result) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT,
                                "req and out_result must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    *out_result = nullptr;
    NINFER_CAPI_TRY
    auto wrapper = std::make_unique<NinferGenerationResult>();
    if (stream_callbacks) {
        NinferCancelToken local_cancel{};
        ninfer::capi::CapiOutputSink sink(*stream_callbacks, &local_cancel);
        ninfer::CancellationView combined([cancel, &local_cancel]() noexcept {
            return local_cancel.cancelled.load(std::memory_order_acquire) != 0 ||
                   (cancel && cancel->cancelled.load(std::memory_order_acquire) != 0);
        });
        wrapper->result = req->handle.wait(&sink, combined);
    } else {
        wrapper->result = req->handle.wait(nullptr, ninfer::capi::make_cancel_view(cancel));
    }

    wrapper->stats_json = ninfer::capi::serialize_request_stats_json(wrapper->result.stats);
    wrapper->tool_calls_view.reserve(wrapper->result.tool_calls.size());
    for (const auto& tc : wrapper->result.tool_calls) {
        NinferGeneratedToolCallView v{};
        v.name           = ninfer::capi::from_str(tc.name);
        v.arguments_json = ninfer::capi::from_str(tc.arguments_json);
        v.status         = static_cast<uint8_t>(tc.status);
        wrapper->tool_calls_view.push_back(v);
    }
    ninfer::capi::build_logprobs_views(wrapper->result.token_logprobs, wrapper->token_top_bufs,
                                       wrapper->token_cand_bufs, wrapper->token_logprobs_view);
    ninfer::capi::build_logprobs_views(wrapper->result.prompt_logprobs, wrapper->prompt_top_bufs,
                                       wrapper->prompt_cand_bufs, wrapper->prompt_logprobs_view);
    *out_result = wrapper.release();
    return NINFER_OK;
    NINFER_CAPI_CATCH(err)
}

NINFER_API void NINFER_CALL ninfer_request_destroy(NinferRequest* req) { delete req; }

NINFER_API void NINFER_CALL ninfer_generation_result_view(const NinferGenerationResult* result,
                                                          NinferGenerationResultView* out_view) {
    if (!result || !out_view) { return; }
    std::memset(out_view, 0, sizeof(*out_view));
    const auto& r = result->result;
    ninfer::capi::fill_prompt_summary(r.prompt, &out_view->prompt);
    out_view->finish_reason              = static_cast<uint8_t>(r.finish_reason);
    out_view->has_matched_stop_string    = r.matched_stop_string.has_value() ? 1u : 0u;
    out_view->tool_marker_seen           = r.tool_call_parse.marker_seen ? 1u : 0u;
    out_view->tool_fallback_reason       = static_cast<uint8_t>(r.tool_call_parse.fallback_reason);
    out_view->reasoning_tokens           = r.reasoning_tokens;
    out_view->tool_structured_call_count = r.tool_call_parse.structured_call_count;
    out_view->tool_schema_mismatch_args  = r.tool_call_parse.schema_mismatch_arguments;
    out_view->content                    = ninfer::capi::from_str(r.content);
    out_view->reasoning                  = ninfer::capi::from_str(r.reasoning);
    if (r.matched_stop_string) {
        out_view->matched_stop_string = ninfer::capi::from_str(*r.matched_stop_string);
    }
    out_view->generated_token_ids =
        r.generated_token_ids.empty() ? nullptr : r.generated_token_ids.data();
    out_view->generated_token_count = r.generated_token_ids.size();
    out_view->tool_calls =
        result->tool_calls_view.empty() ? nullptr : result->tool_calls_view.data();
    out_view->tool_call_count = result->tool_calls_view.size();
    out_view->token_logprobs =
        result->token_logprobs_view.empty() ? nullptr : result->token_logprobs_view.data();
    out_view->token_logprobs_count = result->token_logprobs_view.size();
    out_view->prompt_logprobs =
        result->prompt_logprobs_view.empty() ? nullptr : result->prompt_logprobs_view.data();
    out_view->prompt_logprobs_count = result->prompt_logprobs_view.size();
    out_view->reasoning_features =
        r.reasoning_features.empty() ? nullptr : r.reasoning_features.data();
    out_view->reasoning_feature_count = r.reasoning_features.size();
    out_view->prompt_hidden_size      = r.prompt_hidden_size;
    out_view->prompt_hidden_rows =
        r.prompt_hidden_rows.empty() ? nullptr : r.prompt_hidden_rows.data();
    out_view->prompt_hidden_row_words = r.prompt_hidden_rows.size();
    out_view->prompt_token_types =
        r.prompt_token_types.empty() ? nullptr : r.prompt_token_types.data();
    out_view->prompt_token_type_count = r.prompt_token_types.size();
    out_view->prompt_token_ids =
        r.prompt_token_ids.empty() ? nullptr : r.prompt_token_ids.data();
    out_view->prompt_token_id_count = r.prompt_token_ids.size();
    out_view->stats_json            = ninfer::capi::from_str(result->stats_json);
}

NINFER_API void NINFER_CALL ninfer_generation_result_destroy(NinferGenerationResult* result) {
    delete result;
}

} // extern "C"
