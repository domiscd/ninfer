#include "capi_internal.h"

#if defined(NINFER_CAPI_HAS_PRODUCT_STATS)
#    include "product/statistics.h"
#endif

#include <nlohmann/json.hpp>

namespace ninfer::capi {
namespace {

uint64_t steady_now_ns() noexcept {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count());
}

nlohmann::json coord_json(const ninfer::ParallelCoordinate& c) {
    return {{"rank", c.rank}, {"size", c.size}};
}

} // namespace

std::string serialize_snapshot_json(const ninfer::EngineSnapshot& snapshot) {
#if defined(NINFER_CAPI_HAS_PRODUCT_STATS)
    return ninfer::product::observation_json(snapshot, steady_now_ns()).dump();
#else
    const auto& r = snapshot.runtime;
    nlohmann::json j = {
        {"status", static_cast<int>(snapshot.status)},
        {"stamp", {{"sequence", snapshot.stamp.sequence}, {"sampled_ns", snapshot.stamp.sampled_ns}}},
        {"runtime",
         {{"prompt_tokens", r.prompt_tokens},
          {"generated_tokens", r.generated_tokens},
          {"computed_prefill_tokens", r.computed_prefill_tokens},
          {"committed_decode_tokens", r.committed_decode_tokens},
          {"decode_rounds", r.decode_rounds},
          {"running_requests", r.running_requests},
          {"waiting_requests", r.waiting_requests},
          {"paused_requests", r.paused_requests},
          {"reused_prompt_tokens", r.reused_prompt_tokens},
          {"speculative_rounds", r.speculative_rounds},
          {"speculative_accepted_tokens", r.speculative_accepted_tokens}}},
    };
    return j.dump();
#endif
}

std::string serialize_request_stats_json(const ninfer::RequestStats& stats) {
    nlohmann::json j = {
        {"engine_request_id", stats.engine_request_id},
        {"reused_prompt_tokens", stats.reused_prompt_tokens},
        {"computed_prefill_tokens", stats.computed_prefill_tokens},
        {"timings",
         {{"prepare_seconds", stats.timings.prepare_seconds},
          {"queue_wait_seconds", stats.engine_timing.queue_wait_seconds},
          {"prefill_seconds", stats.timings.prefill_seconds},
          {"vision_seconds", stats.timings.vision_seconds},
          {"decode_seconds", stats.timings.decode_seconds},
          {"total_seconds", stats.timings.total_seconds}}},
        {"thinking",
         {{"model_thinking_tokens", stats.thinking.model_thinking_tokens},
          {"injected_tokens", stats.thinking.injected_tokens},
          {"applied", stats.thinking.applied}}},
        {"speculative",
         {{"rounds", stats.speculative.rounds},
          {"drafted_tokens", stats.speculative.drafted_tokens},
          {"accepted_tokens", stats.speculative.accepted_tokens},
          {"lookup_rounds", stats.speculative.lookup_rounds},
          {"lookup_drafted_tokens", stats.speculative.lookup_drafted_tokens},
          {"lookup_accepted_tokens", stats.speculative.lookup_accepted_tokens}}},
    };
    return j.dump();
}

} // namespace ninfer::capi

extern "C" {

NINFER_API int32_t NINFER_CALL ninfer_engine_description_json(const NinferEngine* engine,
                                                              NinferOwnedBuffer* out_json,
                                                              NinferError* err) {
    if (!engine || !engine->engine) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT, "engine must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    NINFER_CAPI_TRY
    const auto& d        = engine->engine->description();
    nlohmann::json ranks = nlohmann::json::array();
    for (const auto& r : d.ranks) {
        ranks.push_back({{"rank", r.rank},
                         {"node", r.node},
                         {"device", r.device},
                         {"hardware", r.hardware},
                         {"shared_physical_memory", r.shared_physical_memory},
                         {"tp", ninfer::capi::coord_json(r.tp)},
                         {"ep", ninfer::capi::coord_json(r.ep)},
                         {"dp", ninfer::capi::coord_json(r.dp)},
                         {"pp", ninfer::capi::coord_json(r.pp)},
                         {"adp", ninfer::capi::coord_json(r.adp)}});
    }
    nlohmann::json placements = nlohmann::json::array();
    for (const auto& p : d.placements) {
        placements.push_back({{"id", p.id}, {"attention_ranks", p.attention_ranks}});
    }
    nlohmann::json j = {
        {"architecture", d.architecture},
        {"model_name", d.model_name},
        {"max_context", d.max_context},
        {"native_context", d.native_context},
        {"position_capacity", d.position_capacity},
        {"yarn_factor", d.yarn_factor ? nlohmann::json(*d.yarn_factor) : nlohmann::json(nullptr)},
        {"max_concurrency", d.max_concurrency},
        {"prefill_chunk", d.prefill_chunk},
        {"kv_cache", ninfer::kv_cache_profile_info(d.kv_cache).name},
        {"swa_kv_cache", ninfer::kv_cache_profile_info(d.swa_kv_cache).name},
        {"linear_state_dtype", ninfer::linear_state_dtype_name(d.linear_state_dtype)},
        {"context_token_capacity_estimate", d.context_token_capacity_estimate},
        {"ranks", std::move(ranks)},
        {"placements", std::move(placements)},
    };
    return ninfer::capi::alloc_owned_text(j.dump(), out_json, err);
    NINFER_CAPI_CATCH(err)
}

NINFER_API int32_t NINFER_CALL ninfer_engine_startup_report_json(const NinferEngine* engine,
                                                                 NinferOwnedBuffer* out_json,
                                                                 NinferError* err) {
    if (!engine || !engine->engine) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT, "engine must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    NINFER_CAPI_TRY
    const auto& sr = engine->engine->startup_report();
    nlohmann::json ranks = nlohmann::json::array();
    for (const auto& b : sr.ranks) {
        ranks.push_back({{"limit_bytes", b.limit_bytes},
                         {"runtime_reservation_bytes", b.runtime_reservation_bytes},
                         {"minimum_runtime_reservation_bytes", b.minimum_runtime_reservation_bytes},
                         {"context_capacity_bytes", b.context_capacity_bytes},
                         {"minimum_context_capacity_bytes", b.minimum_context_capacity_bytes},
                         {"context_control_budget_bytes", b.context_control_budget_bytes},
                         {"available_after_weights_bytes", b.available_after_weights_bytes},
                         {"available_after_startup_bytes", b.available_after_startup_bytes},
                         {"headroom_bytes", b.headroom_bytes},
                         {"planned_slack_bytes", b.planned_slack_bytes},
                         {"desktop_reserve_bytes", b.desktop_reserve_bytes},
                         {"requested_concurrency", b.requested_concurrency},
                         {"effective_concurrency", b.effective_concurrency}});
    }
    nlohmann::json j = {
        {"load",
         {{"architecture", sr.load.architecture},
          {"model_name", sr.load.model_name},
          {"weight_formats", sr.load.weight_formats},
          {"load_seconds", sr.load.load_seconds},
          {"upload_seconds", sr.load.upload_seconds},
          {"artifact_bytes_read", sr.load.artifact_bytes_read},
          {"host_to_device_bytes", sr.load.host_to_device_bytes},
          {"native_context", sr.load.native_context},
          {"position_capacity", sr.load.position_capacity}}},
        {"ranks", std::move(ranks)},
    };
    return ninfer::capi::alloc_owned_text(j.dump(), out_json, err);
    NINFER_CAPI_CATCH(err)
}

NINFER_API int32_t NINFER_CALL ninfer_engine_options_json(const NinferEngine* engine,
                                                          NinferOwnedBuffer* out_json,
                                                          NinferError* err) {
    if (!engine || !engine->engine) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT, "engine must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    NINFER_CAPI_TRY
    const auto& o = engine->engine->options();
    nlohmann::json j = {
        {"device", o.device},
        {"max_context", o.max_context},
        {"max_concurrency", o.max_concurrency},
        {"max_pending_requests", o.max_pending_requests},
        {"pending_timeout_ms", o.pending_timeout_ms},
        {"prefill_chunk", o.prefill_chunk},
        {"desktop_reserve_bytes", o.desktop_reserve_bytes},
        {"enable_vision", o.enable_vision},
        {"use_cuda_graph", o.use_cuda_graph},
        {"kv_cache", ninfer::kv_cache_profile_info(o.kv_cache).name},
        {"swa_kv_cache", ninfer::kv_cache_profile_info(o.swa_kv_cache).name},
        {"linear_state_dtype", ninfer::linear_state_dtype_name(o.linear_state_dtype)},
        {"speculative",
         {{"backend", static_cast<int>(o.speculative.backend)},
          {"draft_tokens", o.speculative.draft_tokens},
          {"lookup_min_match", o.speculative.lookup_min_match}}},
    };
    return ninfer::capi::alloc_owned_text(j.dump(), out_json, err);
    NINFER_CAPI_CATCH(err)
}

NINFER_API int32_t NINFER_CALL ninfer_engine_snapshot_json(const NinferEngine* engine,
                                                           uint32_t flags,
                                                           NinferOwnedBuffer* out_json,
                                                           NinferError* err) {
    if (!engine || !engine->engine || !out_json) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT,
                                "engine and out_json must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    out_json->ptr = nullptr;
    out_json->len = 0;
    NINFER_CAPI_TRY
    ninfer::SnapshotOptions opts{};
    opts.include_requests = (flags & NINFER_SNAPSHOT_INCLUDE_REQUESTS) != 0;
    if ((flags & NINFER_SNAPSHOT_NON_BLOCKING) != 0) {
        const auto maybe = engine->engine->try_snapshot(opts);
        if (!maybe) { return NINFER_OK; }
        return ninfer::capi::alloc_owned_text(ninfer::capi::serialize_snapshot_json(*maybe),
                                              out_json, err);
    }
    const auto snap = engine->engine->snapshot(opts);
    return ninfer::capi::alloc_owned_text(ninfer::capi::serialize_snapshot_json(snap), out_json,
                                          err);
    NINFER_CAPI_CATCH(err)
}

NINFER_API int32_t NINFER_CALL ninfer_engine_begin_measurement(NinferEngine* engine,
                                                               uint8_t enable_profiler,
                                                               NinferOwnedBuffer* out_snapshot_json,
                                                               NinferError* err) {
    if (!engine || !engine->engine) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT, "engine must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    NINFER_CAPI_TRY
    const auto snap = engine->engine->begin_measurement({.profile = enable_profiler != 0});
    if (out_snapshot_json) {
        return ninfer::capi::alloc_owned_text(ninfer::capi::serialize_snapshot_json(snap),
                                              out_snapshot_json, err);
    }
    return NINFER_OK;
    NINFER_CAPI_CATCH(err)
}

NINFER_API int32_t NINFER_CALL ninfer_engine_end_measurement(NinferEngine* engine,
                                                             NinferOwnedBuffer* out_snapshot_json,
                                                             NinferError* err) {
    if (!engine || !engine->engine) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT, "engine must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    NINFER_CAPI_TRY
    const auto snap = engine->engine->end_measurement();
    if (out_snapshot_json) {
        return ninfer::capi::alloc_owned_text(ninfer::capi::serialize_snapshot_json(snap),
                                              out_snapshot_json, err);
    }
    return NINFER_OK;
    NINFER_CAPI_CATCH(err)
}

NINFER_API int32_t NINFER_CALL ninfer_engine_reset_measurement_peaks(NinferEngine* engine,
                                                                     NinferError* err) {
    if (!engine || !engine->engine) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT, "engine must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    NINFER_CAPI_TRY
    engine->engine->reset_measurement_peaks();
    return NINFER_OK;
    NINFER_CAPI_CATCH(err)
}

} // extern "C"
