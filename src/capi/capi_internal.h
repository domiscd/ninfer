#pragma once

#include "ninfer/capi.h"
#include "ninfer/engine.h"
#include "core/device_memory.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

struct NinferEngine {
    std::unique_ptr<ninfer::Engine> engine;
    std::shared_ptr<ninfer::ExpertRouteObserver> expert_observer;
};

struct NinferPrompt {
    ninfer::PreparedPrompt prompt;
};

struct NinferCancelToken {
    std::atomic<uint32_t> cancelled{0};
};

struct NinferRequest {
    ninfer::GenerationHandle handle;
    NinferObservationCallbacks obs{};
};

struct NinferGenerationResult {
    ninfer::GenerationResult result;
    std::string stats_json;
    std::vector<NinferGeneratedToolCallView> tool_calls_view;
    std::vector<std::vector<NinferTokenLogprob>> token_top_bufs;
    std::vector<std::vector<NinferTokenLogprob>> token_cand_bufs;
    std::vector<NinferTokenLogprobsView> token_logprobs_view;
    std::vector<std::vector<NinferTokenLogprob>> prompt_top_bufs;
    std::vector<std::vector<NinferTokenLogprob>> prompt_cand_bufs;
    std::vector<NinferTokenLogprobsView> prompt_logprobs_view;
};

struct NinferCausalScores {
    ninfer::CausalScores scores;
    uint16_t* caller_hidden_ptr   = nullptr;
    size_t    caller_hidden_words = 0;
};

struct NinferCandidateScores {
    struct BranchStorage {
        int32_t status                = NINFER_OK;
        uint32_t prompt_tokens        = 0;
        uint32_t reused_prompt_tokens = 0;
        uint64_t vision_tokens        = 0;
        std::vector<NinferTokenLogprob> candidates;
        std::vector<NinferTokenLogprob> top;
        std::vector<NinferTokenLogprob> prompt_pos_sampled;
        std::string error_message;
    };
    std::vector<BranchStorage> branches;
};

namespace ninfer::capi {

[[nodiscard]] inline std::string_view to_sv(NinferStrView v) noexcept {
    if (!v.ptr) { return {}; }
    if (v.len == SIZE_MAX) { return std::string_view(v.ptr); }
    return std::string_view(v.ptr, v.len);
}

[[nodiscard]] inline NinferStrView from_str(const std::string& s) noexcept {
    return NinferStrView{s.empty() ? nullptr : s.data(), s.size()};
}

[[nodiscard]] inline std::filesystem::path to_utf8_path(NinferStrView v) {
    const std::string_view sv = to_sv(v);
    if (sv.empty()) { return {}; }
    return std::filesystem::path(
        std::u8string_view(reinterpret_cast<const char8_t*>(sv.data()), sv.size()));
}

[[nodiscard]] inline char* dup_cstr(std::string_view sv) {
    char* out = new char[sv.size() + 1];
    if (!sv.empty()) { std::memcpy(out, sv.data(), sv.size()); }
    out[sv.size()] = '\0';
    return out;
}

inline int32_t alloc_owned_text(std::string_view sv, NinferOwnedBuffer* out_buf,
                                NinferError* err) noexcept;

void set_error(NinferError* err, NinferStatus status, std::string_view message,
               uint32_t http_status = 500, uint32_t req_kind = NINFER_REQ_ERR_NONE,
               uint32_t source = NINFER_ERR_SRC_OUTPUT_CONSTRAINT,
               std::string_view pointer = {}) noexcept;

int32_t translate_current_exception(NinferError* err) noexcept;

[[nodiscard]] inline int32_t alloc_owned_text(std::string_view sv, NinferOwnedBuffer* out_buf,
                                              NinferError* err) noexcept {
    if (!out_buf) {
        set_error(err, NINFER_ERR_INVALID_ARGUMENT, "out_buf must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    out_buf->ptr = nullptr;
    out_buf->len = 0;
    try {
        auto* mem = new uint8_t[sv.size() + 1];
        if (!sv.empty()) { std::memcpy(mem, sv.data(), sv.size()); }
        mem[sv.size()] = 0;
        out_buf->ptr   = mem;
        out_buf->len   = sv.size();
        return NINFER_OK;
    } catch (...) {
        return translate_current_exception(err);
    }
}

[[nodiscard]] inline ninfer::CancellationView make_cancel_view(const NinferCancelToken* tok) {
    if (!tok) { return {}; }
    return ninfer::CancellationView(
        [tok]() noexcept { return tok->cancelled.load(std::memory_order_acquire) != 0; });
}

[[nodiscard]] inline ninfer::PreparationControl
make_prep_control(uint64_t deadline_timeout_ms, const NinferCancelToken* cancel) {
    ninfer::PreparationControl control;
    if (deadline_timeout_ms > 0) {
        control.deadline = std::chrono::steady_clock::now() +
                           std::chrono::milliseconds(deadline_timeout_ms);
    }
    control.cancellation = make_cancel_view(cancel);
    return control;
}

void fill_prompt_summary(const ninfer::PromptSummary& src, NinferPromptSummary* dst) noexcept;
ninfer::PromptInput convert_prompt_input(const NinferPromptInput& in);
ninfer::OutputConstraint convert_constraint(const NinferOutputConstraint& c);
std::string serialize_snapshot_json(const ninfer::EngineSnapshot& snapshot);
std::string serialize_request_stats_json(const ninfer::RequestStats& stats);

} // namespace ninfer::capi

#define NINFER_CAPI_TRY try {
#define NINFER_CAPI_CATCH(err_ptr) \
    } catch (...) { return ninfer::capi::translate_current_exception((err_ptr)); }
