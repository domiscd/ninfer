#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <string>
#include <string_view>

namespace ninfer::supervisor {

// Point-in-time counters/gauges scraped from a sidecar's Prometheus /metrics endpoint.
// Pure value type so parsing and rate tracking can be unit-tested without sockets or GPUs.
struct SidecarMetricsSnapshot {
    bool valid = false;
    std::string model_id;
    double server_start_time_s            = 0.0;
    std::uint64_t max_concurrency         = 0;
    double duration_seconds              = 0;
    std::uint64_t duration_count          = 0;
    double ttft_seconds                  = 0;
    std::uint64_t ttft_count              = 0;
    std::uint64_t max_context_tokens      = 0;
    std::uint64_t requests_submitted      = 0;
    std::uint64_t requests_completed      = 0;
    std::uint64_t requests_failed         = 0;
    std::uint64_t requests_cancelled      = 0;
    std::uint64_t requests_running        = 0;
    std::uint64_t requests_waiting        = 0;
    std::uint64_t prompt_tokens_total     = 0;
    std::uint64_t generation_tokens_total = 0;
    std::uint64_t compute_units_graph     = 0;
    std::uint64_t compute_units_eager     = 0;
    std::uint64_t device_bytes            = 0;
    std::uint64_t weights_bytes           = 0;
    std::uint64_t workspace_bytes         = 0;
};

namespace detail {

inline std::string_view trim_prom(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' ||
                          s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' ||
                          s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return s;
}

// Extracts an unescaped label value from a Prometheus `{k="v",...}` label slice.
inline std::string_view extract_prom_label(std::string_view labels, std::string_view key) {
    std::size_t i = 0;
    while (i < labels.size()) {
        while (i < labels.size() && (labels[i] == ',' || labels[i] == ' ' || labels[i] == '\t')) {
            ++i;
        }
        const std::size_t key_start = i;
        while (i < labels.size() && labels[i] != '=' && labels[i] != ',') { ++i; }
        if (i >= labels.size() || labels[i] != '=') { break; }
        const std::string_view found_key = trim_prom(labels.substr(key_start, i - key_start));
        ++i; // '='
        while (i < labels.size() && (labels[i] == ' ' || labels[i] == '\t')) { ++i; }
        if (i >= labels.size() || labels[i] != '"') { break; }
        ++i; // opening '"'
        const std::size_t val_start = i;
        while (i < labels.size() && labels[i] != '"') {
            if (labels[i] == '\\' && i + 1 < labels.size()) { i += 2; continue; }
            ++i;
        }
        const std::string_view val = labels.substr(val_start, i - val_start);
        if (i < labels.size() && labels[i] == '"') { ++i; }
        if (found_key == key) { return val; }
    }
    return {};
}

inline bool parse_prom_double(std::string_view text, double& out) {
    text = trim_prom(text);
    if (text.empty()) { return false; }
    // Take only the value token before any optional timestamp.
    const std::size_t sp = text.find_first_of(" \t");
    const std::string buf(sp == std::string_view::npos ? text : text.substr(0, sp));
    char* end = nullptr;
    const double v = std::strtod(buf.c_str(), &end);
    if (end != buf.c_str() + buf.size() || !std::isfinite(v) || v < 0.0) { return false; }
    out = v;
    return true;
}

inline std::uint64_t to_u64_clamped(double v) {
    if (!std::isfinite(v) || v <= 0.0) { return 0; }
    if (v >= 18446744073709551615.0) { return ~std::uint64_t{0}; }
    return static_cast<std::uint64_t>(v);
}

} // namespace detail

// Parses the subset of NInfer Prometheus text exposition needed for sidecar telemetry.
[[nodiscard]] inline SidecarMetricsSnapshot parse_sidecar_metrics(std::string_view text) {
    SidecarMetricsSnapshot snap;
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t nl = text.find('\n', pos);
        if (nl == std::string_view::npos) { nl = text.size(); }
        const std::string_view line = detail::trim_prom(text.substr(pos, nl - pos));
        pos = nl + 1;
        if (line.empty() || line.front() == '#') { continue; }

        std::string_view name;
        std::string_view labels;
        std::string_view rest;
        const std::size_t brace = line.find('{');
        const std::size_t space = line.find_first_of(" \t");
        if (brace != std::string_view::npos && (space == std::string_view::npos || brace < space)) {
            name = line.substr(0, brace);
            // Find matching '}' outside quoted strings.
            std::size_t close = brace + 1;
            bool in_quote     = false;
            while (close < line.size()) {
                if (line[close] == '\\' && in_quote && close + 1 < line.size()) {
                    close += 2;
                    continue;
                }
                if (line[close] == '"') { in_quote = !in_quote; }
                else if (line[close] == '}' && !in_quote) { break; }
                ++close;
            }
            if (close >= line.size() || line[close] != '}') { continue; }
            labels = line.substr(brace + 1, close - brace - 1);
            rest   = line.substr(close + 1);
        } else if (space != std::string_view::npos) {
            name = line.substr(0, space);
            rest = line.substr(space + 1);
        } else {
            continue;
        }

        double val = 0.0;
        if (!detail::parse_prom_double(rest, val)) { continue; }

        if (name == "ninfer_engine_ready") {
            snap.valid = true;
        } else if (name == "ninfer_server_start_time_seconds") {
            snap.server_start_time_s = val;
            snap.valid               = true;
        } else if (name == "ninfer_model_info") {
            const auto model = detail::extract_prom_label(labels, "model_name");
            if (!model.empty()) { snap.model_id = std::string(model); }
            snap.valid = true;
        } else if (name == "ninfer_max_concurrency") {
            snap.max_concurrency = detail::to_u64_clamped(val);
        } else if (name == "ninfer_request_duration_seconds_sum") {
            snap.duration_seconds = val;
        } else if (name == "ninfer_request_duration_seconds_count") {
            snap.duration_count = detail::to_u64_clamped(val);
        } else if (name == "ninfer_time_to_first_token_seconds_sum") {
            snap.ttft_seconds = val;
        } else if (name == "ninfer_time_to_first_token_seconds_count") {
            snap.ttft_count = detail::to_u64_clamped(val);
        } else if (name == "ninfer_max_context_tokens") {
            snap.max_context_tokens = detail::to_u64_clamped(val);
            snap.valid              = true;
        } else if (name == "ninfer_prompt_tokens_total") {
            snap.prompt_tokens_total = detail::to_u64_clamped(val);
            snap.valid               = true;
        } else if (name == "ninfer_generation_tokens_total") {
            snap.generation_tokens_total = detail::to_u64_clamped(val);
            snap.valid                   = true;
        } else if (name == "ninfer_requests_running") {
            snap.requests_running = detail::to_u64_clamped(val);
            snap.valid            = true;
        } else if (name == "ninfer_requests_waiting") {
            snap.requests_waiting = detail::to_u64_clamped(val);
            snap.valid            = true;
        } else if (name == "ninfer_engine_requests_total") {
            const auto outcome = detail::extract_prom_label(labels, "outcome");
            const auto count   = detail::to_u64_clamped(val);
            if (outcome == "submitted") { snap.requests_submitted = count; }
            else if (outcome == "completed") { snap.requests_completed = count; }
            else if (outcome == "failed") { snap.requests_failed = count; }
            else if (outcome == "cancelled") { snap.requests_cancelled = count; }
            snap.valid = true;
        } else if (name == "ninfer_rank_compute_units_total") {
            const auto path  = detail::extract_prom_label(labels, "path");
            const auto count = detail::to_u64_clamped(val);
            if (path == "graph") { snap.compute_units_graph += count; }
            else if (path == "eager") { snap.compute_units_eager += count; }
            snap.valid = true;
        } else if (name == "ninfer_memory_allocation_bytes") {
            const auto loc = detail::extract_prom_label(labels, "location");
            const auto res = detail::extract_prom_label(labels, "resource");
            if (loc == "device") {
                const auto bytes = detail::to_u64_clamped(val);
                snap.device_bytes += bytes;
                if (res == "weights") { snap.weights_bytes += bytes; }
                else if (res == "workspace") { snap.workspace_bytes += bytes; }
            }
            snap.valid = true;
        }
    }
    return snap;
}

struct SidecarRateSample {
    std::int64_t t_ms   = 0;
    double tok_s        = 0.0;
    double req_s        = 0.0;
    double prompt_tok_s = 0.0;
    double gen_tok_s    = 0.0;
};

// Tracks live rates and a bounded rolling burst history (matching the Monitor's 11-minute
// live chart window) from periodic /metrics scrapes of a sidecar process.
class SidecarStatsTracker {
public:
    static constexpr std::int64_t kWindowMs = 11LL * 60LL * 1000LL; // 11 minutes
    static constexpr std::size_t kMaxPoints = 660;

    void observe(std::int64_t now_ms, const SidecarMetricsSnapshot& snap) {
        if (!snap.valid) {
            note_unreachable(now_ms);
            return;
        }
        prune(now_ms);

        const bool restarted =
            has_prev_ &&
            ((snap.server_start_time_s > 0.0 && prev_.server_start_time_s > 0.0 &&
              snap.server_start_time_s != prev_.server_start_time_s) ||
             snap.model_id != prev_.model_id || now_ms < prev_t_ms_ ||
             snap.prompt_tokens_total < prev_.prompt_tokens_total ||
             snap.generation_tokens_total < prev_.generation_tokens_total ||
             snap.requests_completed < prev_.requests_completed);

        if (restarted) {
            series_.clear();
            window_s_ = 1.0;
        }
        double cur_prompt_s = 0.0;
        double cur_gen_s    = 0.0;
        double cur_req_s    = 0.0;

        if (available_ && has_prev_ && !restarted && now_ms > prev_t_ms_) {
            const double dt_s = static_cast<double>(now_ms - prev_t_ms_) / 1000.0;
            if (dt_s >= 0.1) {
                const std::uint64_t dp = snap.prompt_tokens_total - prev_.prompt_tokens_total;
                const std::uint64_t dg =
                    snap.generation_tokens_total - prev_.generation_tokens_total;
                const std::uint64_t dr = snap.requests_completed - prev_.requests_completed;
                cur_prompt_s           = static_cast<double>(dp) / dt_s;
                cur_gen_s              = static_cast<double>(dg) / dt_s;
                cur_req_s              = static_cast<double>(dr) / dt_s;
                window_s_              = dt_s;
                const double cur_tok_s = cur_prompt_s + cur_gen_s;
                if (cur_tok_s > 0.0 || cur_req_s > 0.0) {
                    series_.push_back(SidecarRateSample{
                        .t_ms         = now_ms,
                        .tok_s        = cur_tok_s,
                        .req_s        = cur_req_s,
                        .prompt_tok_s = cur_prompt_s,
                        .gen_tok_s    = cur_gen_s,
                    });
                    while (series_.size() > kMaxPoints) { series_.pop_front(); }
                }
            }
        }

        available_    = true;
        has_prev_     = true;
        prev_         = snap;
        prev_t_ms_    = now_ms;
        prompt_tok_s_ = cur_prompt_s;
        gen_tok_s_    = cur_gen_s;
        tok_s_        = cur_prompt_s + cur_gen_s;
        req_s_        = cur_req_s;
        recompute_peaks();
    }

    void note_unreachable(std::int64_t now_ms) {
        prune(now_ms);
        available_             = false;
        tok_s_                 = 0.0;
        prompt_tok_s_          = 0.0;
        gen_tok_s_             = 0.0;
        req_s_                 = 0.0;
        prev_.requests_running = 0;
        prev_.requests_waiting = 0;
        recompute_peaks();
    }

    [[nodiscard]] nlohmann::json to_json(std::int64_t now_ms) const {
        const std::int64_t cutoff = now_ms > kWindowMs ? now_ms - kWindowMs : 0;
        nlohmann::json t_ms       = nlohmann::json::array();
        nlohmann::json tok_s      = nlohmann::json::array();
        nlohmann::json req_s      = nlohmann::json::array();
        nlohmann::json input_s = nlohmann::json::array();
        nlohmann::json output_s = nlohmann::json::array();
        double peak_tok           = 0.0;
        double peak_req           = 0.0;
        for (const auto& p : series_) {
            if (p.t_ms < cutoff) { continue; }
            t_ms.push_back(p.t_ms);
            tok_s.push_back(p.tok_s);
            req_s.push_back(p.req_s);
            input_s.push_back(p.prompt_tok_s);
            output_s.push_back(p.gen_tok_s);
            if (p.tok_s > peak_tok) { peak_tok = p.tok_s; }
            if (p.req_s > peak_req) { peak_req = p.req_s; }
        }
        return {
            {"available", available_},
            {"model_id", prev_.model_id},
            {"max_concurrency", prev_.max_concurrency},
            {"mean_latency_ms", prev_.duration_count
                ? nlohmann::json(1000.0 * prev_.duration_seconds / prev_.duration_count)
                : nlohmann::json(nullptr)},
            {"mean_ttft_ms", prev_.ttft_count
                ? nlohmann::json(1000.0 * prev_.ttft_seconds / prev_.ttft_count)
                : nlohmann::json(nullptr)},
            {"max_context_tokens", prev_.max_context_tokens},
            {"device_bytes", prev_.device_bytes},
            {"weights_bytes", prev_.weights_bytes},
            {"workspace_bytes", prev_.workspace_bytes},
            {"requests_submitted", prev_.requests_submitted},
            {"requests_completed", prev_.requests_completed},
            {"requests_failed", prev_.requests_failed},
            {"requests_cancelled", prev_.requests_cancelled},
            {"requests_running", prev_.requests_running},
            {"requests_waiting", prev_.requests_waiting},
            {"prompt_tokens_total", prev_.prompt_tokens_total},
            {"generation_tokens_total", prev_.generation_tokens_total},
            {"compute_units_graph", prev_.compute_units_graph},
            {"compute_units_eager", prev_.compute_units_eager},
            {"tok_s", tok_s_},
            {"prompt_tok_s", prompt_tok_s_},
            {"gen_tok_s", gen_tok_s_},
            {"req_s", req_s_},
            {"window_s", window_s_},
            {"peak_tok_s", peak_tok},
            {"peak_req_s", peak_req},
            {"series",
             {
                 {"t_ms", std::move(t_ms)},
                 {"tok_s", std::move(tok_s)},
                 {"req_s", std::move(req_s)},
                 {"prompt_tok_s", std::move(input_s)},
                 {"gen_tok_s", std::move(output_s)},
             }},
        };
    }

    [[nodiscard]] bool available() const noexcept { return available_; }
    [[nodiscard]] double tok_s() const noexcept { return tok_s_; }
    [[nodiscard]] double req_s() const noexcept { return req_s_; }
    [[nodiscard]] double peak_tok_s() const noexcept { return peak_tok_s_; }
    [[nodiscard]] std::size_t series_size() const noexcept { return series_.size(); }

private:
    void prune(std::int64_t now_ms) {
        const std::int64_t cutoff = now_ms > kWindowMs ? now_ms - kWindowMs : 0;
        while (!series_.empty() && series_.front().t_ms < cutoff) { series_.pop_front(); }
    }

    void recompute_peaks() {
        peak_tok_s_ = 0.0;
        peak_req_s_ = 0.0;
        for (const auto& p : series_) {
            if (p.tok_s > peak_tok_s_) { peak_tok_s_ = p.tok_s; }
            if (p.req_s > peak_req_s_) { peak_req_s_ = p.req_s; }
        }
    }

    bool available_        = false;
    bool has_prev_         = false;
    std::int64_t prev_t_ms_ = 0;
    SidecarMetricsSnapshot prev_;
    double tok_s_          = 0.0;
    double prompt_tok_s_   = 0.0;
    double gen_tok_s_      = 0.0;
    double req_s_          = 0.0;
    double window_s_       = 1.0;
    double peak_tok_s_     = 0.0;
    double peak_req_s_     = 0.0;
    std::deque<SidecarRateSample> series_;
};

} // namespace ninfer::supervisor
