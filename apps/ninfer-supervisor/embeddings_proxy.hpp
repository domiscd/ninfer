#pragma once

#include "playground_proxy.hpp"

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::supervisor {
namespace embeddings {

inline constexpr auto kSidecar = "embeddinggemma-2";
inline constexpr std::size_t kMaxRequestBytes = 48u << 20;
inline constexpr std::size_t kMaxPartsPerItem = 8u;

inline bool has_non_whitespace(std::string_view s) {
    return s.find_first_not_of(" \t\r\n\f\v") != std::string_view::npos;
}

inline bool starts_with_ci(std::string_view s, std::string_view prefix) {
    if (s.size() < prefix.size()) { return false; }
    for (std::size_t i = 0; i < prefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

inline bool is_allowed_audio_format(std::string_view raw) {
    if (raw.empty() || raw.size() > 16u) { return false; }
    std::string fmt;
    fmt.reserve(raw.size());
    for (const char c : raw) {
        fmt.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return fmt == "wav" || fmt == "wave" || fmt == "x-wav" || fmt == "mp3" || fmt == "mpeg" ||
           fmt == "ogg" || fmt == "flac" || fmt == "x-flac" || fmt == "m4a" || fmt == "x-m4a" ||
           fmt == "mp4" || fmt == "opus" || fmt == "webm" || fmt == "aac" || fmt == "aiff" ||
           fmt == "aif" || fmt == "x-aiff";
}

inline bool valid_raw_base64(std::string_view s) {
    if (s.empty()) { return false; }
    for (const char c : s) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (!std::isalnum(uc) && c != '+' && c != '/' && c != '=' && c != '-' && c != '_') {
            return false;
        }
    }
    return true;
}

// Strictly accept inline base64 data URIs of the expected MIME family so the browser playground
// can never trigger SSRF or local file reads through the supervisor proxy.
inline bool valid_data_uri(std::string_view uri, std::string_view mime_prefix) {
    if (!uri.starts_with("data:")) { return false; }
    const std::size_t comma = uri.find(',');
    if (comma == std::string_view::npos || comma + 1u >= uri.size()) { return false; }
    const std::string_view meta = uri.substr(5u, comma - 5u);
    if (!meta.starts_with(mime_prefix)) { return false; }
    if (!meta.ends_with(";base64")) { return false; }
    const std::string_view mime = meta.substr(0, meta.size() - 7u);
    if (mime.size() <= mime_prefix.size() || mime.size() > 64u) { return false; }
    for (const char c : mime.substr(mime_prefix.size())) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (!std::isalnum(uc) && c != '-' && c != '+' && c != '.' && c != '_') { return false; }
    }
    return true;
}

inline bool valid_content_parts(const nlohmann::json& arr) {
    if (!arr.is_array() || arr.empty() || arr.size() > kMaxPartsPerItem) { return false; }
    bool has_meaningful = false;
    for (const auto& part : arr) {
        if (!part.is_object() || !part.contains("type") || !part["type"].is_string()) {
            return false;
        }
        const auto& type = part["type"].get_ref<const std::string&>();
        if (type == "text") {
            if (part.size() != 2u || !part.contains("text") || !part["text"].is_string()) {
                return false;
            }
            if (has_non_whitespace(part["text"].get_ref<const std::string&>())) {
                has_meaningful = true;
            }
        } else if (type == "image_url") {
            if (part.size() != 2u || !part.contains("image_url") || !part["image_url"].is_object()) {
                return false;
            }
            const auto& img = part["image_url"];
            std::size_t expected = 1u;
            if (!img.contains("url") || !img["url"].is_string() ||
                !valid_data_uri(img["url"].get_ref<const std::string&>(), "image/")) {
                return false;
            }
            if (img.contains("max_soft_tokens")) {
                const auto& mst = img["max_soft_tokens"];
                if (!mst.is_number_unsigned() || mst < 70u || mst > 1120u) { return false; }
                ++expected;
            }
            if (img.size() != expected) { return false; }
            has_meaningful = true;
        } else if (type == "video_url") {
            if (part.size() != 2u || !part.contains("video_url") || !part["video_url"].is_object()) {
                return false;
            }
            const auto& vid = part["video_url"];
            std::size_t expected = 1u;
            if (!vid.contains("url") || !vid["url"].is_string() ||
                !valid_data_uri(vid["url"].get_ref<const std::string&>(), "video/")) {
                return false;
            }
            if (vid.contains("max_soft_tokens")) {
                const auto& mst = vid["max_soft_tokens"];
                if (!mst.is_number_unsigned() || mst < 70u || mst > 1120u) { return false; }
                ++expected;
            }
            if (vid.contains("fps")) {
                const auto& fps = vid["fps"];
                if (!fps.is_number()) { return false; }
                const double v = fps.get<double>();
                if (!std::isfinite(v) || !(v > 0.0) || v > 120.0) { return false; }
                ++expected;
            }
            if (vid.contains("max_frames")) {
                const auto& mf = vid["max_frames"];
                if (!mf.is_number_unsigned() || mf < 1u || mf > 256u) { return false; }
                ++expected;
            }
            if (vid.size() != expected) { return false; }
            has_meaningful = true;
        } else if (type == "audio_url") {
            if (part.size() != 2u || !part.contains("audio_url") || !part["audio_url"].is_object()) {
                return false;
            }
            const auto& aud = part["audio_url"];
            if (aud.size() != 1u || !aud.contains("url") || !aud["url"].is_string() ||
                !valid_data_uri(aud["url"].get_ref<const std::string&>(), "audio/")) {
                return false;
            }
            has_meaningful = true;
        } else if (type == "input_audio") {
            if (part.size() != 2u || !part.contains("input_audio") ||
                !part["input_audio"].is_object()) {
                return false;
            }
            const auto& aud = part["input_audio"];
            if (!aud.contains("data") || !aud["data"].is_string()) {
                return false;
            }
            const auto& data = aud["data"].get_ref<const std::string&>();
            if (starts_with_ci(data, "data:")) {
                if (!valid_data_uri(data, "audio/")) { return false; }
            } else if (!valid_raw_base64(data)) {
                return false;
            }
            std::size_t expected = 1u;
            if (aud.contains("format")) {
                if (!aud["format"].is_string()) { return false; }
                const auto& fmt = aud["format"].get_ref<const std::string&>();
                if (!is_allowed_audio_format(fmt)) { return false; }
                ++expected;
            }
            if (aud.size() != expected) { return false; }
            has_meaningful = true;
        } else {
            return false;
        }
    }
    return has_meaningful;
}

// Only the query, passages (text or inline-data multimodal content parts) and optional output size
// come from the page. Keep token-ID, encoding, remote/file URI, and model selection options out.
inline std::optional<std::string> batch(std::string_view bytes) {
    using json = nlohmann::json;
    auto body = json::parse(bytes, nullptr, false);
    if (!body.is_object() || !body.contains("input") ||
        body.size() != (body.contains("dimensions") ? 2u : 1u)) {
        return std::nullopt;
    }
    const auto& input = body["input"];
    if (!input.is_array() || input.size() < 2u || input.size() > 33u) { return std::nullopt; }
    for (const auto& item : input) {
        if (item.is_string()) {
            if (!has_non_whitespace(item.get_ref<const std::string&>())) { return std::nullopt; }
        } else if (item.is_array()) {
            if (!valid_content_parts(item)) { return std::nullopt; }
        } else {
            return std::nullopt;
        }
    }
    if (body.contains("dimensions")) {
        const auto& dim = body["dimensions"];
        if (!dim.is_number_unsigned() || (dim != 512 && dim != 256 && dim != 128)) {
            return std::nullopt;
        }
    }
    body["model"] = kSidecar;
    body["encoding_format"] = "float";
    return body.dump();
}

} // namespace embeddings

inline void add_embeddings_route(httplib::Server& server, const SupervisorConfig& cfg,
                                 const SidecarManager* sidecars, const std::atomic<bool>& stopping) {
    const auto local_embed = playground::local_engine(cfg, embeddings::kSidecar);

    server.Get("/api/embeddings/props",
               [engine = local_embed, sidecars, &stopping](const httplib::Request& req,
                                                           httplib::Response& res) {
        if (!playground::authorize(req, res)) { return; }
        if (!engine || !playground::ready(sidecars, embeddings::kSidecar)) {
            write_engine_error(res, 503, "server_error",
                               "The local EmbeddingGemma sidecar is unavailable. Check Monitor → Sidecars.");
            return;
        }
        httplib::Request upstream;
        upstream.method               = "GET";
        upstream.is_connection_closed = req.is_connection_closed;
        upstream.set_header("Accept", "application/json");
        forward_to_engine(upstream, res, *engine, stopping, "/props");
    });

    server.Post("/api/embeddings",
                [engine = local_embed, sidecars, &stopping](
                    const httplib::Request& req, httplib::Response& res,
                    const httplib::ContentReader& read) {
        if (!playground::authorize(req, res)) { return; }
        if (req.get_header_value("Content-Type") != "application/json") {
            playground::reject(res, 415, "Send embeddings input as application/json.");
            return;
        }
        std::string bytes;
        if (!playground::read_body(req, res, read, embeddings::kMaxRequestBytes,
                                   "Keep the multimodal comparison under 48 MiB.", bytes)) { return; }
        auto batch = embeddings::batch(bytes);
        if (!batch) {
            write_engine_error(res, 400, "invalid_request_error",
                               "Send a query and 1 to 32 passages (text or inline media). Choose native, 512, 256 or 128 dimensions.");
            return;
        }
        if (!engine || !playground::ready(sidecars, embeddings::kSidecar)) {
            write_engine_error(res, 503, "server_error",
                               "The local EmbeddingGemma sidecar is unavailable. Check Monitor → Sidecars.");
            return;
        }
        httplib::Request upstream;
        upstream.method = "POST";
        upstream.is_connection_closed = req.is_connection_closed;
        upstream.set_header("Content-Type", "application/json");
        upstream.set_header("Accept", "application/json");
        upstream.body = std::move(*batch);
        forward_to_engine(upstream, res, *engine, stopping, "/v1/embeddings");
    });
}

} // namespace ninfer::supervisor
