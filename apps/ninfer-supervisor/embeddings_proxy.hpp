#pragma once

#include "playground_proxy.hpp"

#include <atomic>
#include <utility>

namespace ninfer::supervisor {
namespace embeddings {

inline constexpr auto kSidecar = "embeddinggemma-2";

// Only the query, passages and optional output size come from the page. Keep the
// sidecar's public token-ID, encoding and model selection options out of this route.
inline std::optional<std::string> batch(std::string_view bytes) {
    using json = nlohmann::json;
    auto body = json::parse(bytes, nullptr, false);
    if (!body.is_object() || !body.contains("input") ||
        body.size() != (body.contains("dimensions") ? 2u : 1u)) {
        return std::nullopt;
    }
    const auto& input = body["input"];
    if (!input.is_array() || input.size() < 2 || input.size() > 33) { return std::nullopt; }
    for (const auto& item : input) {
        if (!item.is_string() ||
            item.get_ref<const std::string&>().find_first_not_of(" \t\r\n\f\v") == std::string::npos) {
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
    server.Post("/api/embeddings",
                [engine = playground::local_engine(cfg, embeddings::kSidecar), sidecars, &stopping](
                    const httplib::Request& req, httplib::Response& res,
                    const httplib::ContentReader& read) {
        if (!playground::authorize(req, res)) { return; }
        if (req.get_header_value("Content-Type") != "application/json") {
            playground::reject(res, 415, "Send embeddings input as application/json.");
            return;
        }
        std::string bytes;
        if (!playground::read_body(req, res, read, 256u << 10,
                                   "Keep the comparison under 256 KiB.", bytes)) { return; }
        auto batch = embeddings::batch(bytes);
        if (!batch) {
            write_engine_error(res, 400, "invalid_request_error",
                               "Send a query and 1 to 32 passages. Choose native, 512, 256 or 128 dimensions.");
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
