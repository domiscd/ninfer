#pragma once

#include "engine_proxy.hpp"
#include "sidecar_manager.hpp"

#include <httplib.h>

#include <optional>
#include <string>
#include <string_view>

namespace ninfer::supervisor::playground {

// The supervisor reads the sidecar list at startup. Never derive a destination, credentials,
// model or endpoint from the upload or its query string.
inline std::optional<EngineSpec> local_engine(const SupervisorConfig& cfg, std::string_view id) {
    for (const auto& spec : cfg.sidecars) {
        if (spec.id == id && spec.enabled && is_loopback_host(sidecar_connect_host(spec))) {
            return make_sidecar_supervisor_config(cfg, spec).engine;
        }
    }
    return std::nullopt;
}

inline bool ready(const SidecarManager* sidecars, std::string_view id) {
    if (!sidecars) { return false; }
    for (const auto& sc : sidecars->summaries()) {
        if (sc.id == id) {
            return sc.enabled && sc.ready && sc.state == EngineState::Running &&
                   sc.health_status == 200;
        }
    }
    return false;
}

// Bound the bytes as they arrive, including chunked uploads. Leave the API bench's independent
// payload limit alone. An early rejection must close the connection if body bytes remain unread.
inline bool reject(httplib::Response& res, int status, const char* message) {
    res.set_header("Connection", "close");
    write_engine_error(res, status, "invalid_request_error", message);
    return false;
}

inline bool authorize(const httplib::Request& req, httplib::Response& res) {
    res.set_header("Cache-Control", "no-store");
    res.set_header("X-Content-Type-Options", "nosniff");
    if (!is_loopback_peer(req.remote_addr) ||
        !supervisor_control_header_ok(req.get_header_value(std::string(kSupervisorControlHeader)))) {
        return reject(res, 403, "Use a local request with the X-NInfer-Supervisor header.");
    }
    return true;
}

inline bool read_body(const httplib::Request& req, httplib::Response& res,
                      const httplib::ContentReader& read, std::size_t limit,
                      const char* too_large, std::string& bytes) {
    const auto length = req.get_header_value_u64("Content-Length");
    if (length > limit) { return reject(res, 413, too_large); }
    bytes.reserve(length);
    bool overflow = false;
    if (!read([&](const char* data, std::size_t n) {
            overflow = n > limit - bytes.size();
            if (overflow) { return false; }
            bytes.append(data, n);
            return true;
        })) {
        return overflow ? reject(res, 413, too_large) : reject(res, 400, "The upload did not complete.");
    }
    return true;
}

} // namespace ninfer::supervisor::playground
