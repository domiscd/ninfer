#pragma once

#include "ninfer/types.h"

#include <stdexcept>

namespace ninfer::models::qwen4_exp {

// Weight placements that can execute the requested options. Startup measures and offers only
// these, so a placement that does not fit device memory is never replaced by one the request
// excludes: the Engine then reports the memory condition instead of an option error.
struct PlacementOffer {
    bool device_ple = false; // ResidentDevicePle
    bool disk_ple   = false; // Resident and HostExperts
};

[[nodiscard]] inline PlacementOffer offered_placements(const EngineOptions& options,
                                                       bool artifact_supports_device_ple) {
    const auto requested = options.ple_placement;
    if (requested == PlePlacement::Device && !artifact_supports_device_ple)
        throw std::invalid_argument(
            "Device PLE placement requires homogeneous paged NF4 or split-plane U4Z8 PLE shards");
    if (options.speculative.lookup_min_match) {
        if (requested == PlePlacement::Disk)
            throw std::invalid_argument("Qwen4Exp lookup requires Device PLE placement");
        if (!artifact_supports_device_ple)
            throw std::invalid_argument(
                "Qwen4Exp lookup requires an artifact whose PLE shards support Device placement");
        return {.device_ple = true, .disk_ple = false};
    }
    return {.device_ple = requested != PlePlacement::Disk && artifact_supports_device_ple,
            .disk_ple   = requested != PlePlacement::Device};
}

} // namespace ninfer::models::qwen4_exp
