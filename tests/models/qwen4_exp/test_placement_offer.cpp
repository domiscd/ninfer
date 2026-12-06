#include "models/qwen4_exp/placement_offer.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace ninfer;
using models::qwen4_exp::offered_placements;

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

EngineOptions request(PlePlacement placement, std::uint32_t lookup) {
    EngineOptions o;
    o.ple_placement = placement;
    if (lookup) {
        o.speculative.backend          = SpeculativeBackend::Mtp;
        o.speculative.draft_tokens     = 7;
        o.speculative.lookup_min_match = lookup;
    }
    return o;
}

bool rejects(PlePlacement placement, std::uint32_t lookup, bool device_capable,
             std::string_view reason) {
    try {
        (void)offered_placements(request(placement, lookup), device_capable);
    } catch (const std::invalid_argument& error) {
        return std::string_view(error.what()).find(reason) != std::string_view::npos;
    }
    return false;
}

void qualify() {
    // Without lookup, Auto keeps every placement the artifact supports as a memory fallback.
    auto offer = offered_placements(request(PlePlacement::Auto, 0), true);
    require(offer.device_ple && offer.disk_ple, "Auto offers Device then Disk PLE");
    offer = offered_placements(request(PlePlacement::Auto, 0), false);
    require(!offer.device_ple && offer.disk_ple, "Auto without device-capable shards is Disk");
    offer = offered_placements(request(PlePlacement::Disk, 0), true);
    require(!offer.device_ple && offer.disk_ple, "explicit Disk offers Disk only");
    offer = offered_placements(request(PlePlacement::Device, 0), true);
    require(offer.device_ple && !offer.disk_ple, "explicit Device offers Device only");
    require(rejects(PlePlacement::Device, 0, false, "Device PLE placement requires"),
            "explicit Device needs device-capable shards");

    // Lookup executes only with Device PLE. A Disk placement must not be a memory fallback for
    // it: when Device PLE does not fit, startup has to end on the memory budget.
    offer = offered_placements(request(PlePlacement::Auto, 8), true);
    require(offer.device_ple && !offer.disk_ple, "lookup under Auto offers Device PLE only");
    offer = offered_placements(request(PlePlacement::Device, 8), true);
    require(offer.device_ple && !offer.disk_ple, "lookup under Device offers Device PLE only");
    require(rejects(PlePlacement::Disk, 8, true, "lookup requires Device PLE placement"),
            "lookup contradicts explicit Disk placement");
    require(rejects(PlePlacement::Auto, 8, false, "lookup requires an artifact"),
            "lookup needs device-capable shards");
}
} // namespace

int main() {
    try {
        qualify();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
