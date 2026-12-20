#pragma once

#include "runtime/contract/placement.h"

#include <cstdint>
#include <optional>

namespace ninfer::models::muse_glimmer {

struct ContinuationMetadata {
    std::uint32_t main_frontier = 0;
    runtime::PlacementId placement;
};

} // namespace ninfer::models::muse_glimmer
