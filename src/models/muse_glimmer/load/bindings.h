#pragma once

#include "models/common/bindings.h"
#include "models/muse_glimmer/config.h"
#include "models/muse_glimmer/weights.h"

namespace ninfer::models::muse_glimmer::loading {

[[nodiscard]] VisionWeights bind_vision(Bindings&, const VisionConfig&);
[[nodiscard]] TextWeights bind_text(Bindings&, const TextConfig&);

} // namespace ninfer::models::muse_glimmer::loading
