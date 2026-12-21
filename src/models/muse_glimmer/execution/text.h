#pragma once

#include "models/common/vision/execution.h"
#include "models/muse_glimmer/execution/batch.h"
#include "models/muse_glimmer/execution/parameters.h"
#include "models/muse_glimmer/overlays.h"
#include "models/muse_glimmer/state/context.h"

#include "ninfer/types.h"

#include <span>

namespace ninfer::models::muse_glimmer::execution {

// Optional, only for exclusive prompt readouts. Each requested tap has a
// contiguous BF16 [tokens, hidden] Host window in caller order.
struct HiddenCapture {
    std::span<const std::int32_t> layers;
    HiddenStateTapPoint point = HiddenStateTapPoint::PostLayer;
    std::span<std::uint16_t> rows;
};

struct SubspaceExecution {
    const ops::SubspaceOverlayDeviceSlot* slots = nullptr;
    SubspaceLayerPlan plan{};
};

void forward_text(const Parameters&, MemoryArena&, const StateViews&, const CacheViews&,
                  const BatchView&, const StateUpdate&, Tensor hidden,
                  std::optional<models::vision::EmbeddingView>, Tensor aux, CudaExecutionView,
                  HiddenCapture capture = {}, const SubspaceExecution* subspace = nullptr);

} // namespace ninfer::models::muse_glimmer::execution
