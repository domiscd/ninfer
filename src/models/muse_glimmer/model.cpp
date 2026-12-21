#include "models/muse_glimmer/model.h"

namespace ninfer::models::muse_glimmer {

ModelShard::ModelShard(std::shared_ptr<const ModelDefinition> definition, RankPlan rank,
                       artifact::MaterializedArtifact backing,
                       std::unique_ptr<OverlayRegistry> overlays)
    : definition_(std::move(definition)), rank_(std::move(rank)), backing_(std::move(backing)),
      overlays_(std::move(overlays)) {}

OverlaySlotInfo ModelShard::load_overlay(std::string_view id, const std::string& path,
                                         CudaExecutionView transfer) {
    if (!overlays_) {
        throw OverlayError(OverlayErrorKind::Unsupported,
                           "runtime overlay registry is not initialized");
    }
    return overlays_->load_overlay(id, path, transfer);
}

void ModelShard::unload_overlay(std::string_view id, CudaExecutionView transfer) {
    if (!overlays_) {
        throw OverlayError(OverlayErrorKind::Unsupported,
                           "runtime overlay registry is not initialized");
    }
    overlays_->unload_overlay(id, transfer);
}

std::vector<OverlaySlotInfo> ModelShard::list_overlays() const {
    return overlays_ ? overlays_->list_overlays() : std::vector<OverlaySlotInfo>{};
}

} // namespace ninfer::models::muse_glimmer
