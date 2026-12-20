#include "models/muse_glimmer/model.h"

namespace ninfer::models::muse_glimmer {

ModelShard::ModelShard(std::shared_ptr<const ModelDefinition> definition, RankPlan rank,
                       artifact::MaterializedArtifact backing)
    : definition_(std::move(definition)), rank_(std::move(rank)), backing_(std::move(backing)) {}

} // namespace ninfer::models::muse_glimmer
