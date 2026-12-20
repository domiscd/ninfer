#pragma once

#include "distributed/topology.h"
#include "models/common/parallel.h"
#include "models/muse_glimmer/definition.h"

namespace ninfer::models::muse_glimmer {

struct RankPlan {
    std::uint32_t rank = 0, size = 1;
    IndexRange vocabulary;
};

struct ParallelPlan {
    distributed::ExecutionTopology topology;
    std::vector<RankPlan> ranks;
};

[[nodiscard]] RankPlan plan_single_rank(const ModelDefinition&);
[[nodiscard]] ParallelPlan plan_parallel(const ModelDefinition&, const DeploymentOptions&);

} // namespace ninfer::models::muse_glimmer
