#include "ops/moe/topk_softmax_swiglu_moe/dispatch.h"

namespace ninfer::ops::detail::moe_complete {
namespace {
Plan select_plan(int tokens, int, ExpertSubsetKind) {
    Plan plan;
    plan.implementation = kernel::ExpertImplementation::BlockScaled;
    const int columns   = tokens <= 16 ? 8 : tokens <= 128 ? 32 : 64;
    plan.block_scaled   = {.format                = QType::NVFP4,
                           .hidden                = 2048,
                           .intermediate          = 512,
                           .experts               = 256,
                           .top_k                 = 8,
                           .gate_columns          = tokens >= 3584 ? 128 : columns,
                           .down_columns          = columns,
                           .vector                = tokens <= 48,
                           .atomic_output         = false,
                           .single_block_grouping = tokens <= 64,
                           .shared_algorithm      = tokens <= 48
                                                        ? kernel::block_scaled::SharedAlgorithm::Vector
                                                        : kernel::block_scaled::SharedAlgorithm::Mma,
                           .queued_ctas_per_sm    = 6};
    return plan;
}
} // namespace

// Tuning is inherited from the H2560 policy and has not been measured on hardware.
const ShapePolicy& nvfp4_h2048_i512_e256_k8() {
    static constexpr int boundaries[]{2, 17, 49, 65, 128, 129, 3584};
    static const ShapePolicy policy{.select = select_plan, .allocation_boundaries = boundaries};
    return policy;
}
} // namespace ninfer::ops::detail::moe_complete
