#pragma once

#include "models/common/vision/resources.h"
#include "models/muse_glimmer/execution/parameters.h"
#include "models/muse_glimmer/vision/control.h"

namespace ninfer::models::muse_glimmer::vision {

[[nodiscard]] models::vision::Capacity plan_resources(const VisionConfig&,
                                                      const execution::VisionProfile&,
                                                      std::uint32_t maximum_features,
                                                      std::size_t memory_budget);
[[nodiscard]] std::size_t encode(const VisionConfig&, const execution::VisionParameters&,
                                 const EncoderBatch&, Tensor& output, MemorySpan workspace,
                                 MemorySpan staging, CudaExecutionView);

} // namespace ninfer::models::muse_glimmer::vision
