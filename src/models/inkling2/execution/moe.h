#pragma once

#include "models/inkling2/execution/parameters.h"

namespace ninfer::models::inkling2::execution {

// Optional `selected` (fork) receives a copy of the I32 [K,T] routed ids of this visit; it is
// disjoint from every input and output, and the copy is CUDA Graph capturable.
void routed_moe(const Parameters&, const LogicalLayerConfig&, const Tensor& input,
                ops::MoeTokenValidity, Tensor& output, MemoryArena&, CudaExecutionView,
                const Tensor* selected = nullptr);

} // namespace ninfer::models::inkling2::execution
