#pragma once

#include "core/tensor.h"
#include "core/device.h"

namespace ninfer::ops {

/** BF16 [2F, M] packed by column, gate then up, into disjoint BF16 [F,M].
 * Rounds SiLU(gate) before multiplication. Contiguous, F even. No workspace. */
void packed_swiglu(const Tensor& gate_up, Tensor& out, CudaExecutionView execution);

} // namespace ninfer::ops
