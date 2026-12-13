#pragma once

#include "core/weight.h"
#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::detail {

// Upstream's shape-route type. The fork keeps its own linear_add plans for the Qwen shapes and
// binds only the upstream RTX 5090 BF16 Inkling2 routes through this interface.
using LinearAddLaunch = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);

LinearAddLaunch select_bf16_linear_add_n1024_k2048(std::int32_t tokens);
LinearAddLaunch select_bf16_linear_add_n1024_k3584(std::int32_t tokens);
LinearAddLaunch select_bf16_linear_add_n2304_k3072(std::int32_t tokens);
LinearAddLaunch select_bf16_linear_add_n2304_k9216(std::int32_t tokens);

} // namespace ninfer::ops::detail
