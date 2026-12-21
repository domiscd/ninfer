#pragma once

#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"

namespace ninfer::ops::detail {

using Nvfp4MulLaunch = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);

struct Nvfp4MulRoute {
    Nvfp4MulLaunch launch;
    bool tensor_core;
};

Nvfp4MulRoute select_nvfp4_mul_route(int rows, int k, int tokens, LinearPolicy policy);
Nvfp4MulRoute select_nvfp4_mul_n8192_k1024(int tokens);
Nvfp4MulRoute select_nvfp4_mul_n1024_k4096(int tokens);
Nvfp4MulRoute select_nvfp4_mul_n4096_k4096(int tokens);
Nvfp4MulRoute select_nvfp4_mul_n20480_k4096(int tokens);
Nvfp4MulRoute select_nvfp4_mul_n4096_k10240(int tokens);

std::size_t nvfp4_mul_linear_workspace_capacity_bytes(int rows, int k, LinearPolicy policy,
                                                      int first, int last);
void nvfp4_mul_dispatch(const Tensor&, const Weight&, Tensor&, LinearPolicy, MemoryArena*,
                        cudaStream_t);
Nvfp4MulRoute select_nvfp4_mul_blackwell(int k, int tokens);
struct Nvfp4A4Workspace;
std::size_t nvfp4_w4a8_workspace_capacity_bytes_host(int tokens, int k);
void nvfp4_mul_w4a8(const Tensor&, const Weight&, Tensor&, MemoryArena&, cudaStream_t);
void nvfp4_mul_a4(const Tensor&, const Weight&, Tensor&, Nvfp4A4Workspace, cudaStream_t);
void nvfp4_mul_packed_swiglu_a4(const Tensor& gate_up, const Weight&, Tensor& out,
                                Nvfp4A4Workspace, cudaStream_t);
void nvfp4_mul_gate_up_swiglu_down_a4(const Tensor& x, const Weight& w_gate_up,
                                      const Weight& w_down, Tensor& out,
                                      Nvfp4A4Workspace gate_up_scratch,
                                      Nvfp4A4Workspace down_scratch, cudaStream_t stream);

} // namespace ninfer::ops::detail
