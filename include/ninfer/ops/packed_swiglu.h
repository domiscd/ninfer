#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"

namespace ninfer::ops {

/** BF16 [2F, M] packed by column, gate then up, into disjoint BF16 [F,M].
 * Rounds SiLU(gate) before multiplication. Contiguous, F even. No workspace. */
void packed_swiglu(const Tensor& gate_up, Tensor& out, CudaExecutionView execution);

/** Fused packed SwiGLU + linear projection:
 *   out = Linear(RN_BF16(RN_BF16(SiLU(gate)) * up), weight).
 * On RTX PRO 6000 / Blackwell, fuses SwiGLU directly into NVFP4 A4 activation quantization
 * for calibrated [6656, 19968] AllowA4 projections without touching activated_scratch.
 * Falls back cleanly to ops::packed_swiglu() + ops::linear() for all other shapes/policies. */
void packed_swiglu_linear(const Tensor& gate_up, Tensor& activated_scratch, const Weight& weight,
                          Tensor& out, LinearPolicy policy, MemoryArena& workspace,
                          CudaExecutionView execution);

/** Workspace bytes required by gate_up_swiglu_down_linear for the fused Blackwell path. */
std::size_t gate_up_swiglu_down_workspace_bytes(int tokens, int gate_up_k, int down_k);

/** Fused gate_up + packed SwiGLU + NVFP4 A4 quantize + down projection (zero BF16 intermediate).
 * Currently implemented on RTX PRO 6000 / Blackwell for NVFP4_MUL [39936, 6656] + [6656, 19968]
 * with AllowA4 and tokens > 128; caller falls back to linear + packed_swiglu_linear otherwise. */
void gate_up_swiglu_down_linear(const Tensor& x, const Weight& w_gate_up, const Weight& w_down,
                                Tensor& out, MemoryArena& workspace, CudaExecutionView execution);

} // namespace ninfer::ops
