#pragma once

#include "core/device.h"
#include "core/tensor.h"

#include <cstdint>

namespace ninfer::ops {

/**
 * Gemma4AudioSubSampleConvProjectionLayer:
 *   Conv2d(3x3, stride=(2,2), pad=(1,1), bias=False) -> BF16
 *   -> Channel-axis LayerNorm(C_out, eps, elementwise_affine=True, bias=False) -> BF16
 *   -> ReLU
 * across M ragged audio clips packed along time.
 *
 * Operands:
 *   - x:          contiguous Device BF16 [C_in, F_in, T_in_total]
 *   - weight:     contiguous Device BF16 [3, 3, C_in, C_out] (row-major [C_out, C_in, KH=3, KW=3])
 *   - norm_weight: contiguous Device BF16 [C_out] (1 <= C_out <= 256)
 *   - clip_descs: contiguous Device I32 [4, M], column m = {in_t_off, in_t_len, out_t_off, out_t_len}
 *                 sorted ascending by out_t_off, with out_t_len == (in_t_len + 1) / 2
 *   - eps:        positive finite float (1e-6 for gemma4_audio)
 *   - out:        contiguous Device BF16 [C_out, F_out, T_out_total], F_out == (F_in + 1) / 2
 *
 * `out` must not overlap inputs. No workspace or persistent state.
 */
void audio_sscp_conv2d_layernorm_relu(const Tensor& x, const Tensor& weight,
                                      const Tensor& norm_weight, const Tensor& clip_descs,
                                      float eps, Tensor& out, CudaExecutionView execution);

/**
 * Elementwise BF16 clamp: out[i] = RN_BF16(min(max(FP32(x[i]), lo), hi)).
 * `out` may exactly alias `x` or be disjoint. lo <= hi, both finite.
 */
void audio_clamp_bf16(const Tensor& x, float lo, float hi, Tensor& out,
                      CudaExecutionView execution);

/**
 * Elementwise BF16 SiLU: out[i] = RN_BF16(v / (1 + exp(-v))) where v = FP32(x[i]).
 * `out` may exactly alias `x` or be disjoint.
 */
void audio_silu_bf16(const Tensor& x, Tensor& out, CudaExecutionView execution);

/**
 * Split packed QKV BF16 [3*H*D, T] into contiguous Q, K, V BF16 [D, H, T] with per-slice
 * ClippableLinear output clamping:
 *   q[d, h, t] = clamp(qkv[h*D + d, t], q_lo, q_hi)
 *   k[d, h, t] = clamp(qkv[H*D + h*D + d, t], k_lo, k_hi)
 *   v[d, h, t] = clamp(qkv[2*H*D + h*D + d, t], v_lo, v_hi)
 *
 * Outputs must be pairwise disjoint and disjoint from `qkv`.
 */
void audio_qkv_clamp_split(const Tensor& qkv, float q_lo, float q_hi, float k_lo, float k_hi,
                           float v_lo, float v_hi, Tensor& q, Tensor& k, Tensor& v,
                           CudaExecutionView execution);

/**
 * Gemma4AudioAttention causal local sliding-window self-attention with relative position bias
 * and logit softcap across packed ragged audio clips:
 *   q_scale = 1 / (sqrt(D) * ln(2))
 *   k_scale = ln(1 + e) / ln(2)
 *   Q_s[d, h, q] = FP32(q[d, h, q]) * q_scale * FP32(RN_BF16(softplus(FP32(per_dim_scale[d]))))
 *   K_s[d, h, k] = FP32(k[d, h, k]) * k_scale
 *   For each query q in clip [start, end) and k in [max(start, q - (window_size - 1)), q]:
 *     dist = q - k in [0, window_size - 1]
 *     logit(q, k) = logit_cap * tanh(<Q_s[:, h, q], K_s[:, h, k] + FP32(rel_k[:, h, dist])> / logit_cap)
 *   Softmax in FP32 over valid k, weighted sum of FP32(v[:, h, k]), rounded to BF16.
 *
 * Operands:
 *   - q, k, v:       contiguous Device BF16 [D, H, T] (1 <= D <= 256, H > 0, T > 0)
 *   - rel_k:         contiguous Device BF16 [D, H, W] (W >= window_size)
 *   - per_dim_scale: contiguous Device BF16 [D]
 *   - cu_seqlens:    contiguous Device I32 [S + 1] (S > 0, cu_seqlens[0] == 0, cu_seqlens[S] == T)
 *   - logit_cap:     positive finite float (50.0f)
 *   - window_size:   positive int32 (12 for gemma4_audio; <= 64)
 *   - out:           contiguous Device BF16 [D, H, T]
 */
void audio_causal_rel_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                const Tensor& rel_k, const Tensor& per_dim_scale,
                                const Tensor& cu_seqlens, float logit_cap,
                                std::int32_t window_size, Tensor& out,
                                CudaExecutionView execution);

/**
 * Gated Linear Unit over ne[0]:
 *   x:   contiguous Device BF16 [2*H, T]
 *   out: contiguous Device BF16 [H, T]
 *   out[d, t] = RN_BF16(FP32(x[d, t]) / (1.0f + expf(-FP32(x[d + H, t]))))
 */
void audio_glu_bf16(const Tensor& x, Tensor& out, CudaExecutionView execution);

/**
 * Causal depthwise Conv1d (groups = H, left_pad = K - 1, right_pad = 0, no bias) across packed
 * ragged clips:
 *   x:          contiguous Device BF16 [H, T]
 *   weight:     contiguous Device BF16 [K, 1, H] (row-major [H, 1, K], 1 <= K <= 16)
 *   cu_seqlens: contiguous Device I32 [S + 1]
 *   out:        contiguous Device BF16 [H, T]
 */
void audio_causal_dwconv1d_bf16(const Tensor& x, const Tensor& weight, const Tensor& cu_seqlens,
                                Tensor& out, CudaExecutionView execution);

/**
 * Post-RMSNorm scaled residual addition (Conformer Macaron FF & attention residual):
 *   n[d, t]   = RN_BF16(FP32(branch[d, t]) * rsqrt(mean_j(FP32(branch[j, t])^2) + eps) * FP32(weight[d]))
 *   out[d, t] = RN_BF16(FP32(residual[d, t]) + branch_scale * FP32(n[d, t]))
 *
 * `out` may exactly alias `residual`; all other overlaps forbidden.
 */
void audio_post_rmsnorm_scaled_residual_add(const Tensor& residual, const Tensor& branch,
                                            const Tensor& weight, float eps, float branch_scale,
                                            Tensor& out, CudaExecutionView execution);

/**
 * Unweighted RMSNorm over ne[0] = D (embed_audio pre-projection norm):
 *   out[d, t] = RN_BF16(FP32(x[d, t]) * rsqrt(mean_j(FP32(x[j, t])^2) + eps))
 *
 * `out` may exactly alias `x` or be disjoint.
 */
void audio_unweighted_rmsnorm_bf16(const Tensor& x, float eps, Tensor& out,
                                   CudaExecutionView execution);

} // namespace ninfer::ops
