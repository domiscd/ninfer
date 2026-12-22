#pragma once

#include "core/device.h"
#include "core/tensor.h"

#include <cstdint>

namespace ninfer::ops {

/**
 * Add 2D learned position embeddings in place to patch hidden states:
 *   pos_emb[d, p] = RN_BF16(FP32(pos_table[d, x_p, 0]) + FP32(pos_table[d, y_p, 1]))
 *   hidden[d, p]  = RN_BF16(FP32(hidden[d, p]) + FP32(pos_emb[d, p]))
 *
 * Operands:
 *   - hidden:       contiguous Device BF16 [H, P], modified in place (H > 0, P > 0)
 *   - pos_table:    contiguous Device BF16 [H, MaxPos, 2] (axis 0 = x, axis 1 = y)
 *   - positions_xy: contiguous Device I32 [2, P] ([2*p] = x_p, [2*p+1] = y_p, in [0, MaxPos))
 *
 * `hidden` must not overlap `pos_table` or `positions_xy`. No workspace or persistent state.
 */
void add_2d_position_embedding(Tensor& hidden, const Tensor& pos_table, const Tensor& positions_xy,
                               CudaExecutionView execution);

/**
 * 3x3 spatial average pooling + sqrt(H) scaling + unweighted RMSNorm across multiple packed
 * vision frames (gemma4_vision pooler + embed_vision RMSNorm):
 *
 * For each frame m with descriptor grid_descs[:, m] = {patch_offset, pw, ph, soft_offset}
 * (where pw % 3 == 0, ph % 3 == 0, gw = pw / 3, gh = ph / 3) and each cell (oy, ox):
 *   1. avg[d]    = RN_BF16((1/9) * sum_{dy=0..2, dx=0..2} FP32(hidden[d, patch_offset + (3*oy+dy)*pw + (3*ox+dx)]))
 *   2. scaled[d] = RN_BF16(FP32(avg[d]) * scale)
 *   3. out[d, soft_offset + oy*gw + ox] = RN_BF16(FP32(scaled[d]) / sqrt(mean_j(FP32(scaled[j])^2) + eps))
 *
 * Operands:
 *   - hidden:     contiguous Device BF16 [H, P_total] (H > 0, H <= 2048, P_total > 0)
 *   - grid_descs: contiguous Device I32 [4, M] (M > 0, sorted ascending by soft_offset)
 *   - scale:      positive finite float (sqrt(768) for gemma4_vision)
 *   - eps:        positive finite float (1e-6 for gemma4_vision)
 *   - out:        contiguous Device BF16 [H, N_soft_total] (N_soft_total > 0)
 *
 * `out` must not overlap `hidden` or `grid_descs`. No workspace or persistent state.
 */
void vision_spatial_pool_3x3_rmsnorm(const Tensor& hidden, const Tensor& grid_descs, float scale,
                                     float eps, Tensor& out, CudaExecutionView execution);

} // namespace ninfer::ops
