#pragma once

#include "core/device.h"
#include "core/tensor.h"

namespace ninfer::ops {

// Split BF16 [4608,T] projection into three [96,16,T] outputs, adding distinct [1536]
// biases. Apply split-half rotary embedding to Q and K after the BF16 add. Positions are
// one-based [2,T] I32 (x,y), with 24 frequency pairs per axis, theta=10000 and BF16
// sine and cosine. Inputs and outputs are contiguous, 16-byte aligned and disjoint.
void vision_qkv_bias_rope(const Tensor& packed, const Tensor& query_bias, const Tensor& key_bias,
                          const Tensor& value_bias, const Tensor& positions, Tensor& q, Tensor& k,
                          Tensor& v, CudaExecutionView execution);

// Merge 2x2 cells by channel. For contiguous BF16 [1536,4F] patches and contiguous I32
// [4,F] source row indices in [0,4F), produce BF16 [6144,F], channel-major within a cell.
// All operands are 16-byte aligned and disjoint. Both Ops are stateless.
void vision_pixel_shuffle(const Tensor& patches, const Tensor& rows, Tensor& output,
                          CudaExecutionView execution);

} // namespace ninfer::ops
