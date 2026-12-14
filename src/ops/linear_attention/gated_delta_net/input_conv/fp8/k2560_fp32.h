#pragma once

#include "ops/linear_attention/gated_delta_net/input_conv/fp8/launch.h"

namespace ninfer::ops::detail::gdn_fp8_n16384_k2560 {

inline constexpr int kInputRows = 2560;

void launch_decode(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                   cudaStream_t stream);
void launch_matrix(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                   cudaStream_t stream);
void launch_a8(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
               Fp8A8Workspace workspace, cudaStream_t stream);
void launch_snapshot_fused(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                           const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                           const gdn_input::HistoryDestination& destination, Tensor& query,
                           Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream);
void launch_record_fused(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                         const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                         Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value, Tensor& z,
                         cudaStream_t stream);

} // namespace ninfer::ops::detail::gdn_fp8_n16384_k2560
