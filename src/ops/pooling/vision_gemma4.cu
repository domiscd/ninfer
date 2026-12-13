#include "ninfer/ops/vision_gemma4.h"

#include "core/device.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/operands.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

__launch_bounds__(256) __global__ void add_2d_position_embedding_kernel(
    __nv_bfloat16* __restrict__ hidden, const __nv_bfloat16* __restrict__ pos_table,
    const std::int32_t* __restrict__ positions_xy, std::int32_t hidden_size,
    std::int32_t max_pos) {
    const std::int64_t p   = static_cast<std::int64_t>(blockIdx.x);
    const std::int32_t px  = positions_xy[p * 2 + 0];
    const std::int32_t py  = positions_xy[p * 2 + 1];
    const std::int64_t row = p * hidden_size;

    const __nv_bfloat16* x_row =
        pos_table + static_cast<std::int64_t>(px) * hidden_size;
    const __nv_bfloat16* y_row =
        pos_table + (static_cast<std::int64_t>(max_pos) + py) * hidden_size;

    for (std::int32_t d = static_cast<std::int32_t>(threadIdx.x); d < hidden_size;
         d += static_cast<std::int32_t>(blockDim.x)) {
        const __nv_bfloat16 pos_sum =
            __float2bfloat16_rn(__bfloat162float(x_row[d]) + __bfloat162float(y_row[d]));
        hidden[row + d] =
            __float2bfloat16_rn(__bfloat162float(hidden[row + d]) + __bfloat162float(pos_sum));
    }
}

__launch_bounds__(256) __global__ void vision_spatial_pool_3x3_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ hidden, const std::int32_t* __restrict__ grid_descs,
    std::int32_t num_grids, std::int32_t hidden_size, float scale, float eps,
    __nv_bfloat16* __restrict__ out) {
    const std::int32_t s   = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);

    __shared__ std::int32_t s_meta[3]; // {patch_offset, pw, local_s}
    if (tid == 0) {
        std::int32_t lo = 0;
        std::int32_t hi = num_grids - 1;
        while (lo < hi) {
            const std::int32_t mid = lo + ((hi - lo + 1) >> 1);
            if (grid_descs[mid * 4 + 3] <= s) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        s_meta[0] = grid_descs[lo * 4 + 0];
        s_meta[1] = grid_descs[lo * 4 + 1];
        s_meta[2] = s - grid_descs[lo * 4 + 3];
    }
    __syncthreads();

    const std::int32_t patch_offset = s_meta[0];
    const std::int32_t pw           = s_meta[1];
    const std::int32_t local_s      = s_meta[2];
    const std::int32_t gw           = pw / 3;
    const std::int32_t oy           = local_s / gw;
    const std::int32_t ox           = local_s % gw;

    // 3x3 average -> BF16 -> * scale -> BF16, keeping values in registers (up to 8 per thread for H<=2048).
    constexpr int kMaxPerThread = 8;
    float scaled_vals[kMaxPerThread];
    float local_sq = 0.0f;
    int count      = 0;

    for (std::int32_t d = tid; d < hidden_size; d += 256) {
        float acc = 0.0f;
#pragma unroll
        for (int dy = 0; dy < 3; ++dy) {
            const std::int32_t row_base = patch_offset + (3 * oy + dy) * pw + 3 * ox;
#pragma unroll
            for (int dx = 0; dx < 3; ++dx) {
                const std::int64_t idx =
                    static_cast<std::int64_t>(row_base + dx) * hidden_size + d;
                acc += __bfloat162float(hidden[idx]);
            }
        }
        // Match exact HF rounding: BF16(avg) -> BF16(avg * sqrt(H)) -> unweighted RMSNorm in FP32.
        const float avg_bf16 = __bfloat162float(__float2bfloat16_rn(acc * (1.0f / 9.0f)));
        const float scl_bf16 = __bfloat162float(__float2bfloat16_rn(avg_bf16 * scale));
        scaled_vals[count++] = scl_bf16;
        local_sq             = fmaf(scl_bf16, scl_bf16, local_sq);
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    local_sq       = common::warp_reduce_sum(local_sq);

    __shared__ float warp_sums[8];
    if (lane == 0) { warp_sums[warp] = local_sq; }
    __syncthreads();

    float inv = 0.0f;
    if (warp == 0) {
        float sum = (lane < 8) ? warp_sums[lane] : 0.0f;
        sum       = common::warp_reduce_sum(sum);
        if (lane == 0) {
            warp_sums[0] = rsqrtf(sum / static_cast<float>(hidden_size) + eps);
        }
    }
    __syncthreads();
    inv = warp_sums[0];

    __nv_bfloat16* dst_row = out + static_cast<std::int64_t>(s) * hidden_size;
    int idx_reg            = 0;
    for (std::int32_t d = tid; d < hidden_size; d += 256) {
        dst_row[d] = __float2bfloat16_rn(scaled_vals[idx_reg++] * inv);
    }
}

} // namespace

void add_2d_position_embedding(Tensor& hidden, const Tensor& pos_table, const Tensor& positions_xy,
                               CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "add_2d_position_embedding";
    const Device device      = execution.device();

    const std::int32_t h       = hidden.ne[0];
    const std::int32_t p       = hidden.ne[1];
    const std::int32_t max_pos = pos_table.ne[1];
    if (h <= 0 || p <= 0 || max_pos <= 0) {
        throw std::invalid_argument("add_2d_position_embedding: dimensions must be positive");
    }
    operand::tensor(hidden, DType::BF16, {h, p}, 2, op, "hidden", device);
    operand::tensor(pos_table, DType::BF16, {h, max_pos, 2}, 2, op, "pos_table", device);
    operand::tensor(positions_xy, DType::I32, {2, p}, 4, op, "positions_xy", device);

    const auto h_r = operand::range(hidden, op);
    operand::disjoint(h_r, operand::range(pos_table, op), op);
    operand::disjoint(h_r, operand::range(positions_xy, op), op);

    add_2d_position_embedding_kernel<<<static_cast<unsigned>(p), 256, 0, execution.stream()>>>(
        static_cast<__nv_bfloat16*>(hidden.data), static_cast<const __nv_bfloat16*>(pos_table.data),
        static_cast<const std::int32_t*>(positions_xy.data), h, max_pos);
    CUDA_CHECK(cudaGetLastError());
}

void vision_spatial_pool_3x3_rmsnorm(const Tensor& hidden, const Tensor& grid_descs, float scale,
                                     float eps, Tensor& out, CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "vision_spatial_pool_3x3_rmsnorm";
    const Device device      = execution.device();

    if (!(scale > 0.0f) || !std::isfinite(scale) || !(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument(
            "vision_spatial_pool_3x3_rmsnorm: scale and eps must be positive and finite");
    }
    const std::int32_t h            = hidden.ne[0];
    const std::int32_t p_total      = hidden.ne[1];
    const std::int32_t num_grids    = grid_descs.ne[1];
    const std::int32_t total_soft   = out.ne[1];
    if (h <= 0 || h > 2048 || p_total <= 0 || num_grids <= 0 || total_soft <= 0) {
        throw std::invalid_argument(
            "vision_spatial_pool_3x3_rmsnorm: invalid tensor extents (require 1 <= H <= 2048)");
    }

    operand::tensor(hidden, DType::BF16, {h, p_total}, 2, op, "hidden", device);
    operand::tensor(grid_descs, DType::I32, {4, num_grids}, 4, op, "grid_descs", device);
    operand::tensor(out, DType::BF16, {h, total_soft}, 2, op, "out", device);

    const auto out_r = operand::range(out, op);
    operand::disjoint(out_r, operand::range(hidden, op), op);
    operand::disjoint(out_r, operand::range(grid_descs, op), op);

    vision_spatial_pool_3x3_rmsnorm_kernel<<<static_cast<unsigned>(total_soft), 256, 0,
                                             execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(hidden.data),
        static_cast<const std::int32_t*>(grid_descs.data), num_grids, h, scale, eps,
        static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
