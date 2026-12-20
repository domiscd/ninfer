#pragma once
#include "ops/normalization/rmsnorm/kernel/epilogue.cuh"
#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::detail::rmsnorm {

// A 6656-wide ungated row fills 26 scalar loads per lane. Prefetch values
// and gains, retaining the scalar path's FP32 summation order. Pairing
// neighboring features before reduction can change rounded BF16 residuals.
template <Epilogue Kind, bool SaveInverse>
__launch_bounds__(256) __global__
    void rmsnorm_d6656_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                              __nv_bfloat16* out, float eps, float* inverse_output) {
    static_assert(!is_gated<Kind>);
    constexpr int width = 6656, threads = 256, count = width / threads;
    const auto base = static_cast<std::int64_t>(blockIdx.x) * width;
    const int t     = threadIdx.x;
    __nv_bfloat16 values[count], gains[count];
    float sum = 0.F;
#pragma unroll
    for (int k = 0; k < count; ++k) {
        const int i   = t + k * threads;
        values[k]     = x[base + i];
        gains[k]      = weight[i];
        const float v = __bfloat162float(values[k]);
        sum += v * v;
    }

    __shared__ float scratch[threads];
    scratch[t] = sum;
    __syncthreads();
#pragma unroll
    for (int stride = threads / 2; stride >= 32; stride >>= 1) {
        if (t < stride) scratch[t] += scratch[t + stride];
        __syncthreads();
    }
    if (t < 32) {
        float value = scratch[t];
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1)
            value += __shfl_down_sync(0xffffffffu, value, stride);
        if (t == 0) scratch[0] = rsqrtf(value / float(width) + eps);
    }
    __syncthreads();
    const float inv = scratch[0];
    if constexpr (SaveInverse) {
        if (t == 0) inverse_output[blockIdx.x] = inv;
    }
#pragma unroll
    for (int k = 0; k < count; ++k) {
        out[base + t + k * threads] = __float2bfloat16_rn(apply_epilogue<Kind>(
            __bfloat162float(values[k]), inv, __bfloat162float(gains[k]), 0.F));
    }
}

// Complete scalar route for odd dimensions and backing without BF16x2 alignment.
template <Epilogue Kind, bool SaveInverse = false>
__launch_bounds__(256) __global__
    void rmsnorm_generic_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                const __nv_bfloat16* z, __nv_bfloat16* out, std::int32_t d,
                                std::int64_t rows, float eps, float* inverse_output) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }

    const std::int64_t base = row * static_cast<std::int64_t>(d);
    float sum               = 0.0f;
    for (std::int64_t i = threadIdx.x; i < static_cast<std::int64_t>(d); i += blockDim.x) {
        const float xv = __bfloat162float(x[base + i]);
        sum += xv * xv;
    }

    __shared__ float scratch[256];
    scratch[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) { scratch[threadIdx.x] += scratch[threadIdx.x + stride]; }
        __syncthreads();
    }

    const float inv = rsqrtf(scratch[0] / static_cast<float>(d) + eps);
    if constexpr (SaveInverse) {
        if (threadIdx.x == 0) inverse_output[row] = inv;
    }
    for (std::int64_t i = threadIdx.x; i < static_cast<std::int64_t>(d); i += blockDim.x) {
        const std::int64_t index = base + i;
        const float xv           = __bfloat162float(x[index]);
        const float wv           = __bfloat162float(weight[i]);
        float zv                 = 0.0f;
        if constexpr (is_gated<Kind>) { zv = __bfloat162float(z[index]); }
        out[index] = __float2bfloat16_rn(apply_epilogue<Kind>(xv, inv, wv, zv));
    }
}

} // namespace ninfer::ops::detail::rmsnorm
