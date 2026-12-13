#include "ninfer/ops/audio_gemma4.h"

#include "core/device.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/operands.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

__launch_bounds__(256) __global__ void audio_sscp_conv2d_layernorm_relu_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ norm_weight, const std::int32_t* __restrict__ clip_descs,
    std::int32_t num_clips, std::int32_t c_in, std::int32_t f_in, std::int32_t c_out,
    std::int32_t f_out, float eps, __nv_bfloat16* __restrict__ out) {
    const std::int32_t spatial_idx = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t t_out       = spatial_idx / f_out;
    const std::int32_t f_o         = spatial_idx % f_out;
    const std::int32_t tid         = static_cast<std::int32_t>(threadIdx.x);

    __shared__ std::int32_t s_clip[3]; // {in_t_off, in_t_len, t_local}
    if (tid == 0) {
        std::int32_t lo = 0;
        std::int32_t hi = num_clips - 1;
        while (lo < hi) {
            const std::int32_t mid = lo + ((hi - lo + 1) >> 1);
            if (clip_descs[mid * 4 + 2] <= t_out) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        s_clip[0] = clip_descs[lo * 4 + 0];
        s_clip[1] = clip_descs[lo * 4 + 1];
        s_clip[2] = t_out - clip_descs[lo * 4 + 2];
    }
    __syncthreads();

    const std::int32_t in_t_off = s_clip[0];
    const std::int32_t in_t_len = s_clip[1];
    const std::int32_t t_local  = s_clip[2];

    __shared__ float s_conv[256];
    for (std::int32_t co = tid; co < c_out; co += static_cast<std::int32_t>(blockDim.x)) {
        float acc = 0.0f;
        const std::int64_t w_co_base = static_cast<std::int64_t>(co) * c_in * 9;
        for (int kh = 0; kh < 3; ++kh) {
            const std::int32_t in_t_local = 2 * t_local - 1 + kh;
            if (in_t_local < 0 || in_t_local >= in_t_len) { continue; }
            const std::int64_t in_t = static_cast<std::int64_t>(in_t_off + in_t_local);
            for (int kw = 0; kw < 3; ++kw) {
                const std::int32_t in_f = 2 * f_o - 1 + kw;
                if (in_f < 0 || in_f >= f_in) { continue; }
                const std::int64_t x_base = (in_t * f_in + in_f) * c_in;
                const int k_off           = kh * 3 + kw;
                for (std::int32_t ci = 0; ci < c_in; ++ci) {
                    const float xv = __bfloat162float(x[x_base + ci]);
                    const float wv = __bfloat162float(weight[w_co_base + ci * 9 + k_off]);
                    acc            = fmaf(xv, wv, acc);
                }
            }
        }
        // Match PyTorch Conv2d BF16 output rounding before LayerNorm.
        s_conv[co] = __bfloat162float(__float2bfloat16_rn(acc));
    }
    __syncthreads();

    // Exact FP32 channel-axis LayerNorm (population mean & variance, no bias) + ReLU.
    float local_sum = 0.0f;
    for (std::int32_t co = tid; co < c_out; co += static_cast<std::int32_t>(blockDim.x)) {
        local_sum += s_conv[co];
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    local_sum      = common::warp_reduce_sum(local_sum);
    __shared__ float warp_buf[8];
    if (lane == 0) { warp_buf[warp] = local_sum; }
    __syncthreads();

    if (warp == 0) {
        const int nwarps = static_cast<int>(blockDim.x >> 5);
        float s          = (lane < nwarps) ? warp_buf[lane] : 0.0f;
        s                = common::warp_reduce_sum(s);
        if (lane == 0) { warp_buf[0] = s / static_cast<float>(c_out); }
    }
    __syncthreads();
    const float mean = warp_buf[0];

    float local_var = 0.0f;
    for (std::int32_t co = tid; co < c_out; co += static_cast<std::int32_t>(blockDim.x)) {
        const float diff = s_conv[co] - mean;
        local_var        = fmaf(diff, diff, local_var);
    }
    local_var = common::warp_reduce_sum(local_var);
    if (lane == 0) { warp_buf[warp] = local_var; }
    __syncthreads();

    if (warp == 0) {
        const int nwarps = static_cast<int>(blockDim.x >> 5);
        float s          = (lane < nwarps) ? warp_buf[lane] : 0.0f;
        s                = common::warp_reduce_sum(s);
        if (lane == 0) { warp_buf[0] = rsqrtf(s / static_cast<float>(c_out) + eps); }
    }
    __syncthreads();
    const float inv_std = warp_buf[0];

    __nv_bfloat16* dst = out + static_cast<std::int64_t>(spatial_idx) * c_out;
    for (std::int32_t co = tid; co < c_out; co += static_cast<std::int32_t>(blockDim.x)) {
        const float normed = (s_conv[co] - mean) * inv_std * __bfloat162float(norm_weight[co]);
        const float bf     = __bfloat162float(__float2bfloat16_rn(normed));
        dst[co]            = __float2bfloat16_rn(bf > 0.0f ? bf : 0.0f);
    }
}

__launch_bounds__(256) __global__ void audio_clamp_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, std::int64_t n, float lo, float hi,
    __nv_bfloat16* __restrict__ out) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (idx < n) {
        float v = __bfloat162float(x[idx]);
        if (v < lo) { v = lo; }
        if (v > hi) { v = hi; }
        out[idx] = __float2bfloat16_rn(v);
    }
}

__launch_bounds__(256) __global__ void audio_silu_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, std::int64_t n, __nv_bfloat16* __restrict__ out) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (idx < n) {
        const float v = __bfloat162float(x[idx]);
        out[idx]      = __float2bfloat16_rn(v / (1.0f + expf(-v)));
    }
}

__launch_bounds__(256) __global__ void audio_qkv_clamp_split_kernel(
    const __nv_bfloat16* __restrict__ qkv, std::int32_t hidden_size, float q_lo, float q_hi,
    float k_lo, float k_hi, float v_lo, float v_hi, __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k, __nv_bfloat16* __restrict__ v) {
    const std::int64_t t        = static_cast<std::int64_t>(blockIdx.x);
    const std::int64_t src_base = t * (3LL * hidden_size);
    const std::int64_t dst_base = t * hidden_size;
    for (std::int32_t d = static_cast<std::int32_t>(threadIdx.x); d < hidden_size;
         d += static_cast<std::int32_t>(blockDim.x)) {
        float qv = __bfloat162float(qkv[src_base + d]);
        qv       = fminf(fmaxf(qv, q_lo), q_hi);
        q[dst_base + d] = __float2bfloat16_rn(qv);

        float kv = __bfloat162float(qkv[src_base + hidden_size + d]);
        kv       = fminf(fmaxf(kv, k_lo), k_hi);
        k[dst_base + d] = __float2bfloat16_rn(kv);

        float vv = __bfloat162float(qkv[src_base + 2LL * hidden_size + d]);
        vv       = fminf(fmaxf(vv, v_lo), v_hi);
        v[dst_base + d] = __float2bfloat16_rn(vv);
    }
}

__launch_bounds__(256) __global__ void audio_causal_rel_attention_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, const __nv_bfloat16* __restrict__ rel_k,
    const __nv_bfloat16* __restrict__ per_dim_scale, const std::int32_t* __restrict__ cu_seqlens,
    std::int32_t num_seqs, std::int32_t head_dim, std::int32_t num_heads, float q_scale,
    float k_scale, float logit_cap, std::int32_t window_size, __nv_bfloat16* __restrict__ out) {
    const std::int32_t q_pos = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t head  = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t tid   = static_cast<std::int32_t>(threadIdx.x);

    __shared__ std::int32_t s_seq_start;
    if (tid == 0) {
        std::int32_t lo = 0;
        std::int32_t hi = num_seqs - 1;
        while (lo < hi) {
            const std::int32_t mid = lo + ((hi - lo + 1) >> 1);
            if (cu_seqlens[mid] <= q_pos) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        s_seq_start = cu_seqlens[lo];
    }
    __syncthreads();

    const std::int32_t q_local   = q_pos - s_seq_start;
    const std::int32_t valid_len = (q_local + 1 < window_size) ? (q_local + 1) : window_size;
    const std::int64_t q_stride  = static_cast<std::int64_t>(num_heads) * head_dim;
    const std::int64_t head_off  = static_cast<std::int64_t>(head) * head_dim;

    // Load scaled Q for this thread's dimension (supports D <= 256 with blockDim.x == 256 or 128).
    float q_val = 0.0f;
    if (tid < head_dim) {
        const float pds_raw = __bfloat162float(per_dim_scale[tid]);
        // Numerically stable softplus(x) = x > 20 ? x : log1p(exp(x)), BF16-rounded to match HF.
        const float sp_f32  = (pds_raw > 20.0f) ? pds_raw : log1pf(expf(pds_raw));
        const float sp_bf16 = __bfloat162float(__float2bfloat16_rn(sp_f32));
        q_val = __bfloat162float(q[static_cast<std::int64_t>(q_pos) * q_stride + head_off + tid]) *
                q_scale * sp_bf16;
    }

    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int nwarps = static_cast<int>(blockDim.x >> 5);
    __shared__ float warp_sums[8];
    __shared__ float s_logits[64];

    for (std::int32_t dist = 0; dist < valid_len; ++dist) {
        const std::int32_t k_pos = q_pos - dist;
        float prod               = 0.0f;
        if (tid < head_dim) {
            const float kv =
                __bfloat162float(k[static_cast<std::int64_t>(k_pos) * q_stride + head_off + tid]) *
                k_scale;
            const float rv =
                __bfloat162float(rel_k[static_cast<std::int64_t>(dist) * q_stride + head_off + tid]);
            prod = q_val * (kv + rv);
        }
        prod = common::warp_reduce_sum(prod);
        if (lane == 0) { warp_sums[warp] = prod; }
        __syncthreads();
        if (warp == 0) {
            float dot = (lane < nwarps) ? warp_sums[lane] : 0.0f;
            dot       = common::warp_reduce_sum(dot);
            if (lane == 0) {
                s_logits[dist] = logit_cap * tanhf(dot / logit_cap);
            }
        }
        __syncthreads();
    }

    // Softmax over valid_len logits in FP32.
    if (tid == 0) {
        float max_l = s_logits[0];
        for (std::int32_t dist = 1; dist < valid_len; ++dist) {
            if (s_logits[dist] > max_l) { max_l = s_logits[dist]; }
        }
        float sum_e = 0.0f;
        for (std::int32_t dist = 0; dist < valid_len; ++dist) {
            const float e  = expf(s_logits[dist] - max_l);
            s_logits[dist] = e;
            sum_e += e;
        }
        const float inv_e = 1.0f / sum_e;
        for (std::int32_t dist = 0; dist < valid_len; ++dist) {
            s_logits[dist] *= inv_e;
        }
    }
    __syncthreads();

    if (tid < head_dim) {
        float acc = 0.0f;
        for (std::int32_t dist = 0; dist < valid_len; ++dist) {
            const std::int32_t k_pos = q_pos - dist;
            const float vv =
                __bfloat162float(v[static_cast<std::int64_t>(k_pos) * q_stride + head_off + tid]);
            acc = fmaf(s_logits[dist], vv, acc);
        }
        out[static_cast<std::int64_t>(q_pos) * q_stride + head_off + tid] =
            __float2bfloat16_rn(acc);
    }
}

__launch_bounds__(256) __global__ void audio_glu_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, std::int32_t hidden_size,
    __nv_bfloat16* __restrict__ out) {
    const std::int64_t t        = static_cast<std::int64_t>(blockIdx.x);
    const std::int64_t src_base = t * (2LL * hidden_size);
    const std::int64_t dst_base = t * hidden_size;
    for (std::int32_t d = static_cast<std::int32_t>(threadIdx.x); d < hidden_size;
         d += static_cast<std::int32_t>(blockDim.x)) {
        const float a = __bfloat162float(x[src_base + d]);
        const float b = __bfloat162float(x[src_base + hidden_size + d]);
        out[dst_base + d] = __float2bfloat16_rn(a / (1.0f + expf(-b)));
    }
}

__launch_bounds__(256) __global__ void audio_causal_dwconv1d_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    const std::int32_t* __restrict__ cu_seqlens, std::int32_t num_seqs, std::int32_t hidden_size,
    std::int32_t kernel_size, __nv_bfloat16* __restrict__ out) {
    const std::int32_t t   = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);

    __shared__ std::int32_t s_seq_start;
    if (tid == 0) {
        std::int32_t lo = 0;
        std::int32_t hi = num_seqs - 1;
        while (lo < hi) {
            const std::int32_t mid = lo + ((hi - lo + 1) >> 1);
            if (cu_seqlens[mid] <= t) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        s_seq_start = cu_seqlens[lo];
    }
    __syncthreads();

    const std::int32_t seq_start = s_seq_start;
    const std::int32_t t_local   = t - seq_start;
    const std::int32_t left_pad  = kernel_size - 1;

    for (std::int32_t c = tid; c < hidden_size; c += static_cast<std::int32_t>(blockDim.x)) {
        float acc = 0.0f;
        const std::int64_t w_base = static_cast<std::int64_t>(c) * kernel_size;
        for (std::int32_t j = 0; j < kernel_size; ++j) {
            const std::int32_t u = t_local - left_pad + j;
            if (u >= 0) {
                const float xv =
                    __bfloat162float(x[static_cast<std::int64_t>(seq_start + u) * hidden_size + c]);
                const float wv = __bfloat162float(weight[w_base + j]);
                acc            = fmaf(xv, wv, acc);
            }
        }
        out[static_cast<std::int64_t>(t) * hidden_size + c] = __float2bfloat16_rn(acc);
    }
}

__launch_bounds__(256) __global__ void audio_post_rmsnorm_scaled_residual_add_kernel(
    const __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ weight, std::int32_t hidden_size, float eps,
    float branch_scale, __nv_bfloat16* __restrict__ out) {
    const std::int64_t t   = static_cast<std::int64_t>(blockIdx.x);
    const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
    const std::int64_t off = t * hidden_size;

    float local_sq = 0.0f;
    for (std::int32_t d = tid; d < hidden_size; d += static_cast<std::int32_t>(blockDim.x)) {
        const float v = __bfloat162float(branch[off + d]);
        local_sq      = fmaf(v, v, local_sq);
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    local_sq       = common::warp_reduce_sum(local_sq);
    __shared__ float warp_sums[8];
    if (lane == 0) { warp_sums[warp] = local_sq; }
    __syncthreads();
    if (warp == 0) {
        float sum = (lane < 8) ? warp_sums[lane] : 0.0f;
        sum       = common::warp_reduce_sum(sum);
        if (lane == 0) { warp_sums[0] = rsqrtf(sum / static_cast<float>(hidden_size) + eps); }
    }
    __syncthreads();
    const float inv = warp_sums[0];

    for (std::int32_t d = tid; d < hidden_size; d += static_cast<std::int32_t>(blockDim.x)) {
        const float b = __bfloat162float(branch[off + d]);
        const float w = __bfloat162float(weight[d]);
        const float n = __bfloat162float(__float2bfloat16_rn(b * inv * w));
        const float r = __bfloat162float(residual[off + d]);
        out[off + d]  = __float2bfloat16_rn(fmaf(branch_scale, n, r));
    }
}

__launch_bounds__(256) __global__ void audio_unweighted_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, std::int32_t hidden_size, float eps,
    __nv_bfloat16* __restrict__ out) {
    const std::int64_t t   = static_cast<std::int64_t>(blockIdx.x);
    const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
    const std::int64_t off = t * hidden_size;

    float local_sq = 0.0f;
    for (std::int32_t d = tid; d < hidden_size; d += static_cast<std::int32_t>(blockDim.x)) {
        const float v = __bfloat162float(x[off + d]);
        local_sq      = fmaf(v, v, local_sq);
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    local_sq       = common::warp_reduce_sum(local_sq);
    __shared__ float warp_sums[8];
    if (lane == 0) { warp_sums[warp] = local_sq; }
    __syncthreads();
    if (warp == 0) {
        float sum = (lane < 8) ? warp_sums[lane] : 0.0f;
        sum       = common::warp_reduce_sum(sum);
        if (lane == 0) { warp_sums[0] = rsqrtf(sum / static_cast<float>(hidden_size) + eps); }
    }
    __syncthreads();
    const float inv = warp_sums[0];

    for (std::int32_t d = tid; d < hidden_size; d += static_cast<std::int32_t>(blockDim.x)) {
        const float v = __bfloat162float(x[off + d]);
        out[off + d]  = __float2bfloat16_rn(v * inv);
    }
}

} // namespace

void audio_sscp_conv2d_layernorm_relu(const Tensor& x, const Tensor& weight,
                                      const Tensor& norm_weight, const Tensor& clip_descs,
                                      float eps, Tensor& out, CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "audio_sscp_conv2d_layernorm_relu";
    const Device device      = execution.device();

    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument("audio_sscp_conv2d_layernorm_relu: eps must be positive finite");
    }
    const std::int32_t c_in      = x.ne[0];
    const std::int32_t f_in      = x.ne[1];
    const std::int32_t t_in      = x.ne[2];
    const std::int32_t c_out     = out.ne[0];
    const std::int32_t f_out     = out.ne[1];
    const std::int32_t t_out     = out.ne[2];
    const std::int32_t num_clips = clip_descs.ne[1];
    if (c_in <= 0 || f_in <= 0 || t_in <= 0 || c_out <= 0 || c_out > 256 ||
        f_out != (f_in + 1) / 2 || t_out <= 0 || num_clips <= 0) {
        throw std::invalid_argument("audio_sscp_conv2d_layernorm_relu: invalid tensor extents");
    }

    operand::tensor(x, DType::BF16, {c_in, f_in, t_in}, 2, op, "x", device);
    operand::tensor(weight, DType::BF16, {3, 3, c_in, c_out}, 2, op, "weight", device);
    operand::tensor(norm_weight, DType::BF16, {c_out}, 2, op, "norm_weight", device);
    operand::tensor(clip_descs, DType::I32, {4, num_clips}, 4, op, "clip_descs", device);
    operand::tensor(out, DType::BF16, {c_out, f_out, t_out}, 2, op, "out", device);

    const auto out_r = operand::range(out, op);
    operand::disjoint(out_r, operand::range(x, op), op);
    operand::disjoint(out_r, operand::range(weight, op), op);
    operand::disjoint(out_r, operand::range(norm_weight, op), op);
    operand::disjoint(out_r, operand::range(clip_descs, op), op);

    const unsigned blocks = static_cast<unsigned>(t_out) * static_cast<unsigned>(f_out);
    const unsigned threads = (c_out <= 32) ? 32u : (c_out <= 64 ? 64u : (c_out <= 128 ? 128u : 256u));
    audio_sscp_conv2d_layernorm_relu_kernel<<<blocks, threads, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<const __nv_bfloat16*>(norm_weight.data),
        static_cast<const std::int32_t*>(clip_descs.data), num_clips, c_in, f_in, c_out, f_out, eps,
        static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void audio_clamp_bf16(const Tensor& x, float lo, float hi, Tensor& out,
                      CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "audio_clamp_bf16";
    const Device device      = execution.device();

    if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi) {
        throw std::invalid_argument("audio_clamp_bf16: bounds must be finite with lo <= hi");
    }
    const std::int64_t n = x.numel();
    if (n == 0) { return; }
    operand::tensor(x, DType::BF16, {x.ne[0], x.ne[1], x.ne[2], x.ne[3]}, 2, op, "x", device);
    operand::tensor(out, DType::BF16, {x.ne[0], x.ne[1], x.ne[2], x.ne[3]}, 2, op, "out", device);
    if (x.data != out.data) {
        operand::disjoint(operand::range(out, op), operand::range(x, op), op);
    }

    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    audio_clamp_bf16_kernel<<<blocks, 256, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(x.data), n, lo, hi,
        static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void audio_silu_bf16(const Tensor& x, Tensor& out, CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "audio_silu_bf16";
    const Device device      = execution.device();

    const std::int64_t n = x.numel();
    if (n == 0) { return; }
    operand::tensor(x, DType::BF16, {x.ne[0], x.ne[1], x.ne[2], x.ne[3]}, 2, op, "x", device);
    operand::tensor(out, DType::BF16, {x.ne[0], x.ne[1], x.ne[2], x.ne[3]}, 2, op, "out", device);
    if (x.data != out.data) {
        operand::disjoint(operand::range(out, op), operand::range(x, op), op);
    }

    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    audio_silu_bf16_kernel<<<blocks, 256, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(x.data), n, static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void audio_qkv_clamp_split(const Tensor& qkv, float q_lo, float q_hi, float k_lo, float k_hi,
                           float v_lo, float v_hi, Tensor& q, Tensor& k, Tensor& v,
                           CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "audio_qkv_clamp_split";
    const Device device      = execution.device();

    if (!std::isfinite(q_lo) || !std::isfinite(q_hi) || q_lo > q_hi ||
        !std::isfinite(k_lo) || !std::isfinite(k_hi) || k_lo > k_hi ||
        !std::isfinite(v_lo) || !std::isfinite(v_hi) || v_lo > v_hi) {
        throw std::invalid_argument("audio_qkv_clamp_split: clip bounds must be finite with lo <= hi");
    }
    const std::int32_t d  = q.ne[0];
    const std::int32_t nh = q.ne[1];
    const std::int32_t t  = q.ne[2];
    const std::int32_t h  = d * nh;
    if (d <= 0 || nh <= 0 || t <= 0) {
        throw std::invalid_argument("audio_qkv_clamp_split: dimensions must be positive");
    }
    operand::tensor(qkv, DType::BF16, {3 * h, t}, 2, op, "qkv", device);
    operand::tensor(q, DType::BF16, {d, nh, t}, 2, op, "q", device);
    operand::tensor(k, DType::BF16, {d, nh, t}, 2, op, "k", device);
    operand::tensor(v, DType::BF16, {d, nh, t}, 2, op, "v", device);

    const auto qkv_r = operand::range(qkv, op);
    const auto q_r   = operand::range(q, op);
    const auto k_r   = operand::range(k, op);
    const auto v_r   = operand::range(v, op);
    operand::disjoint(q_r, qkv_r, op);
    operand::disjoint(k_r, qkv_r, op);
    operand::disjoint(v_r, qkv_r, op);
    operand::disjoint(q_r, k_r, op);
    operand::disjoint(q_r, v_r, op);
    operand::disjoint(k_r, v_r, op);

    audio_qkv_clamp_split_kernel<<<static_cast<unsigned>(t), 256, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(qkv.data), h, q_lo, q_hi, k_lo, k_hi, v_lo, v_hi,
        static_cast<__nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(k.data),
        static_cast<__nv_bfloat16*>(v.data));
    CUDA_CHECK(cudaGetLastError());
}

void audio_causal_rel_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                const Tensor& rel_k, const Tensor& per_dim_scale,
                                const Tensor& cu_seqlens, float logit_cap,
                                std::int32_t window_size, Tensor& out,
                                CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "audio_causal_rel_attention";
    const Device device      = execution.device();

    const std::int32_t d        = q.ne[0];
    const std::int32_t nh       = q.ne[1];
    const std::int32_t t        = q.ne[2];
    const std::int32_t w        = rel_k.ne[2];
    const std::int32_t num_seqs = cu_seqlens.ne[0] - 1;
    if (d <= 0 || d > 256 || nh <= 0 || t <= 0 || num_seqs <= 0 || window_size <= 0 ||
        window_size > 64 || w < window_size || !(logit_cap > 0.0f) || !std::isfinite(logit_cap)) {
        throw std::invalid_argument("audio_causal_rel_attention: invalid dimensions or parameters");
    }

    operand::tensor(q, DType::BF16, {d, nh, t}, 2, op, "q", device);
    operand::tensor(k, DType::BF16, {d, nh, t}, 2, op, "k", device);
    operand::tensor(v, DType::BF16, {d, nh, t}, 2, op, "v", device);
    operand::tensor(rel_k, DType::BF16, {d, nh, w}, 2, op, "rel_k", device);
    operand::tensor(per_dim_scale, DType::BF16, {d}, 2, op, "per_dim_scale", device);
    operand::tensor(cu_seqlens, DType::I32, {num_seqs + 1}, 4, op, "cu_seqlens", device);
    operand::tensor(out, DType::BF16, {d, nh, t}, 2, op, "out", device);

    const auto out_r = operand::range(out, op);
    operand::disjoint(out_r, operand::range(q, op), op);
    operand::disjoint(out_r, operand::range(k, op), op);
    operand::disjoint(out_r, operand::range(v, op), op);
    operand::disjoint(out_r, operand::range(rel_k, op), op);
    operand::disjoint(out_r, operand::range(per_dim_scale, op), op);
    operand::disjoint(out_r, operand::range(cu_seqlens, op), op);

    // Exact HF constants:
    //   q_scale = 1 / (sqrt(D) * ln(2))
    //   k_scale = ln(1 + e) / ln(2)
    constexpr double kLn2    = 0.693147180559945309417232121458176568;
    constexpr double kEulerE = 2.718281828459045235360287471352662498;
    const float q_scale =
        static_cast<float>(1.0 / (std::sqrt(static_cast<double>(d)) * kLn2));
    const float k_scale = static_cast<float>(std::log(1.0 + kEulerE) / kLn2);

    const unsigned threads = (d <= 32) ? 32u : (d <= 64 ? 64u : (d <= 128 ? 128u : 256u));
    const dim3 grid(static_cast<unsigned>(t), static_cast<unsigned>(nh), 1u);
    audio_causal_rel_attention_kernel<<<grid, threads, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data), static_cast<const __nv_bfloat16*>(rel_k.data),
        static_cast<const __nv_bfloat16*>(per_dim_scale.data),
        static_cast<const std::int32_t*>(cu_seqlens.data), num_seqs, d, nh, q_scale, k_scale,
        logit_cap, window_size, static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void audio_glu_bf16(const Tensor& x, Tensor& out, CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "audio_glu_bf16";
    const Device device      = execution.device();

    const std::int32_t h = out.ne[0];
    const std::int32_t t = out.ne[1];
    if (h <= 0 || t <= 0) {
        throw std::invalid_argument("audio_glu_bf16: dimensions must be positive");
    }
    operand::tensor(x, DType::BF16, {2 * h, t}, 2, op, "x", device);
    operand::tensor(out, DType::BF16, {h, t}, 2, op, "out", device);
    operand::disjoint(operand::range(out, op), operand::range(x, op), op);

    audio_glu_bf16_kernel<<<static_cast<unsigned>(t), 256, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(x.data), h, static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void audio_causal_dwconv1d_bf16(const Tensor& x, const Tensor& weight, const Tensor& cu_seqlens,
                                Tensor& out, CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "audio_causal_dwconv1d_bf16";
    const Device device      = execution.device();

    const std::int32_t h        = x.ne[0];
    const std::int32_t t        = x.ne[1];
    const std::int32_t k        = weight.ne[0];
    const std::int32_t num_seqs = cu_seqlens.ne[0] - 1;
    if (h <= 0 || t <= 0 || k <= 0 || k > 16 || num_seqs <= 0) {
        throw std::invalid_argument("audio_causal_dwconv1d_bf16: invalid dimensions");
    }
    operand::tensor(x, DType::BF16, {h, t}, 2, op, "x", device);
    operand::tensor(weight, DType::BF16, {k, 1, h}, 2, op, "weight", device);
    operand::tensor(cu_seqlens, DType::I32, {num_seqs + 1}, 4, op, "cu_seqlens", device);
    operand::tensor(out, DType::BF16, {h, t}, 2, op, "out", device);

    const auto out_r = operand::range(out, op);
    operand::disjoint(out_r, operand::range(x, op), op);
    operand::disjoint(out_r, operand::range(weight, op), op);
    operand::disjoint(out_r, operand::range(cu_seqlens, op), op);

    audio_causal_dwconv1d_bf16_kernel<<<static_cast<unsigned>(t), 256, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<const std::int32_t*>(cu_seqlens.data), num_seqs, h, k,
        static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void audio_post_rmsnorm_scaled_residual_add(const Tensor& residual, const Tensor& branch,
                                            const Tensor& weight, float eps, float branch_scale,
                                            Tensor& out, CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "audio_post_rmsnorm_scaled_residual_add";
    const Device device      = execution.device();

    if (!(eps > 0.0f) || !std::isfinite(eps) || !std::isfinite(branch_scale)) {
        throw std::invalid_argument(
            "audio_post_rmsnorm_scaled_residual_add: eps must be positive finite and scale finite");
    }
    const std::int32_t h = residual.ne[0];
    const std::int32_t t = residual.ne[1];
    if (h <= 0 || t <= 0) {
        throw std::invalid_argument(
            "audio_post_rmsnorm_scaled_residual_add: dimensions must be positive");
    }
    operand::tensor(residual, DType::BF16, {h, t}, 2, op, "residual", device);
    operand::tensor(branch, DType::BF16, {h, t}, 2, op, "branch", device);
    operand::tensor(weight, DType::BF16, {h}, 2, op, "weight", device);
    operand::tensor(out, DType::BF16, {h, t}, 2, op, "out", device);

    const auto out_r = operand::range(out, op);
    if (out.data != residual.data) { operand::disjoint(out_r, operand::range(residual, op), op); }
    operand::disjoint(out_r, operand::range(branch, op), op);
    operand::disjoint(out_r, operand::range(weight, op), op);

    audio_post_rmsnorm_scaled_residual_add_kernel<<<static_cast<unsigned>(t), 256, 0,
                                                    execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(residual.data),
        static_cast<const __nv_bfloat16*>(branch.data),
        static_cast<const __nv_bfloat16*>(weight.data), h, eps, branch_scale,
        static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void audio_unweighted_rmsnorm_bf16(const Tensor& x, float eps, Tensor& out,
                                   CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "audio_unweighted_rmsnorm_bf16";
    const Device device      = execution.device();

    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument("audio_unweighted_rmsnorm_bf16: eps must be positive finite");
    }
    const std::int32_t h = x.ne[0];
    const std::int32_t t = x.ne[1];
    if (h <= 0 || t <= 0) {
        throw std::invalid_argument("audio_unweighted_rmsnorm_bf16: dimensions must be positive");
    }
    operand::tensor(x, DType::BF16, {h, t}, 2, op, "x", device);
    operand::tensor(out, DType::BF16, {h, t}, 2, op, "out", device);
    if (out.data != x.data) { operand::disjoint(operand::range(out, op), operand::range(x, op), op); }

    audio_unweighted_rmsnorm_bf16_kernel<<<static_cast<unsigned>(t), 256, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(x.data), h, eps, static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
