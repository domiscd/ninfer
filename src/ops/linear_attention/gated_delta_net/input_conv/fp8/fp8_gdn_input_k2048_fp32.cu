// FP8_E4M3FN_ROW_FP32 [12288,2048] q/k/value/z parent (Qwen4-35B-A3B GDN input: 16QK/32V d=128).
// Every kernel instance of this geometry and row-scale word lives in this one translation unit.

#include "core/device.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/linear_attention/gated_delta_net/input_conv/fp8/fp8_gdn_conv_fused.cuh"
#include "ops/linear_attention/gated_delta_net/input_conv/fp8/fp8_gdn_input_output.cuh"
#include "ops/linear_attention/gated_delta_net/input_conv/fp8/fp8_gdn_input_plan.h"
#include "ops/linear/kernels/fp8/fp8_instances.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr int kParentRows = 12288;
constexpr int kInputRows  = 2048;
constexpr int kChannels   = 8192;
constexpr int kValueRows  = 4096;
using Scale               = float;
using Output              = Fp8GdnInputSegmentedOutput<kChannels, kValueRows>;

using Gemv = Fp8A16GemvSchedule<4, 4, 16, 4, Fp8CodeCache::Default, 1, 1>;
using Sliced16 =
    Fp8A16SlicedKMmaSchedule<4, 16, 7, Cache::ca, Cache::cg, Fp8ActivationStage::PaddedZero, 1>;
using Tma64x128  = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 1>;
using Tma192x128 = Fp8A8TmaMmaSchedule<192, 128, 128, 3, 4, 2, 1>;
// No tail split-K: avoid making a token's K reduction order depend on prefill chunking.
using MidBulk = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>;
using Bulk    = Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>;

Output gdn_output(Tensor& qkv, Tensor& z) {
    return {static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)};
}

template <class Schedule>
void a16_sliced(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                cudaStream_t stream) {
    launch_fp8_a16_sliced_k_mma<Fp8ScheduleInstance<Schedule, kInputRows>>(
        fp8_a16_operands<Scale>(x, weight), gdn_output(qkv, z), LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void a16_mma(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z, cudaStream_t stream) {
    static_assert(kChannels % Schedule::kBlockRows == 0 && kValueRows % Schedule::kBlockRows == 0);
    launch_fp8_a16_mma<Fp8ScheduleInstance<Schedule, kInputRows>>(
        fp8_a16_operands<Scale>(x, weight), gdn_output(qkv, z), LinearIdentityEpilogue{}, stream);
}

void launch_a16(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens == 1) {
        launch_fp8_a16_gemv<Fp8ScheduleInstance<Gemv, kInputRows>>(
            fp8_a16_operands<Scale>(x, weight), gdn_output(qkv, z), LinearIdentityEpilogue{},
            stream);
        return;
    }
    if (tokens <= 16) return a16_sliced<Sliced16>(x, weight, qkv, z, stream);
    if (tokens <= 24) return a16_sliced<Fp8SlicedInstance<32, 8, 2>>(x, weight, qkv, z, stream);
    if (tokens <= 32) return a16_sliced<Fp8SlicedInstance<32, 4, 1>>(x, weight, qkv, z, stream);
    if (tokens <= 64)
        return a16_mma<Fp8A16MmaSchedule<32, 64, 128, 32, 16, 2, 2>>(x, weight, qkv, z, stream);
    if (tokens <= 96)
        return a16_mma<Fp8A16MmaSchedule<64, 96, 128, 64, 16, 1, 2>>(x, weight, qkv, z, stream);
    a16_mma<Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>(x, weight, qkv, z, stream);
}

// Local bit-identical K=2048 mirror of ops/linear/kernels/fp8/fp8_a8.cu so Batch A
// stays within input_conv ownership; Wave-2B can consolidate K=2048 into fp8_a8.cu.
template <int InputRows, int Threads = 256>
__global__ __launch_bounds__(Threads, 2) void fp8_a8_quantize_k2048_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales) {
    static_assert((InputRows % (Threads * 2)) == 0);
    constexpr int pairs_per_token  = InputRows / 2;
    constexpr int pairs_per_thread = pairs_per_token / Threads;
    constexpr int warps            = Threads / 32;
    __shared__ float warp_maxima[warps];
    __shared__ float token_scale;

    const int token         = static_cast<int>(blockIdx.x);
    const int tid           = static_cast<int>(threadIdx.x);
    const int lane          = tid & 31;
    const int warp          = tid >> 5;
    const auto* input_pairs = reinterpret_cast<const std::uint32_t*>(
        input + static_cast<std::int64_t>(token) * InputRows);
    auto* output_pairs = reinterpret_cast<std::uint16_t*>(
        codes + static_cast<std::int64_t>(token) * InputRows);

    float2 values[pairs_per_thread];
    float maximum = 0.0F;
#pragma unroll
    for (int item = 0; item < pairs_per_thread; ++item) {
        const int pair = tid + item * Threads;
        values[item]   = common::bf16x2_bits_to_float2(input_pairs[pair]);
        maximum        = fmaxf(maximum, fabsf(values[item].x));
        maximum        = fmaxf(maximum, fabsf(values[item].y));
    }
    maximum = common::warp_max(maximum);
    if (lane == 0) { warp_maxima[warp] = maximum; }
    __syncthreads();
    if (warp == 0) {
        maximum = lane < warps ? warp_maxima[lane] : 0.0F;
        maximum = common::warp_max(maximum);
        if (lane == 0) { token_scale = maximum > 0.0F ? maximum / 448.0F : 0.0F; }
    }
    __syncthreads();

    const float scale   = token_scale;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
#pragma unroll
    for (int item = 0; item < pairs_per_thread; ++item) {
        const int pair      = tid + item * Threads;
        const float2 scaled = make_float2(values[item].x * inverse, values[item].y * inverse);
        output_pairs[pair]  = __nv_cvt_float2_to_fp8x2(scaled, __NV_SATFINITE, __NV_E4M3);
    }
    if (tid == 0) { scales[token] = scale; }
}

void launch_quantize_k2048(const Tensor& x, Fp8A8Workspace workspace, cudaStream_t stream) {
    if (workspace.codes == nullptr || workspace.scales == nullptr) {
        throw std::invalid_argument("fp8 A8 requires caller workspace");
    }
    if (x.ne[1] <= 0) { return; }
    constexpr int kThreads = 256;
    fp8_a8_quantize_k2048_kernel<kInputRows, kThreads><<<x.ne[1], kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), workspace.codes, workspace.scales);
    CUDA_CHECK(cudaGetLastError());
}

void launch_a8(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
               Fp8A8Workspace workspace, cudaStream_t stream) {
    launch_quantize_k2048(x, workspace, stream);
    const Output output = gdn_output(qkv, z);
    const auto operands = fp8_a8_operands<Scale>(weight, workspace, x.ne[1]);
    const auto launch   = [&]<class Schedule>() {
        using S = Fp8ScheduleInstance<Schedule, kInputRows>;
        if constexpr (S::kTmaSwizzle)
            launch_fp8_a8_tma_mma<S>(operands, output, LinearIdentityEpilogue{}, stream,
                                     workspace.partials);
        else
            launch_fp8_a8_mma<S>(operands, output, LinearIdentityEpilogue{}, stream);
    };
    if (x.ne[1] <= 32) return launch.template operator()<Fp8A8T32R32K128>();
    if (x.ne[1] <= 64) return launch.template operator()<Fp8A8T64R128K256>();
    if (x.ne[1] <= 128) return launch.template operator()<Tma64x128>();
    if (x.ne[1] <= 192) return launch.template operator()<Tma192x128>();
    if (x.ne[1] > 384 && x.ne[1] <= 512) return launch.template operator()<MidBulk>();
    launch.template operator()<Bulk>();
}

std::size_t partial_capacity_bytes(std::int32_t) { return 0; }

void snapshot_fused(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                    const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                    const gdn_input::HistoryDestination& destination, Tensor& query, Tensor& key,
                    Tensor& value, Tensor& z, cudaStream_t stream) {
    fp8_gdn_snapshot_fused<kInputRows, Scale, kValueRows>(x, weight, conv_weight, conv_states,
                                                          valid_columns, destination, query, key,
                                                          value, z, stream);
}

void record_fused(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                  const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                  Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value, Tensor& z,
                  cudaStream_t stream) {
    fp8_gdn_record_fused<kInputRows, Scale, kValueRows>(x, weight, conv_weight, conv_states,
                                                        valid_columns, conv_record, query, key,
                                                        value, z, stream);
}

} // namespace

const Fp8GdnInputProfile kFp8GdnInputFp32K2048{
    QType::FP8_E4M3FN_ROW_FP32, kParentRows,    kInputRows, launch_a16,
    launch_a8,                  partial_capacity_bytes,     snapshot_fused,
    record_fused};

} // namespace ninfer::ops::detail
