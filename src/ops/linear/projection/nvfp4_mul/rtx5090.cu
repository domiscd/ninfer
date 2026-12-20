#include "ops/linear/kernels/nvfp4/nvfp4_a4_quantize.cuh"
#include "ops/linear/projection/nvfp4_mul/dispatch.h"
#include "ops/linear/projection/nvfp4_mul/launch.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_a16_warp.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_a4_mma.cuh"

namespace ninfer::ops::detail {
namespace {

template <int K, int Columns>
void narrow(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const auto p   = nvfp4_mul_a16_operands(x, w);
    using Geometry = Nvfp4ScheduleInstance<Nvfp4ActivationGeometry<K>, K, Columns>;
    validate_nvfp4_operands<Geometry>(p);
    auto* dst = static_cast<__nv_bfloat16*>(out.data);
    if (p.rows >= 16384 && (p.rows % 64) == 0) {
        nvfp4_a16_warp_kernel<K, Columns, 4, 4, 2>
            <<<p.rows / 64, 128, 0, stream>>>(p, dst);
    } else if (p.rows >= 6144 && (p.rows % 32) == 0) {
        nvfp4_a16_warp_kernel<K, Columns, 4, 2, 3>
            <<<p.rows / 32, 64, 0, stream>>>(p, dst);
    } else {
        constexpr int stages = Columns == 8 ? 5 : 4;
        nvfp4_a16_warp_kernel<K, Columns, stages, 1, 4>
            <<<p.rows / 16, 32, 0, stream>>>(p, dst);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int K>
Nvfp4MulRoute a16(int tokens) {
    // Preserve the MMA K order across compact rows, verification and packed prefill.
    using Medium = Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2, Cache::cg, Cache::cg,
                                       Nvfp4MmaFragmentPipeline::PingPong, true, 0, true>;
    using Wide   = Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>;
    if (tokens <= 8) return {narrow<K, 8>, true};
    if (tokens <= 16) return {narrow<K, 16>, true};
    if (tokens <= 32) return {nvfp4_mul_linear_mma<Nvfp4ScheduleInstance<Medium, K>>, true};
    return {nvfp4_mul_linear_mma<Nvfp4ScheduleInstance<Wide, K>>, true};
}

template <int K, class Schedule>
void a4(const Tensor& x, const Weight& w, Tensor& out, Nvfp4A4Workspace scratch,
        cudaStream_t stream) {
    // Retain both FP32 division boundaries of the ModelOpt multiplier codec.
    constexpr auto layout = Nvfp4ScaleLayout::RowMajor;
    constexpr int threads = 256;
    const int groups      = (K / 16) * x.ne[1];
    nvfp4_a4_quantize_kernel<Nvfp4ActivationGeometry<K>, threads, layout, __nv_bfloat16, false,
                             true><<<(groups + threads - 1) / threads, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), scratch.codes, scratch.scales, x.ne[1], x.ne[1],
        w.input_scale);
    CUDA_CHECK(cudaGetLastError());
    Nvfp4A4Operands operands{scratch.codes,
                             scratch.scales,
                             static_cast<const uint8_t*>(w.qdata),
                             static_cast<const uint8_t*>(w.scales),
                             w.n,
                             w.k,
                             x.ne[1],
                             w.input_scale * w.weight_scale,
                             layout};
    launch_nvfp4_a4_mma<Nvfp4ScheduleInstance<Schedule, K>>(
        operands, LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
        LinearIdentityEpilogue{}, stream);
}
} // namespace

Nvfp4MulRoute select_nvfp4_mul_blackwell(int k, int tokens) {
    switch (k) {
    case 1536:
        return a16<1536>(tokens);
    case 4096:
        return a16<4096>(tokens);
    case 6656:
        return a16<6656>(tokens);
    case 19968:
        return a16<19968>(tokens);
    case 33280:
        return a16<33280>(tokens);
    default:
        throw std::invalid_argument("NVFP4_MUL linear: unsupported input width");
    }
}

void nvfp4_mul_a4(const Tensor& x, const Weight& w, Tensor& out, Nvfp4A4Workspace scratch,
                  cudaStream_t stream) {
    if (w.k == 6656) {
        if (x.ne[1] <= 16)
            return a4<6656, Nvfp4A4MmaSchedule<16, 64, 512, 1, 8, 3, 1>>(x, w, out, scratch,
                                                                         stream);
        if (x.ne[1] <= 32)
            return a4<6656, Nvfp4A4MmaSchedule<32, 64, 512, 2, 4, 3, 1>>(x, w, out, scratch,
                                                                         stream);
        return a4<6656, Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>>(x, w, out, scratch, stream);
    }
    if (w.k == 19968) {
        // N=6656: BlockRows=32 produces 208 CTAs so all 188 SMs stay active.
        if (x.ne[1] <= 16)
            return a4<19968, Nvfp4A4MmaSchedule<16, 32, 512, 1, 4, 3, 2>>(x, w, out, scratch,
                                                                          stream);
        if (x.ne[1] <= 32)
            return a4<19968, Nvfp4A4MmaSchedule<32, 32, 512, 2, 4, 3, 1>>(x, w, out, scratch,
                                                                          stream);
        return a4<19968, Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>>(x, w, out, scratch, stream);
    }
    throw std::invalid_argument("NVFP4_MUL A4: unsupported input width");
}
} // namespace ninfer::ops::detail
