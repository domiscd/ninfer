#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_engine.h"

#include "ops/common/cuda/memory.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/kernels/bf16/bf16_template_launch.cuh"
#include "ops/linear/kernels/fp8/fp8_instances.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"
#include "ops/linear/swiglu/token_major_mma_epilogue.cuh"
#include "ops/moe/kernels/cuda/output.cuh"

#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {
namespace {

constexpr int H = Shape::hidden;
constexpr int I = Shape::intermediate;
constexpr int K = Shape::top_k;

// Fused shared-expert + deterministic K=8 routed-contribution output adapter for SharedA8Epilogue.
// Each epilogue thread owns 8 consecutive output rows [row .. row + 7] for one token, allowing
// single 128-bit coalesced vector loads of contributions_bf16[inv[j] * H + row] in fixed
// j = 0..K-1 order without an intermediate routed_sum buffer or non-deterministic atomics.
template <int Hidden, class Output, bool Bf16Contributions>
struct SharedRoutedOutput {
    Output output;
    const float* beta;
    const int* inverse;
    const float* alpha;
    const __nv_bfloat16* contrib_bf16;
    const float* contrib_f32;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        const std::int64_t index = static_cast<std::int64_t>(token) * Hidden + row;
        const bool live          = output.is_live(token);
        if (!live) {
            output.store(index, 0.0F, false);
            return;
        }
        float total = output.initial(index, true);
        if (inverse) {
            float routed = 0.0F;
#pragma unroll
            for (int j = 0; j < K; ++j) {
                const int a = token * K + j;
                const int c = inverse[a];
                if (c >= 0) {
                    const std::int64_t ci = static_cast<std::int64_t>(c) * Hidden + row;
                    const float contrib =
                        Bf16Contributions ? __bfloat162float(contrib_bf16[ci]) : contrib_f32[ci];
                    routed = fmaf(alpha[a], contrib, routed);
                }
            }
            total += routed;
        }
        output.store(index, fmaf(beta[token], value, total), true);
    }

    __device__ __forceinline__ void store_eight(int row, int token, const float* values) const {
        const std::int64_t index = static_cast<std::int64_t>(token) * Hidden + row;
        const bool live          = output.is_live(token);
        if (!live) {
            if constexpr (std::is_same_v<Output, BfloatResult>) {
                if (!output.add_residual) {
                    common::store_vec(output.data + index, make_uint4(0u, 0u, 0u, 0u));
                }
            } else {
                common::store_vec(output.data + index, make_float4(0.0F, 0.0F, 0.0F, 0.0F));
                common::store_vec(output.data + index + 4, make_float4(0.0F, 0.0F, 0.0F, 0.0F));
            }
            return;
        }

        float4 first{}, second{};
        if constexpr (std::is_same_v<Output, BfloatResult>) {
            if (output.add_residual) {
                const uint4 bits = common::load_vec<uint4>(output.data + index);
                const float2 a   = common::bf16x2_bits_to_float2(bits.x);
                const float2 b   = common::bf16x2_bits_to_float2(bits.y);
                const float2 c   = common::bf16x2_bits_to_float2(bits.z);
                const float2 d   = common::bf16x2_bits_to_float2(bits.w);
                first            = make_float4(a.x, a.y, b.x, b.y);
                second           = make_float4(c.x, c.y, d.x, d.y);
            }
        }

        if (inverse) {
            float4 routed0{}, routed1{};
#pragma unroll
            for (int j = 0; j < K; ++j) {
                const int a = token * K + j;
                const int c = inverse[a];
                if (c < 0) continue;
                const float wj        = alpha[a];
                const std::int64_t ci = static_cast<std::int64_t>(c) * Hidden + row;
                if constexpr (Bf16Contributions) {
                    const uint4 cb = common::streaming_load(
                        reinterpret_cast<const uint4*>(contrib_bf16 + ci));
                    const float2 p0 = common::bf16x2_bits_to_float2(cb.x);
                    const float2 p1 = common::bf16x2_bits_to_float2(cb.y);
                    const float2 p2 = common::bf16x2_bits_to_float2(cb.z);
                    const float2 p3 = common::bf16x2_bits_to_float2(cb.w);
                    routed0.x       = fmaf(wj, p0.x, routed0.x);
                    routed0.y       = fmaf(wj, p0.y, routed0.y);
                    routed0.z       = fmaf(wj, p1.x, routed0.z);
                    routed0.w       = fmaf(wj, p1.y, routed0.w);
                    routed1.x       = fmaf(wj, p2.x, routed1.x);
                    routed1.y       = fmaf(wj, p2.y, routed1.y);
                    routed1.z       = fmaf(wj, p3.x, routed1.z);
                    routed1.w       = fmaf(wj, p3.y, routed1.w);
                } else {
                    const uint4 b0 = common::streaming_load(
                        reinterpret_cast<const uint4*>(contrib_f32 + ci));
                    const uint4 b1 = common::streaming_load(
                        reinterpret_cast<const uint4*>(contrib_f32 + ci + 4));
                    routed0.x = fmaf(wj, __uint_as_float(b0.x), routed0.x);
                    routed0.y = fmaf(wj, __uint_as_float(b0.y), routed0.y);
                    routed0.z = fmaf(wj, __uint_as_float(b0.z), routed0.z);
                    routed0.w = fmaf(wj, __uint_as_float(b0.w), routed0.w);
                    routed1.x = fmaf(wj, __uint_as_float(b1.x), routed1.x);
                    routed1.y = fmaf(wj, __uint_as_float(b1.y), routed1.y);
                    routed1.z = fmaf(wj, __uint_as_float(b1.z), routed1.z);
                    routed1.w = fmaf(wj, __uint_as_float(b1.w), routed1.w);
                }
            }
            first.x += routed0.x;
            first.y += routed0.y;
            first.z += routed0.z;
            first.w += routed0.w;
            second.x += routed1.x;
            second.y += routed1.y;
            second.z += routed1.z;
            second.w += routed1.w;
        }

        const float weight = beta[token];
        const float4 part0 = common::load_vec<float4>(values);
        const float4 part1 = common::load_vec<float4>(values + 4);
        first              = make_float4(fmaf(weight, part0.x, first.x),
                                         fmaf(weight, part0.y, first.y),
                                         fmaf(weight, part0.z, first.z),
                                         fmaf(weight, part0.w, first.w));
        second             = make_float4(fmaf(weight, part1.x, second.x),
                                         fmaf(weight, part1.y, second.y),
                                         fmaf(weight, part1.z, second.z),
                                         fmaf(weight, part1.w, second.w));

        if constexpr (std::is_same_v<Output, BfloatResult>) {
            common::store_vec(output.data + index,
                              make_uint4(common::pack_bf16x2(first.x, first.y),
                                         common::pack_bf16x2(first.z, first.w),
                                         common::pack_bf16x2(second.x, second.y),
                                         common::pack_bf16x2(second.z, second.w)));
        } else {
            common::store_vec(output.data + index, first);
            common::store_vec(output.data + index + 4, second);
        }
    }
};

struct SharedA8Epilogue {
    template <class S>
    static constexpr int kSharedBytes = S::kBlockTokens * (S::kBlockRows + 8) * sizeof(float);

    template <class S, bool Full, class Output>
    __device__ __forceinline__ void
    finish_tile(Output output, unsigned char* scratch, float (&acc)[S::kMmaTokens][S::kMmaRows][4],
                int row_begin, int token_begin, int, int token_end) const {
        constexpr int producers = [] {
            if constexpr (requires { S::kProducerThreads; })
                return S::kProducerThreads;
            else
                return 0;
        }();
        constexpr int threads = S::kThreads - producers;
        constexpr int stride  = S::kBlockRows + 8;
        const int tid = static_cast<int>(threadIdx.x) - producers;
        const int warp = tid / 32, lane = tid % 32;
        const int token        = (warp / S::kWarpsRows) * S::kWarpTokens + lane / 4;
        const int row          = (warp % S::kWarpsRows) * S::kWarpRows + 2 * (lane & 3);
        const auto synchronize = [] {
            if constexpr (producers)
                asm volatile("bar.sync 1, %0;" : : "r"(threads) : "memory");
            else
                __syncthreads();
        };
        auto* tile = reinterpret_cast<float*>(scratch);
        // Transpose FP32 fragments into SMEM so each epilogue thread handles 8 contiguous rows.
#pragma unroll
        for (int n = 0; n < S::kMmaTokens; ++n) {
            const int t = token + n * 16;
#pragma unroll
            for (int m = 0; m < S::kMmaRows; ++m) {
                const int r = row + m * 8;
                *reinterpret_cast<float2*>(tile + t * stride + r) =
                    make_float2(acc[n][m][0], acc[n][m][1]);
                *reinterpret_cast<float2*>(tile + (t + 8) * stride + r) =
                    make_float2(acc[n][m][2], acc[n][m][3]);
            }
        }
        synchronize();
        constexpr int vectors = S::kBlockRows / 8;
        for (int item = tid; item < S::kBlockTokens * vectors; item += threads) {
            const int t = item / vectors;
            const int r = (item % vectors) * 8;
            if (Full || token_begin + t < token_end) {
                output.store_eight(row_begin + r, token_begin + t, tile + t * stride + r);
            }
        }
    }
};

template <int Rows, int Tokens, int Depth, int WarpRows, int WarpTokens, int Stages>
void launch_router_tma_tile(const Bf16A16Operands& p, LinearFloatTileOutput<Shape::score_rows> out,
                            cudaStream_t stream) {
    using Tile =
        Bf16ScheduleInstance<Bf16RowTailSchedule<Bf16A16TmaMmaSchedule<
                                 Rows, Tokens, Depth, WarpRows, WarpTokens, Stages>>,
                             H>;
    launch_bf16_a16_tma_mma<Tile>(p, out, LinearIdentityEpilogue{}, stream);
}

template <class Scale>
void launch_shared_a8_gate_impl(const Weight& w, Fp8A8Workspace quantized, LinearBf16Output out,
                                int tokens, cudaStream_t stream) {
    const auto p = fp8_a8_operands<Scale>(w, quantized, tokens);
    if (tokens <= 64) {
        using S = Fp8ScheduleInstance<Fp8A8T16R64K128, H>;
        launch_fp8_a8_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream,
                             SwiGluTokenMajorMmaRows<S>{});
    } else if (tokens <= 256) {
        using S = Fp8ScheduleInstance<Fp8A8TmaMmaSchedule<32, 64, 128, 2, 2, 2, 2>, H>;
        launch_fp8_a8_tma_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, nullptr,
                                 SwiGluTokenMajorMmaRows<S>{});
    } else if (tokens <= 512) {
        using S = Fp8ScheduleInstance<Fp8A8TmaMmaSchedule<64, 64, 128, 2, 4, 2, 2>, H>;
        launch_fp8_a8_tma_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, nullptr,
                                 SwiGluTokenMajorMmaRows<S>{});
    } else if (tokens < 2048) {
        using S = Fp8ScheduleInstance<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2>, H>;
        launch_fp8_a8_tma_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, nullptr,
                                 SwiGluTokenMajorMmaRows<S>{});
    } else {
        using S = Fp8ScheduleInstance<Fp8A8TmaMmaSchedule<128, 128, 128, 4, 4, 2, 1>, H>;
        launch_fp8_a8_tma_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, nullptr,
                                 SwiGluTokenMajorMmaRows<S>{});
    }
}

template <class Scale, bool Bf16Contributions, class Output>
void launch_shared_a8_down_impl(const Weight& w, Fp8A8Workspace quantized,
                                SharedRoutedOutput<H, Output, Bf16Contributions> out, int tokens,
                                cudaStream_t stream) {
    const auto p = fp8_a8_operands<Scale>(w, quantized, tokens);
    if (tokens <= 64) {
        using S = Fp8ScheduleInstance<Fp8A8T16R64K128, I>;
        launch_fp8_a8_mma<S>(p, out, SharedA8Epilogue{}, stream);
    } else if (tokens <= 256) {
        using S = Fp8ScheduleInstance<Fp8A8TmaMmaSchedule<32, 64, 128, 1, 4, 2, 2>, I>;
        launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
    } else {
        using S = Fp8ScheduleInstance<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2>, I>;
        launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
    }
}

} // namespace

void launch_wide_router_tma(const Tensor& x, const Weight& control, float* scores,
                            cudaStream_t stream) {
    const auto p = bf16_a16_operands(x, control);
    const LinearFloatTileOutput<Shape::score_rows> out{scores, 0, 0};
    // Every schedule uses fixed linear K-order mma_bf16 (no split-K) so router scores remain
    // bit-exact invariant across all widths (T=17..8192) while saturating SMs at T<=256
    // (16x8 -> 136/272 CTAs @ T=64/128; 16x16 -> 272 CTAs @ T=256 vs 40 CTAs for 64x32).
    if (p.tokens <= 128) {
        launch_router_tma_tile<16, 8, 128, 16, 8, 3>(p, out, stream);
        return;
    }
    if (p.tokens <= 256) {
        launch_router_tma_tile<16, 16, 128, 16, 16, 3>(p, out, stream);
        return;
    }
    if (p.tokens <= 1024) {
        launch_router_tma_tile<64, 32, 128, 32, 16, 3>(p, out, stream);
    } else if (p.tokens <= 2048) {
        launch_router_tma_tile<64, 64, 64, 16, 16, 5>(p, out, stream);
    } else if (p.tokens <= 3072) {
        launch_router_tma_tile<64, 96, 64, 16, 24, 3>(p, out, stream);
    } else {
        launch_router_tma_tile<48, 160, 64, 16, 40, 3>(p, out, stream);
    }
}

void launch_shared_a8_gate(const Tensor& x, const ScaledSwiGLUTerm& term, const Storage& s,
                           CudaExecutionView execution) {
    const auto stream = execution.stream();
    const auto& w     = term.weights.gate_up.weight;
    launch_fp8_a8_quantize(x, w, s.shared_quantized, stream);
    const LinearBf16Output out{static_cast<__nv_bfloat16*>(s.shared_product.data), I};
    if (w.qtype == QType::FP8_E4M3FN_ROW_BF16) {
        launch_shared_a8_gate_impl<__nv_bfloat16>(w, s.shared_quantized, out, x.ne[1], stream);
    } else if (w.qtype == QType::FP8_E4M3FN_ROW_FP32) {
        launch_shared_a8_gate_impl<float>(w, s.shared_quantized, out, x.ne[1], stream);
    } else {
        throw std::logic_error("nvfp4_h2048: shared A8 gate requires row-scaled FP8 weight");
    }
}

void launch_shared_a8_down(const Tensor& x, const ScaledSwiGLUTerm& term,
                           const ExpertRoutes& routes, MoeEpilogue mode, Tensor& destination,
                           const Storage& s, TokenValidity validity, bool bf16_contributions,
                           bool has_routed, CudaExecutionView execution) {
    const auto stream = execution.stream();
    const auto& w     = term.weights.down.weight;
    const auto* beta  = static_cast<const float*>(term.coefficients.data);
    const int* inv    = has_routed ? s.groups.inverse : nullptr;
    const auto* alpha = has_routed ? static_cast<const float*>(routes.coefficients.data) : nullptr;
    launch_fp8_a8_quantize(s.shared_product, w, s.shared_quantized, stream);
    with_output(
        destination, mode,
        [&](auto result) {
            const auto dispatch_scale = [&]<bool Bf16>() {
                const SharedRoutedOutput<H, decltype(result), Bf16> out{
                    result, beta, inv, alpha, s.contributions_bf16, s.contributions};
                if (w.qtype == QType::FP8_E4M3FN_ROW_BF16) {
                    launch_shared_a8_down_impl<__nv_bfloat16, Bf16>(w, s.shared_quantized, out,
                                                                    x.ne[1], stream);
                } else if (w.qtype == QType::FP8_E4M3FN_ROW_FP32) {
                    launch_shared_a8_down_impl<float, Bf16>(w, s.shared_quantized, out, x.ne[1],
                                                            stream);
                } else {
                    throw std::logic_error(
                        "nvfp4_h2048: shared A8 down requires row-scaled FP8 weight");
                }
            };
            if (bf16_contributions) {
                dispatch_scale.template operator()<true>();
            } else {
                dispatch_scale.template operator()<false>();
            }
        },
        validity);
}

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048
