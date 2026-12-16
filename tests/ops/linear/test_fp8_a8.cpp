#include "core/weight.h"
#include "core/platform.h"
#include "core/device.h"
#include "ops/linear/linear_test_common.h"
#include "ops/linear/kernels/fp8/fp8_a8_plan.h"
#include "ops/op_tester.h"
#include "ops/float_codec.h"

#include <cuda_runtime.h>

#include <vector>
#include <array>
#include <cmath>
#include <exception>
#include <iostream>

namespace {

using namespace ninfer;
using namespace ninfer::test::linear;

int run_fp8_a8_quantize(std::int32_t k, int tokens) {
    std::vector<float> values(static_cast<std::size_t>(k) * tokens);
    for (int token = 0; token < tokens; ++token) {
        for (int column = 0; column < k; ++column) {
            float value = ((column * 3 + token * 5) % 17 - 8) * (1.0f / 32.0f);
            if (column == 0) value = token == 0 ? 0.0f : 1000.0f;
            if (column == 1) value = -value;
            values[static_cast<std::size_t>(token) * k + column] = value;
        }
    }
    const auto words = ninfer::test::bf16_words(values);
    std::vector<float> decoded(words.size());
    for (std::size_t i = 0; i < words.size(); ++i)
        decoded[i] = ninfer::test::bf16_to_f32(words[i]);

    void* input = nullptr;
    std::uint8_t* codes = nullptr;
    float* scales = nullptr;
    CUDA_CHECK(cudaMalloc(&input, words.size() * sizeof(std::uint16_t)));
    CUDA_CHECK(cudaMalloc(&codes, words.size()));
    CUDA_CHECK(cudaMalloc(&scales, static_cast<std::size_t>(tokens) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(input, words.data(), words.size() * sizeof(std::uint16_t),
                          cudaMemcpyHostToDevice));

    Tensor x;
    x.data  = input;
    x.ne[0] = k;
    x.ne[1] = tokens;
    Weight weight;
    weight.k = k;
    ninfer::ops::detail::launch_fp8_a8_quantize(
        x, weight, {codes, scales, nullptr}, cudaStreamPerThread);
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));

    std::vector<std::uint8_t> got_codes(words.size());
    std::vector<float> got_scales(static_cast<std::size_t>(tokens));
    CUDA_CHECK(cudaMemcpy(got_codes.data(), codes, got_codes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_scales.data(), scales, got_scales.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    cudaFree(input);
    cudaFree(codes);
    cudaFree(scales);

    int failures = 0;
    for (int token = 0; token < tokens; ++token) {
        float maximum = 0.0f;
        const auto base = static_cast<std::size_t>(token) * k;
        for (int column = 0; column < k; ++column)
            maximum = std::fmax(maximum, std::fabs(decoded[base + column]));
        const float scale = maximum > 0.0f ? maximum / 448.0f : 0.0f;
        if (got_scales[static_cast<std::size_t>(token)] != scale) {
            std::cerr << "FP8 A8 quantize scale mismatch K=" << k << " T=" << token << '\n';
            ++failures;
        }
        const float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
        for (int column = 0; column < k; ++column) {
            const auto expected = ninfer::test::float_codec::encode_e4m3fn_rne_satfinite(
                decoded[base + column] * inverse);
            if (got_codes[base + column] != expected) {
                std::cerr << "FP8 A8 quantize code mismatch K=" << k << " column=" << column
                          << '\n';
                ++failures;
                break;
            }
        }
    }
    return failures;
}

int run_fp8_a8() {
    constexpr std::array attn_decode_invocations{
        Invocation{4, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{16, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    int failures =
        run_shape("FP8_A16", ActivationCompute::A16, make_fp8_weight,
                  {14336, 5120, 827U, Comparison::Sampled, true, attn_decode_invocations});
    constexpr std::array attn_invocations{
        Invocation{17, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{64, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{128, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1023, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1024, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    failures += run_shape("FP8_A8", ActivationCompute::A8, make_fp8_weight,
                          {14336, 5120, 829U, Comparison::Sampled, true, attn_invocations});
    constexpr std::array attn_bulk_invocations{
        Invocation{129, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{192, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{193, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{288, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{289, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{385, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{512, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{513, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1025, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
    };
    failures += run_shape("FP8_A8", ActivationCompute::A8, make_fp8_weight,
                          {14336, 5120, 833U, Comparison::Sampled, true, attn_bulk_invocations});
    constexpr std::array gdn_decode_invocations{
        Invocation{1, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{4, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{8, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{16, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    failures += run_shape("FP8_A16", ActivationCompute::A16, make_fp8_weight,
                          {16384, 5120, 837U, Comparison::Sampled, true, gdn_decode_invocations});
    constexpr std::array gdn_invocations{
        Invocation{17, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1024, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    failures += run_shape("FP8_A8", ActivationCompute::A8, make_fp8_weight,
                          {16384, 5120, 839U, Comparison::Sampled, true, gdn_invocations});
    constexpr std::array gdn_bulk_invocations{
        Invocation{128, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{129, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{192, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{193, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{256, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{257, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{384, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{385, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{512, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{513, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1025, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
    };
    failures += run_shape("FP8_A8", ActivationCompute::A8, make_fp8_weight,
                          {16384, 5120, 841U, Comparison::Sampled, true, gdn_bulk_invocations});
    constexpr std::array mlp_decode_invocations{
        Invocation{1, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{2, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{3, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{4, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
    };
    failures += run_shape("FP8_A16", ActivationCompute::A16, make_fp8_weight,
                          {34816, 5120, 851U, Comparison::Sampled, true, mlp_decode_invocations});
    constexpr std::array mlp_invocations{
        Invocation{5, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{128, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1024, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    failures += run_shape("FP8_A8", ActivationCompute::A8, make_fp8_weight,
                          {34816, 5120, 853U, Comparison::Sampled, true, mlp_invocations});

    constexpr std::array mlp_bulk_invocations{
        Invocation{129, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{192, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{193, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{256, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{257, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{511, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{512, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{513, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{1025, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{2048, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    failures += run_shape("FP8_A8", ActivationCompute::A8, make_fp8_weight,
                          {34816, 5120, 863U, Comparison::Sampled, true, mlp_bulk_invocations});

    constexpr std::array residual6144_decode_invocations{
        Invocation{4, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{8, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{16, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    failures += run_shape(
        "FP8_A16", ActivationCompute::A16, make_fp8_weight,
        {5120, 6144, 855U, Comparison::Sampled, true, residual6144_decode_invocations});
    constexpr std::array residual6144_invocations{
        Invocation{17, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{64, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{128, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{129, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{192, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{193, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{256, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{257, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{512, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{513, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{768, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{769, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1024, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1025, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
    };
    failures += run_shape("FP8_A8", ActivationCompute::A8, make_fp8_weight,
                          {5120, 6144, 857U, Comparison::Sampled, true, residual6144_invocations});
    constexpr std::array residual17408_decode_invocations{
        Invocation{4, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{8, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{16, CallForm::Policy, ops::LinearPolicy::AllowA8},
    };
    failures += run_shape(
        "FP8_A16", ActivationCompute::A16, make_fp8_weight,
        {5120, 17408, 867U, Comparison::Sampled, true, residual17408_decode_invocations});
    constexpr std::array residual17408_invocations{
        Invocation{17, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{48, CallForm::Policy, ops::LinearPolicy::AllowA4},
        Invocation{64, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{65, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{128, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{129, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{256, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{257, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{384, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{385, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{512, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{513, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        Invocation{768, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{769, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1024, CallForm::Policy, ops::LinearPolicy::AllowA8},
        Invocation{1025, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
    };
    failures += run_shape(
        "FP8_A8", ActivationCompute::A8, make_fp8_weight,
        {5120, 17408, 859U, Comparison::Sampled, true, residual17408_invocations});

    struct Problem {
        std::int32_t rows;
        std::int32_t input_rows;
        bool a8_at_one;
        bool a8_at_two;
    };

    for (const Problem problem :
         {Problem{14336, 5120, false, false}, Problem{16384, 5120, false, false},
          Problem{34816, 5120, false, false}, Problem{5120, 6144, false, false},
          Problem{5120, 17408, false, false}}) {
        const std::size_t one = ops::linear_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16, problem.rows, problem.input_rows,
            ops::LinearPolicy::AllowA8, 1, 1);
        const std::size_t two = ops::linear_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16, problem.rows, problem.input_rows,
            ops::LinearPolicy::AllowA8, 2, 2);
        const std::size_t forty_eight = ops::linear_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16, problem.rows, problem.input_rows,
            ops::LinearPolicy::AllowA8, 48, 48);
        const std::size_t early_interval = ops::linear_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16, problem.rows, problem.input_rows,
            ops::LinearPolicy::AllowA8, 2, 4);
        const std::size_t hot_interval = ops::linear_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16, problem.rows, problem.input_rows,
            ops::LinearPolicy::AllowA8, 1, 48);
        const std::size_t exact_1024 = ops::linear_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16, problem.rows, problem.input_rows,
            ops::LinearPolicy::AllowA8, 1024, 1024);
        const std::size_t exact_1048 = ops::linear_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16, problem.rows, problem.input_rows,
            ops::LinearPolicy::AllowA8, 1048, 1048);
        const std::size_t spanning = ops::linear_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16, problem.rows, problem.input_rows,
            ops::LinearPolicy::AllowA8, 1000, 1048);
        const std::size_t a16 = ops::linear_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16, problem.rows, problem.input_rows,
            ops::LinearPolicy::A16Only, 1, 2048);
        if ((one != 0) != problem.a8_at_one || (two != 0) != problem.a8_at_two ||
            early_interval != 0 || forty_eight <= two || hot_interval != forty_eight ||
            exact_1024 <= forty_eight || exact_1048 <= exact_1024 || spanning != exact_1048 ||
            a16 != 0) {
            std::cerr << "FP8 A8 workspace interval contract mismatch for N=" << problem.rows
                      << " K=" << problem.input_rows << '\n';
            ++failures;
        }
    }
    return failures;
}

} // namespace

#if NINFER_TARGET_RTX5090
int run_fp8_a8_rtx5090() {
    const std::vector<Invocation> a8{{16, CallForm::Policy, ops::LinearPolicy::AllowA8},
                                     {17, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
                                     {32, CallForm::Policy, ops::LinearPolicy::AllowA8},
                                     {64, CallForm::Policy, ops::LinearPolicy::AllowA4},
                                     {128, CallForm::Policy, ops::LinearPolicy::AllowA8},
                                     {129, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
                                     {1536, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
                                     {512, CallForm::Policy, ops::LinearPolicy::AllowA8},
                                     {1024, CallForm::Policy, ops::LinearPolicy::AllowA8},
                                     {2048, CallForm::Policy, ops::LinearPolicy::AllowA8}};
    int failures = run_shape("FP8_A8", ActivationCompute::A8, make_fp8_weight,
                             {14976, 5120, 863U, Comparison::Sampled, true, a8});
    const std::vector<Invocation> tail{{257, CallForm::Policy, ops::LinearPolicy::AllowA8, true}};
    failures += run_shape("FP8_A8 K tail", ActivationCompute::A8, make_fp8_weight,
                          {14976, 5120, 865U, Comparison::Sampled, true, tail,
                           ActivationPattern::KTail});
    const std::vector<Invocation> stem_a8{
        {16, CallForm::Policy, ops::LinearPolicy::AllowA8},
        {17, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        {32, CallForm::Policy, ops::LinearPolicy::AllowA8},
        {64, CallForm::Policy, ops::LinearPolicy::AllowA4},
        {128, CallForm::Policy, ops::LinearPolicy::AllowA8},
        {129, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        {512, CallForm::Policy, ops::LinearPolicy::AllowA8},
        {513, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        {2048, CallForm::Policy, ops::LinearPolicy::AllowA8},
        {4096, CallForm::Policy, ops::LinearPolicy::AllowA8, true}};
    failures += run_shape("FP8_A8", ActivationCompute::A8, make_fp8_weight,
                          {5120, 5120, 877U, Comparison::Sampled, true, stem_a8});
    const std::vector<Invocation> stem_tail{
        {2052, CallForm::Policy, ops::LinearPolicy::AllowA8, true}};
    failures += run_shape("FP8_A8 K tail", ActivationCompute::A8, make_fp8_weight,
                          {5120, 5120, 879U, Comparison::Sampled, true, stem_tail,
                           ActivationPattern::KTail});
    const std::vector<Invocation> qwen4_out_a16{
        {1, CallForm::Policy, ops::LinearPolicy::AllowA8},
        {8, CallForm::Policy, ops::LinearPolicy::AllowA8},
        {24, CallForm::Policy, ops::LinearPolicy::AllowA8, true}};
    failures += run_shape("FP8_A16", ActivationCompute::A16, make_fp8_weight,
                          {2048, 4096, 881U, Comparison::Sampled, true, qwen4_out_a16});
    const std::vector<Invocation> qwen4_out_a8{
        {25, CallForm::Policy, ops::LinearPolicy::AllowA8, true},
        {64, CallForm::Policy, ops::LinearPolicy::AllowA8},
        {65, CallForm::Policy, ops::LinearPolicy::AllowA8},
        {320, CallForm::Policy, ops::LinearPolicy::AllowA8},
        {640, CallForm::Policy, ops::LinearPolicy::AllowA8},
        {1792, CallForm::Policy, ops::LinearPolicy::AllowA8},
        {2560, CallForm::Policy, ops::LinearPolicy::AllowA8},
        {4096, CallForm::Policy, ops::LinearPolicy::AllowA8, true}};
    failures += run_shape("FP8_A8", ActivationCompute::A8, make_fp8_weight,
                          {2048, 4096, 885U, Comparison::Sampled, true, qwen4_out_a8});
    return failures;
}
#endif

int main() {
    return ninfer::test::linear_common::run_test_main("FP8 A8 Linear", [] {
        int failures = run_fp8_a8_quantize(2048, 2);
        failures += run_fp8_a8_quantize(8192, 1);
        failures += run_fp8_a8_quantize(4096, 1);
        failures += run_fp8_a8();
#if NINFER_TARGET_RTX5090
        failures += run_fp8_a8_rtx5090();
#endif
        return failures;
    });
}
