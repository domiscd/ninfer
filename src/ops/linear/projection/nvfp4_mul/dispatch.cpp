#include "ops/linear/projection/nvfp4_mul/dispatch.h"

#include "core/platform.h"
#include "ops/linear/common/operands.h"
#include "ops/linear/kernels/nvfp4/nvfp4_a4_plan.h"
#include <cmath>
#include "ops/common/host/operands.h"

#include <array>
#include <stdexcept>

namespace ninfer::ops::detail {

namespace {
bool calibrated_mlp(int rows, int k, LinearPolicy policy) {
    return allows_a4(policy) && ((rows == 39936 && k == 6656) || (rows == 6656 && k == 19968));
}
} // namespace

Nvfp4MulRoute select_nvfp4_mul_route(int rows, int k, int tokens, LinearPolicy policy) {
    if (tokens <= 0 || !valid_linear_policy(policy))
        throw std::invalid_argument("NVFP4_MUL linear: invalid tokens or policy");
#if NINFER_TARGET_RTX5090
    if ((rows == 8960 && k == 1536) || (k == 6656 && (rows == 8704 || rows == 39936 || rows == 202112 ||
                       rows == 6144 || rows == 2048)) ||
        (rows == 6656 && (k == 4096 || k == 19968 || k == 33280)))
        return select_nvfp4_mul_blackwell(k, tokens);
#endif
#if NINFER_TARGET_SPARK
    struct Shape {
        int rows, k;
        Nvfp4MulRoute (*select)(int);
    };

    constexpr std::array shapes{
        Shape{8192, 1024, select_nvfp4_mul_n8192_k1024},
        Shape{1024, 4096, select_nvfp4_mul_n1024_k4096},
        Shape{4096, 4096, select_nvfp4_mul_n4096_k4096},
        Shape{20480, 4096, select_nvfp4_mul_n20480_k4096},
        Shape{4096, 10240, select_nvfp4_mul_n4096_k10240},
    };
    for (const auto& shape : shapes)
        if (shape.rows == rows && shape.k == k) return shape.select(tokens);
#endif
    throw std::invalid_argument("NVFP4_MUL linear: unsupported weight geometry");
}

std::size_t nvfp4_mul_linear_workspace_capacity_bytes(int rows, int k, LinearPolicy policy,
                                                      int first, int last) {
    if (first <= 0 || last < first)
        throw std::invalid_argument("NVFP4_MUL linear workspace: invalid token interval");
    (void)select_nvfp4_mul_route(rows, k, first, policy);
    (void)select_nvfp4_mul_route(rows, k, last, policy);
    if (calibrated_mlp(rows, k, policy)) return nvfp4_a4_workspace_capacity_bytes(last, k);
    return 0;
}

void nvfp4_mul_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                        MemoryArena* workspace, cudaStream_t stream) {
    (void)common::validate_nvfp4_mul_weight(weight, "NVFP4_MUL linear");
    const auto route = select_nvfp4_mul_route(weight.n, weight.k, x.ne[1], policy);
#if NINFER_TARGET_RTX5090
    if (calibrated_mlp(weight.n, weight.k, policy)) {
        const float scale = weight.input_scale;
        if (!workspace || !(scale > 0) || !std::isfinite(scale))
            throw std::invalid_argument("NVFP4_MUL A4 requires workspace and a finite input scale");
        auto scope = workspace->scope();
        const auto backing = workspace->alloc_bytes(
            nvfp4_a4_workspace_capacity_bytes(x.ne[1], weight.k), 256);
        validate_projection_scratch(x, weight, {&out, 1}, nullptr, backing, "NVFP4_MUL A4");
        MemoryArena local(backing);
        nvfp4_mul_a4(x, weight, out, allocate_nvfp4_a4_workspace(local, x.ne[1], weight.k), stream);
        return;
    }
#endif
    route.launch(x, weight, out, stream);
}

} // namespace ninfer::ops::detail
