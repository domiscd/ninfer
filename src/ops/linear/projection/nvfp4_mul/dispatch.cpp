#include "ops/linear/projection/nvfp4_mul/dispatch.h"
#include "ninfer/ops/packed_swiglu.h"

#include "core/platform.h"
#include "ops/linear/common/operands.h"
#include "ops/linear/kernels/nvfp4/nvfp4_a4_plan.h"
#include <cmath>
#include "ops/common/host/operands.h"

#include <array>
#include <cstdlib>
#include <stdexcept>

namespace ninfer::ops::detail {

namespace {
bool calibrated_mlp(int rows, int k, LinearPolicy policy) {
    return allows_a4(policy) && ((rows == 39936 && k == 6656) || (rows == 6656 && k == 19968));
}
// Experiment only. The A8 route covers launches wider than 128 columns, so with it a token's
// activations depend on how its prompt was cut and on what shares the launch, and the policy
// these projections carry admits A16 alone. Off, every width computes the same A16 result.
bool w4a8_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("NINFER_MUSE_W4A8");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}
bool w4a8_candidate(int rows, int k) {
    return (rows == 8704 && k == 6656) || (rows == 6656 && k == 4096);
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
#if NINFER_TARGET_RTX5090
    if (w4a8_enabled() && w4a8_candidate(rows, k) && last > 128)
        return nvfp4_w4a8_workspace_capacity_bytes_host(last, k);
#endif
    return 0;
}

void nvfp4_mul_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                        MemoryArena* workspace, cudaStream_t stream) {
    (void)common::validate_nvfp4_mul_weight(weight, "NVFP4_MUL linear");
    const auto route = select_nvfp4_mul_route(weight.n, weight.k, x.ne[1], policy);
#if NINFER_TARGET_RTX5090
    if (w4a8_enabled() && w4a8_candidate(weight.n, weight.k) && x.ne[1] > 128 &&
        workspace != nullptr) {
        nvfp4_mul_w4a8(x, weight, out, *workspace, stream);
        return;
    }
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

namespace ninfer::ops {

void packed_swiglu_linear(const Tensor& gate_up, Tensor& activated_scratch, const Weight& weight,
                          Tensor& out, LinearPolicy policy, MemoryArena& workspace,
                          CudaExecutionView execution) {
#if NINFER_TARGET_RTX5090
    if (weight.qtype == QType::NVFP4_MUL && allows_a4(policy) && weight.n == 6656 &&
        weight.k == 19968 && gate_up.dtype == DType::BF16 && gate_up.ne[0] == 2 * weight.k &&
        gate_up.ne[1] > 0 && gate_up.is_contiguous() && out.dtype == DType::BF16 &&
        out.ne[0] == weight.n && out.ne[1] == gate_up.ne[1] && out.is_contiguous() &&
        gate_up.device == execution.device() && out.device == execution.device() &&
        ((reinterpret_cast<std::uintptr_t>(gate_up.data) |
          reinterpret_cast<std::uintptr_t>(out.data)) &
         15U) == 0) {
        (void)common::validate_nvfp4_mul_weight(weight, "packed_swiglu_linear");
        const float scale = weight.input_scale;
        if (!(scale > 0) || !std::isfinite(scale))
            throw std::invalid_argument("packed_swiglu_linear: invalid NVFP4 input scale");
        namespace op        = common::operand;
        constexpr auto name = "packed_swiglu_linear";
        op::disjoint(op::range(gate_up, name), op::range(out, name), name);
        auto scope = workspace.scope();
        const auto backing = workspace.alloc_bytes(
            detail::nvfp4_a4_workspace_capacity_bytes(gate_up.ne[1], weight.k), 256);
        MemoryArena local(backing);
        detail::nvfp4_mul_packed_swiglu_a4(
            gate_up, weight, out,
            detail::allocate_nvfp4_a4_workspace(local, gate_up.ne[1], weight.k), execution.stream());
        return;
    }
#endif
    packed_swiglu(gate_up, activated_scratch, execution);
    linear(activated_scratch, weight, out, policy, workspace, execution);
}

std::size_t gate_up_swiglu_down_workspace_bytes(int tokens, int gate_up_k, int down_k) {
#if NINFER_TARGET_RTX5090
    if (tokens > 128 && gate_up_k == 6656 && down_k == 19968) {
        return detail::nvfp4_a4_workspace_capacity_bytes(tokens, gate_up_k) +
               detail::nvfp4_a4_workspace_capacity_bytes(tokens, down_k) + 512;
    }
#else
    (void)tokens;
    (void)gate_up_k;
    (void)down_k;
#endif
    return 0;
}

void gate_up_swiglu_down_linear(const Tensor& x, const Weight& w_gate_up, const Weight& w_down,
                                Tensor& out, MemoryArena& workspace, CudaExecutionView execution) {
#if NINFER_TARGET_RTX5090
    (void)common::validate_nvfp4_mul_weight(w_gate_up, "gate_up_swiglu_down_linear.gate_up");
    (void)common::validate_nvfp4_mul_weight(w_down, "gate_up_swiglu_down_linear.down");
    const float gu_scale = w_gate_up.input_scale;
    const float dn_scale = w_down.input_scale;
    if (!(gu_scale > 0) || !std::isfinite(gu_scale) || !(dn_scale > 0) || !std::isfinite(dn_scale))
        throw std::invalid_argument("gate_up_swiglu_down_linear: invalid NVFP4 input scale");
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16 || !x.is_contiguous() ||
        !out.is_contiguous() || x.ne[0] != w_gate_up.k || out.ne[0] != w_down.n ||
        out.ne[1] != x.ne[1] || x.device != execution.device() ||
        out.device != execution.device() ||
        ((reinterpret_cast<std::uintptr_t>(x.data) |
          reinterpret_cast<std::uintptr_t>(out.data)) &
         15U) != 0)
        throw std::invalid_argument("gate_up_swiglu_down_linear: invalid tensor operand");
    namespace op        = common::operand;
    constexpr auto name = "gate_up_swiglu_down_linear";
    op::disjoint(op::range(x, name), op::range(out, name), name);
    auto scope = workspace.scope();
    const auto gu_bytes = detail::nvfp4_a4_workspace_capacity_bytes(x.ne[1], w_gate_up.k);
    const auto dn_bytes = detail::nvfp4_a4_workspace_capacity_bytes(x.ne[1], w_down.k);
    const auto gu_back  = workspace.alloc_bytes(gu_bytes, 256);
    const auto dn_back  = workspace.alloc_bytes(dn_bytes, 256);
    MemoryArena gu_arena(gu_back);
    MemoryArena dn_arena(dn_back);
    detail::nvfp4_mul_gate_up_swiglu_down_a4(
        x, w_gate_up, w_down, out,
        detail::allocate_nvfp4_a4_workspace(gu_arena, x.ne[1], w_gate_up.k),
        detail::allocate_nvfp4_a4_workspace(dn_arena, x.ne[1], w_down.k), execution.stream());
#else
    (void)x;
    (void)w_gate_up;
    (void)w_down;
    (void)out;
    (void)workspace;
    (void)execution;
    throw std::invalid_argument("gate_up_swiglu_down_linear: unsupported target");
#endif
}

} // namespace ninfer::ops
