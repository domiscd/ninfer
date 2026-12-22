#include "ninfer/ops/linear.h"
#include "ninfer/ops/packed_swiglu.h"
#include "ops/common/host/operands.h"
#include "ops/linear/arc_b70/common.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {

void packed_swiglu_linear(const Tensor& gate_up, Tensor& activated_scratch, const Weight& weight,
                          Tensor& out, LinearPolicy policy, MemoryArena& workspace,
                          CudaExecutionView execution) {
    namespace op        = common::operand;
    constexpr auto name = "packed_swiglu_linear";
    const int total_t   = out.ne[1];
    if (valid_linear_policy(policy) && allows_a8(policy) &&
        (weight.qtype == QType::Q4_G64_FP16 || weight.qtype == QType::Q8_G32_FP16) &&
        weight.n > 0 && weight.k > 0 && (weight.k % 2) == 0 && total_t >= 5) {
        if (weight.device != execution.device() || workspace.device() != execution.device()) {
            throw std::invalid_argument("packed_swiglu_linear: operand device mismatch");
        }
        op::tensor(gate_up, DType::BF16, {2 * weight.k, total_t}, 2, name, "gate_up",
                   execution.device());
        op::tensor(activated_scratch, DType::BF16, {weight.k, total_t}, 16, name, "activated",
                   execution.device());
        op::tensor(out, DType::BF16, {weight.n, total_t}, 16, name, "output", execution.device());
        op::disjoint(op::range(gate_up, name), op::range(activated_scratch, name), name);
        op::disjoint(op::range(gate_up, name), op::range(out, name), name);
        op::disjoint(op::range(activated_scratch, name), op::range(out, name), name);

        const auto dispatch_chunk = [&](const Tensor& gu_t, Tensor& out_t) {
            if (weight.qtype == QType::Q4_G64_FP16) {
                arc_b70_linear::q4_g64_dispatch_fused_swiglu(gu_t, weight, out_t, workspace,
                                                             execution);
            } else {
                arc_b70_linear::q8_g32_dispatch_fused_swiglu(gu_t, weight, out_t, workspace,
                                                             execution);
            }
        };

        if (total_t <= arc_b70_linear::kMaxScratchTokens) {
            dispatch_chunk(gate_up, out);
            return;
        }

        const auto* gu_bytes = static_cast<const std::byte*>(gate_up.data);
        auto* out_bytes      = static_cast<std::byte*>(out.data);
        const std::size_t gu_col_stride =
            static_cast<std::size_t>(2) * static_cast<std::size_t>(weight.k) *
            sizeof(std::uint16_t);
        const std::size_t out_col_stride =
            static_cast<std::size_t>(weight.n) * sizeof(std::uint16_t);
        for (int col = 0; col < total_t;) {
            const int chunk = arc_b70_linear::next_token_chunk(
                total_t - col, arc_b70_linear::kMaxScratchTokens);
            Tensor gu_slice(
                const_cast<std::byte*>(gu_bytes + static_cast<std::size_t>(col) * gu_col_stride),
                gate_up.device, DType::BF16, {2 * weight.k, chunk});
            Tensor out_slice(out_bytes + static_cast<std::size_t>(col) * out_col_stride,
                             out.device, DType::BF16, {weight.n, chunk});
            dispatch_chunk(gu_slice, out_slice);
            col += chunk;
        }
        return;
    }

    packed_swiglu(gate_up, activated_scratch, execution);
    linear(activated_scratch, weight, out, policy, workspace, execution);
}

void gate_up_swiglu_down_linear(const Tensor& x, const Weight& w_gate_up, const Weight& w_down,
                                Tensor& out, MemoryArena& workspace, CudaExecutionView execution) {
    namespace op        = common::operand;
    constexpr auto name = "gate_up_swiglu_down_linear";
    if (w_gate_up.n <= 0 || w_gate_up.k <= 0 || w_down.n <= 0 || w_down.k <= 0 ||
        w_gate_up.n != 2 * w_down.k) {
        throw std::invalid_argument("gate_up_swiglu_down_linear: inconsistent MLP weight geometry");
    }
    const int total_t = x.ne[1];
    if (total_t <= 0) {
        throw std::invalid_argument("gate_up_swiglu_down_linear: tokens must be positive");
    }
    op::tensor(x, DType::BF16, {w_gate_up.k, total_t}, 16, name, "input", execution.device());
    op::tensor(out, DType::BF16, {w_down.n, total_t}, 16, name, "output", execution.device());
    op::disjoint(op::range(x, name), op::range(out, name), name);
    if (workspace.device() != execution.device()) {
        throw std::invalid_argument("gate_up_swiglu_down_linear: workspace device mismatch");
    }

    constexpr int kMaxChunk = 256;
    const int max_chunk     = std::min(total_t, kMaxChunk);
    auto scope              = workspace.scope();
    const std::size_t gu_bytes =
        static_cast<std::size_t>(w_gate_up.n) * static_cast<std::size_t>(max_chunk) * 2ULL;
    const std::size_t act_bytes =
        static_cast<std::size_t>(w_down.k) * static_cast<std::size_t>(max_chunk) * 2ULL;
    const MemorySpan gu_span  = workspace.alloc_bytes(gu_bytes, 256);
    const MemorySpan act_span = workspace.alloc_bytes(act_bytes, 256);

    const auto* x_bytes = static_cast<const std::byte*>(x.data);
    auto* out_bytes     = static_cast<std::byte*>(out.data);
    const std::size_t x_col_stride =
        static_cast<std::size_t>(w_gate_up.k) * sizeof(std::uint16_t);
    const std::size_t out_col_stride =
        static_cast<std::size_t>(w_down.n) * sizeof(std::uint16_t);

    for (int col = 0; col < total_t;) {
        const int chunk = arc_b70_linear::next_token_chunk(total_t - col, kMaxChunk);
        const std::size_t x_off   = static_cast<std::size_t>(col) * x_col_stride;
        const std::size_t out_off = static_cast<std::size_t>(col) * out_col_stride;
        Tensor x_slice(const_cast<std::byte*>(x_bytes + x_off), x.device, DType::BF16,
                       {w_gate_up.k, chunk});
        Tensor out_slice(out_bytes + out_off, out.device, DType::BF16, {w_down.n, chunk});
        Tensor gu_slice(gu_span.subspan(0, static_cast<std::size_t>(w_gate_up.n) *
                                               static_cast<std::size_t>(chunk) * 2ULL),
                        DType::BF16, {w_gate_up.n, chunk});
        Tensor act_slice(act_span.subspan(0, static_cast<std::size_t>(w_down.k) *
                                                 static_cast<std::size_t>(chunk) * 2ULL),
                         DType::BF16, {w_down.k, chunk});

        linear(x_slice, w_gate_up, gu_slice, LinearPolicy::AllowA4, workspace, execution);
        packed_swiglu_linear(gu_slice, act_slice, w_down, out_slice, LinearPolicy::AllowA4,
                             workspace, execution);
        col += chunk;
    }
}

} // namespace ninfer::ops
