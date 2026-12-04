#pragma once

#include "ninfer/ops/gated_residual.h"
#include "ops/gated_residual/operands.h"

namespace ninfer::ops::detail::hc::mix::bf16 {
enum class Kind { Block, Final };

struct Geometry {
    int width;
    int rank;

    constexpr int residual_width() const noexcept { return width * kStreams; }

    constexpr int down_rows(Kind kind) const noexcept {
        return rank + (kind == Kind::Block ? kStreams : 0);
    }

    constexpr bool operator==(Geometry other) const noexcept {
        return width == other.width && rank == other.rank;
    }
};

inline constexpr Geometry kH2560{2560, 320};
inline constexpr Geometry kH2048{2048, 256};

struct Weights {
    Kind kind;
    const Weight& down;
    const Weight& up;
    const Weight* injection = nullptr;
};

struct Operands {
    const void* normalized;
    const void* down;
    const void* up;
    void* output;
    float* injection;
    std::int32_t columns;
    const void* separate_injection = nullptr;
    Geometry geometry              = kH2560;
};

Geometry describe_weights(Weights weights);
void validate_interval(std::int32_t first, std::int32_t last);
Operands validate(Weights weights, const Tensor& normalized, Tensor& output, Tensor* injection,
                  CudaExecutionView execution);
void validate_scratch(Weights weights, const Tensor& normalized, const Tensor& output,
                      const Tensor* injection, MemorySpan scratch);
} // namespace ninfer::ops::detail::hc::mix::bf16
