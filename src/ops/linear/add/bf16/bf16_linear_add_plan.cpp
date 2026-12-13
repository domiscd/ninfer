#include "core/platform.h"
#include "core/weight.h"
#include "ops/linear/add/bf16/bf16_linear_add_plan.h"
#include "ops/linear/add/dispatch.h"

#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
// Upstream RTX 5090 BF16 routes (Inkling2 hidden 2304). Null when the shape has none.
LinearAddLaunch upstream_bf16_route(std::int32_t output_rows, std::int32_t input_rows,
                                    std::int32_t tokens) {
#if NINFER_TARGET_RTX5090
    if (tokens > 0 && output_rows == 1024 && input_rows == 2048)
        return select_bf16_linear_add_n1024_k2048(tokens);
    if (tokens > 0 && output_rows == 1024 && input_rows == 3584)
        return select_bf16_linear_add_n1024_k3584(tokens);
    if (tokens > 0 && output_rows == 2304 && input_rows == 3072)
        return select_bf16_linear_add_n2304_k3072(tokens);
    if (tokens > 0 && output_rows == 2304 && input_rows == 9216)
        return select_bf16_linear_add_n2304_k9216(tokens);
#else
    (void)output_rows;
    (void)input_rows;
    (void)tokens;
#endif
    return nullptr;
}

bool upstream_bf16_shape(std::int32_t output_rows, std::int32_t input_rows) noexcept {
#if NINFER_TARGET_RTX5090
    if (output_rows == 1024) return input_rows == 2048 || input_rows == 3584;
    return output_rows == 2304 && (input_rows == 3072 || input_rows == 9216);
#else
    (void)output_rows;
    (void)input_rows;
    return false;
#endif
}
} // namespace

bool bf16_linear_add_admits(std::int32_t output_rows, std::int32_t input_rows,
                            std::int32_t tokens) noexcept {
    return tokens > 0 && ((output_rows == 5120 && input_rows == 6144) ||
                          upstream_bf16_shape(output_rows, input_rows));
}

Bf16LinearAddScheduleId bf16_linear_add_select(std::int32_t output_rows, std::int32_t input_rows,
                                               std::int32_t tokens) {
    if (!bf16_linear_add_admits(output_rows, input_rows, tokens)) {
        throw std::invalid_argument("bf16 linear_add: unsupported exact problem");
    }
    if (upstream_bf16_shape(output_rows, input_rows)) { return Bf16LinearAddScheduleId::Upstream; }
    if (tokens == 1) { return Bf16LinearAddScheduleId::Decode; }
    if (tokens <= kBf16LinearAddSmallTDispatchEnd) { return Bf16LinearAddScheduleId::SmallT; }
    if (tokens <= kBf16LinearAddAggregateMmaEnd) { return Bf16LinearAddScheduleId::AggregateMma; }
    return Bf16LinearAddScheduleId::Mma;
}

const char* bf16_linear_add_schedule_name(Bf16LinearAddScheduleId schedule) noexcept {
    switch (schedule) {
    case Bf16LinearAddScheduleId::Decode:
        return "linear_add.bf16.decode.residual";
    case Bf16LinearAddScheduleId::SmallT:
        return "linear_add.bf16.small_t.residual";
    case Bf16LinearAddScheduleId::AggregateMma:
        return "linear_add.bf16.aggregate_mma.residual";
    case Bf16LinearAddScheduleId::Mma:
        return "linear_add.bf16.mma.residual";
    case Bf16LinearAddScheduleId::Upstream:
        return "linear_add.bf16.rtx5090_route.residual";
    }
    return "linear_add.bf16.unknown";
}

void bf16_linear_add_dispatch(const Tensor& x, const Weight& weight, Tensor& residual,
                              cudaStream_t stream) {
    switch (bf16_linear_add_select(weight.n, weight.k, x.ne[1])) {
    case Bf16LinearAddScheduleId::Decode:
        bf16_linear_add_decode_launch(x, weight, residual, stream);
        return;
    case Bf16LinearAddScheduleId::SmallT:
        bf16_linear_add_small_t_launch(x, weight, residual, stream);
        return;
    case Bf16LinearAddScheduleId::AggregateMma:
        bf16_linear_add_aggregate_mma_launch(x, weight, residual, stream);
        return;
    case Bf16LinearAddScheduleId::Mma:
        bf16_linear_add_mma_launch(x, weight, residual, stream);
        return;
    case Bf16LinearAddScheduleId::Upstream:
        upstream_bf16_route(weight.n, weight.k, x.ne[1])(x, weight, residual, stream);
        return;
    }
    throw std::logic_error("bf16 linear_add: unknown schedule");
}

} // namespace ninfer::ops::detail
