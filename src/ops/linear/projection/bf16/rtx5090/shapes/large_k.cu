#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/projection/bf16/shapes/contiguous_routes.cuh"

namespace ninfer::ops::detail {
namespace {
template <int K>
Bf16Launch select_full_k(int tokens) {
    // Keep a single FP32 accumulator per element regardless of batch size.
    using Narrow = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 16, 128, 16, 8, 2, 2>, K>;
    using Wide   = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, K>;
    if (tokens <= 256) return launch_bf16_tma_mma<Narrow>;
    return launch_bf16_tma_mma<Wide>;
}
} // namespace

Bf16Launch select_bf16_compact_k4096(std::int32_t tokens) { return select_full_k<4096>(tokens); }

Bf16Launch select_bf16_compact_k6656(std::int32_t tokens) { return select_full_k<6656>(tokens); }

Bf16Launch select_bf16_compact_k19968(std::int32_t tokens) { return select_full_k<19968>(tokens); }

} // namespace ninfer::ops::detail
