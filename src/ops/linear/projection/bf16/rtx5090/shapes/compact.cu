#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/projection/bf16/rtx5090/shapes/compact.cuh"
#include "ops/linear/projection/bf16/shapes/contiguous_routes.cuh"

namespace ninfer::ops::detail {

Bf16Launch select_bf16_compact_k768(std::int32_t tokens) {
    return bf16_compact::select<768>(tokens, Bf16ContiguousRoutes{});
}

Bf16Launch select_bf16_compact_k1536(std::int32_t tokens) {
    return bf16_compact::select<1536>(tokens, Bf16ContiguousRoutes{});
}

Bf16Launch select_bf16_compact_k3072(std::int32_t tokens) {
    return bf16_compact::select<3072>(tokens, Bf16ContiguousRoutes{});
}

// Keep all active lanes in one pass over the 485 MiB language head.
Bf16Launch select_bf16_n248320_k1024(std::int32_t tokens) {
    using Decode = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 16, 128, 16, 8, 2, 2>, 1024>;
    using Prefill = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 1024>;
    if (tokens == 1) return select_bf16_n1024_k1024(tokens);
    if (tokens <= 16) return launch_bf16_tma_mma<Decode>;
    return launch_bf16_tma_mma<Prefill>;
}

} // namespace ninfer::ops::detail
