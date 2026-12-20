#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/projection/bf16/rtx5090/shapes/compact.cuh"
#include "ops/linear/projection/bf16/shapes/contiguous_routes.cuh"

namespace ninfer::ops::detail {

Bf16Launch select_bf16_patch_k1176(std::int32_t tokens) {
    using Small = Bf16KTailSchedule<
        Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 32, 64, 32, 16, 3, 2>, 1176>>;
    using Wide = Bf16KTailSchedule<
        Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 1176>>;
    if (tokens <= 64) return launch_bf16_tma_mma<Small>;
    return launch_bf16_tma_mma<Wide>;
}

Bf16Launch select_bf16_compact_k6144(std::int32_t tokens) {
    return bf16_compact::select<6144>(tokens, Bf16ContiguousRoutes{});
}

Bf16Launch select_bf16_compact_k8960(std::int32_t tokens) {
    return bf16_compact::select<8960>(tokens, Bf16ContiguousRoutes{});
}

} // namespace ninfer::ops::detail
