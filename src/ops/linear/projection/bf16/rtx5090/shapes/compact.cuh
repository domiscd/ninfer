#pragma once

#include "ops/linear/kernels/bf16/bf16_schedule.cuh"

namespace ninfer::ops::detail::bf16_compact {

// Small contractions need enough CTAs to fill Blackwell even for a single decode
// round. Split K within a CTA, avoiding a separate reduction and scratch buffer.
template <int K, class Routes>
auto select(int tokens, const Routes& routes) {
    static_assert(K % 256 == 0);
    using One = Bf16ScheduleInstance<Bf16A16GemvSchedule<2, 1, 1, 8, 4,
        Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
        Bf16PhaseOrder::Sequential, 1, 1, 2, 2>, K>;
    using Narrow = Bf16ScheduleInstance<
        Bf16A16SlicedKMmaSchedule<16, 8, 4, 64, 2, Cache::cg, Cache::cg, 1, 1>, K>;
    using Medium = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 16, 128, 16, 8, 2, 2>, K>;
    using Wide = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, K>;
    if (tokens == 1) return routes.template gemv<One>();
    if (tokens <= 8) return routes.template sliced<Narrow>();
    if (tokens <= 256) return routes.template tma<Medium>();
    return routes.template tma<Wide>();
}

} // namespace ninfer::ops::detail::bf16_compact
