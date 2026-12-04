#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/projection/bf16/bf16_launch.cuh"

namespace ninfer::ops::detail {
namespace {
template <class Schedule>
using StaticK = Bf16ScheduleInstance<Schedule, 4096>;

using Gemv =
    StaticK<Bf16A16GemvSchedule<16, 4, 2, 4, 4, Bf16ActivationAccess::Direct,
                                Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 4, 2>>;
using Mma32x16 =
    StaticK<Bf16A16MmaSchedule<32, 16, 128, 16, 8, 3, 2, Cache::cg, Cache::cg,
                               Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>>;
using Tma64 = StaticK<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 2, Bf16MmaRaster::RowFast, 1, 3>>;
using Tma128 =
    StaticK<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 2, 1, Bf16MmaRaster::Grouped, 4, 2>>;
} // namespace

// Qwen4 QSA output. Row tiles are 32/64/128 so they cover N=2048 without a row tail.
Bf16Launch select_bf16_n2048_k4096(std::int32_t tokens) {
    if (tokens <= 1) return launch_bf16_gemv<Gemv>;
    if (tokens <= 32) return launch_bf16_mma<Mma32x16>;
    if (tokens <= 128) return launch_bf16_tma_mma<Tma64>;
    return launch_bf16_tma_mma<Tma128>;
}
} // namespace ninfer::ops::detail
