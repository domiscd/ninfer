#include "ops/linear/kernels/bf16/bf16_instances.cuh"
#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/projection/bf16/bf16_launch.cuh"

// Qwen4 PLE projection. Same decode reduction as the K=2560 PLE shape, with K=2048.
namespace ninfer::ops::detail {
namespace {
using Gemv = Bf16A16GemvSchedule<4, 1, 8, 8, 4, Bf16ActivationAccess::Direct,
                                 Bf16WeightCache::Default, Bf16PhaseOrder::RowSwizzled, 1, 1, 1, 2>;
using DecodeBatch =
    Bf16A16SimtSchedule<4, 1, 8, 8, 4, 4, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::RowSwizzled, 1, 1, 1, 2>;
using DecodeBatchDirect =
    Bf16A16SimtSchedule<4, 1, 8, 8, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::RowSwizzled, 1, 1, 1, 2, 6>;
using DecodeBatchDirect8 =
    Bf16A16SimtSchedule<4, 1, 8, 8, 4, 1, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::RowSwizzled, 1, 1, 1, 1, 8>;
} // namespace

Bf16Launch select_bf16_n10240_k2048(std::int32_t tokens) {
    switch (tokens) {
    case 1:
        return launch_bf16_gemv<Bf16ScheduleInstance<Gemv, 2048>>;
    case 2:
        return launch_bf16_simt<Bf16ScheduleInstance<DecodeBatch, 2048, 2, true>>;
    case 3:
        return launch_bf16_simt<Bf16ScheduleInstance<DecodeBatch, 2048, 3, true>>;
    case 4:
        return launch_bf16_simt<Bf16ScheduleInstance<DecodeBatch, 2048, 4, true>>;
    case 5:
        return launch_bf16_simt<Bf16ScheduleInstance<DecodeBatch, 2048, 5, true>>;
    case 6:
        return launch_bf16_simt<Bf16ScheduleInstance<DecodeBatchDirect, 2048, 6, true>>;
    case 7:
        return launch_bf16_simt<Bf16ScheduleInstance<DecodeBatchDirect8, 2048, 7, true>>;
    default:
        break;
    }
    if (tokens <= 48) {
        if ((tokens + 5) / 6 < (tokens + 3) / 4) {
            return launch_bf16_simt<Bf16ScheduleInstance<DecodeBatchDirect, 2048>>;
        }
        return launch_bf16_simt<Bf16ScheduleInstance<DecodeBatch, 2048>>;
    }
    if (tokens <= 64) return launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T64K64S3, 2048>>;
    if (tokens <= 96) return launch_bf16_mma<Bf16ScheduleInstance<Bf16A16MmaR64T32K64S3, 2048>>;
    if (tokens <= 128)
        return launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T128K64S2, 2048>>;
    if (tokens <= 192)
        return launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T64K64S3, 2048>>;
    return launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T128K64S2, 2048>>;
}
} // namespace ninfer::ops::detail
