#include "ops/linear/projection/mxfp8/launch.cuh"

#include <array>
#include <limits>

namespace ninfer::ops::detail {
namespace {

template <int K>
constexpr std::array<Mxfp8LinearRoute, 1> routes{{
    {std::numeric_limits<int>::max(),
     mxfp8_linear_mma<NativeFp8ScheduleInstance<NativeFp8MmaSchedule<64, 128, 128, 32, 32, 2>, K>>,
     Mxfp8LinearCompute::A16},
}};

} // namespace

const Mxfp8LinearShape kMxfp8N4608K1536{4608, 1536, routes<1536>, routes<1536>};
const Mxfp8LinearShape kMxfp8N1536K1536{1536, 1536, routes<1536>, routes<1536>};
const Mxfp8LinearShape kMxfp8N1536K8960{1536, 8960, routes<8960>, routes<8960>};

} // namespace ninfer::ops::detail
