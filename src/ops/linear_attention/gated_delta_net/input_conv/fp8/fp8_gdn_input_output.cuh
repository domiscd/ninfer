#pragma once
#include "ops/linear/common/output.cuh"

namespace ninfer::ops::detail {
template <int Channels, int ValueRows>
using Fp8GdnInputSegmentedOutput = LinearBf16SegmentedOutput<Channels, ValueRows>;

using Fp8GdnInputOutput = Fp8GdnInputSegmentedOutput<10240, 6144>;
} // namespace ninfer::ops::detail
