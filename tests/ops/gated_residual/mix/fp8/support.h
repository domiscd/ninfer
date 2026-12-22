#pragma once
#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/linear.h"
#include "ops/gated_residual/criteria.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"
#include "ops/direct_bf16_weight.h"
#include "ops/suite.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace ninfer::test::hc {
void add_fp8_mix_cases(OpSuite& suite);
}

namespace ninfer::test::hc::mix::fp8 {
struct Geometry {
    int H;
    int R;

    constexpr int K() const noexcept { return 4 * H; }
};

inline constexpr Geometry kH5120{5120, 640};
inline constexpr Geometry kH2048{2048, 256};
inline constexpr int Catalog = 7;
enum class Pattern { Dense, Mapping, Saturation, Zero };

struct Weights {
    Weights(Pattern, Geometry = kH5120);
    Pattern pattern;
    Geometry geometry;
    quantized_weight::PackedWeight down, up;
    direct_bf16_weight::HostWeight inject;
    std::vector<float> wd, wu;
    GuardedDeviceBuffer dd, du, dj;
    ops::HcFp8MixWeights bound;
};

std::vector<float> input(Pattern, Geometry = kH5120, int phase = 0);

struct Ref {
    std::vector<double> output, injection;
};

Ref reference(const Weights&, std::span<const float>);

struct Fixture {
    Fixture(Weights&, int, bool, ops::LinearPolicy);
    Fixture(Weights&, int, bool, ops::LinearPolicy, ops::LinearPolicy);
    void upload(std::span<const float>, cudaStream_t);
    void invoke(CudaExecutionView);
    int check(std::span<const float>, const Ref&, const std::string&,
              bool preserve_input = true) const;
    Weights& weights;
    int m;
    bool final;
    ops::LinearPolicy policy, up_policy;
    GuardedDeviceBuffer dz, dx, dj, scratch;
    MemoryArena arena;
    Tensor z, x, j;
    std::vector<std::uint16_t> words;
};
} // namespace ninfer::test::hc::mix::fp8
