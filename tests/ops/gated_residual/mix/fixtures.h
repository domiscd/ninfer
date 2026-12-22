#pragma once

#include "ninfer/ops/gated_residual.h"
#include "ops/direct_bf16_weight.h"
#include "core/device.h"

namespace ninfer::test::hc::mix {
inline constexpr int kStreams = 4, kCatalogColumns = 17;

struct Geometry {
    int width = 2560;
    int rank  = 320;

    constexpr int total() const noexcept { return width * kStreams; }
};

inline constexpr Geometry kH2560{2560, 320};
inline constexpr Geometry kH2048{2048, 256};

enum class Kind { Block, Final };
enum class Pattern { Dense, Zero, InjectionOnly, RowMapping, Saturation };
const char* name(Kind kind);

struct Weights {
    Weights(Kind kind, Pattern pattern, bool independent_injection = false,
            Geometry geometry = kH2560);
    int check() const;
    Kind kind;
    Pattern pattern;
    Geometry geometry;
    direct_bf16_weight::HostWeight host_down, host_up;
    std::vector<float> down_values, up_values;
    GuardedDeviceBuffer device_down, device_up, device_injection;
    Weight down, injection, up;
};

struct Fixture {
    Fixture(Weights& weights, int columns);
    void upload(std::span<const float> catalog, cudaStream_t stream);
    void invoke(CudaExecutionView execution);
    int check(const std::string& label) const;
    std::size_t query(int first, int last) const;

    Weights& weights;
    int columns;
    std::size_t capacity;
    std::vector<std::uint16_t> input_words;
    GuardedDeviceBuffer input, output, injection, scratch;
    MemoryArena workspace;
    Tensor z, x, j;
};

std::vector<float> input_catalog(Pattern pattern, int phase = 0, Geometry geometry = kH2560);
} // namespace ninfer::test::hc::mix
