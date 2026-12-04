#include "fixtures.h"
#include "cuda_fixture.h"

namespace ninfer::test::hc::mix {
const char* name(Kind kind) { return kind == Kind::Block ? "block-mix" : "final-mix"; }

namespace {
direct_bf16_weight::HostWeight matrix(Geometry g, Kind kind, Pattern pattern, bool up) {
    const int width   = g.width;
    const int rank    = g.rank;
    const int total   = g.total();
    const int rows    = up ? total : rank + (kind == Kind::Block ? kStreams : 0);
    const int columns = up ? rank : total;
    std::vector<float> values(std::size_t(rows) * columns);
    if (pattern == Pattern::Dense || (pattern == Pattern::InjectionOnly && up)) {
        const float scale = std::sqrt(3.F / columns) * (up ? 4.F : 1.F);
        fill_uniform(values, up ? 4117U : 4101U, -scale, scale);
    } else if (pattern == Pattern::RowMapping || pattern == Pattern::Saturation) {
        if (up) {
            for (int s = 0; s < kStreams; ++s)
                for (int d = 0; d < width; ++d) {
                    const int r = (13 * d + 29 * s) % rank;
                    values[std::size_t(s * width + d) * rank + r] =
                        pattern == Pattern::Saturation ? (d % 3 == 0 ? -64.F : 64.F)
                                                       : float((d + 3 * s) % 9 - 4) * 0.5F;
                }
        } else {
            for (int r = 0; r < rank; ++r)
                values[std::size_t(r) * total + (r % kStreams) * width + (7 * r + 3) % width] =
                    r % 2 ? -4.F : 4.F;
        }
    }
    if (!up && kind == Kind::Block && pattern != Pattern::Dense && pattern != Pattern::Zero) {
        constexpr float normal[]{-8.F, 0.F, 8.F, 16.F};
        constexpr float saturated[]{-512.F, 0.F, 32.F, 512.F};
        for (int s = 0; s < kStreams; ++s)
            values[std::size_t(rank + s) * total + s * width + 23] =
                pattern == Pattern::Saturation ? saturated[s] : normal[s];
    }
    direct_bf16_weight::HostWeight result{rows, columns, {}};
    result.bits.resize(values.size());
    std::transform(values.begin(), values.end(), result.bits.begin(), f32_to_bf16);
    return result;
}

std::vector<float> decode(const std::vector<std::uint16_t>& words) {
    std::vector<float> values(words.size());
    std::transform(words.begin(), words.end(), values.begin(), bf16_to_f32);
    return values;
}

std::size_t capacity_for(const Weights& w, int first, int last) {
    if (w.kind == Kind::Block)
        return ops::hc_mix_workspace_capacity_bytes(
            ops::HcBf16MixWeights{w.down, w.injection, w.up}, first, last);
    return ops::hc_mix_workspace_capacity_bytes(ops::HcBf16FinalMixWeights{w.down, w.up}, first,
                                                last);
}
} // namespace

Weights::Weights(Kind k, Pattern p, bool independent_injection, Geometry g)
    : kind(k), pattern(p), geometry(g), host_down(matrix(g, k, p, false)),
      host_up(matrix(g, k, p, true)), down_values(decode(host_down.bits)),
      up_values(decode(host_up.bits)), device_down(host_down.bits.size() * 2),
      device_up(host_up.bits.size() * 2),
      device_injection(independent_injection ? std::size_t(kStreams) * g.total() * 2 : 0),
      down(host_down.device_weight(device_down.span())),
      up(host_up.device_weight(device_up.span())) {
    const int rank  = geometry.rank;
    const int total = geometry.total();
    if (kind == Kind::Block) {
        injection     = down;
        injection.n   = injection.shape[0] = injection.padded_shape[0] = kStreams;
        injection.qdata = static_cast<const std::byte*>(down.qdata) + std::size_t(rank) * total * 2;
        down.n = down.shape[0] = down.padded_shape[0] = rank;
        if (independent_injection) {
            injection.payload       = injection.qdata = device_injection.data();
            injection.payload_bytes = device_injection.bytes();
            device_injection.copy_from_host(host_down.bits.data() + std::size_t(rank) * total,
                                            device_injection.bytes());
        }
    }
    device_down.copy_from_host(host_down.bits.data(), device_down.bytes());
    device_up.copy_from_host(host_up.bits.data(), device_up.bytes());
}

int Weights::check() const {
    const int rank  = geometry.rank;
    const int total = geometry.total();
    int failed      = device_down.verify_guards("Mix down") + device_up.verify_guards("Mix up");
    failed += verify_exact("Mix down preserved",
                           from_device<std::uint16_t>(device_down.data(), host_down.bits.size()),
                           host_down.bits);
    failed += device_injection.verify_guards("Mix independent injection");
    if (device_injection.bytes())
        failed += verify_exact(
            "Mix independent injection preserved",
            from_device<std::uint16_t>(device_injection.data(), std::size_t(kStreams) * total),
            std::vector<std::uint16_t>(host_down.bits.begin() + std::size_t(rank) * total,
                                       host_down.bits.end()));
    failed += verify_exact("Mix up preserved",
                           from_device<std::uint16_t>(device_up.data(), host_up.bits.size()),
                           host_up.bits);
    return failed;
}

Fixture::Fixture(Weights& w, int m)
    : weights(w), columns(m), capacity(capacity_for(w, m, m)),
      input_words(std::size_t(w.geometry.total()) * m), input(input_words.size() * 2),
      output(std::size_t(w.geometry.width) * m * 2),
      injection(w.kind == Kind::Block ? std::size_t(kStreams) * m * 4 : 0), scratch(capacity),
      workspace(scratch.span()), z(input.span(), DType::BF16, {w.geometry.width, kStreams, m}),
      x(output.span(), DType::BF16, {w.geometry.width, m}),
      j(w.kind == Kind::Block ? Tensor(injection.span(), DType::FP32, {kStreams, m}) : Tensor{}) {}

void Fixture::upload(std::span<const float> catalog, cudaStream_t stream) {
    cuda_synchronize(stream);
    const int total = weights.geometry.total();
    const int count = int(catalog.size() / total);
    parallel_rows(columns, input_words.size(), [&](int first, int last) {
        for (int m = first; m < last; ++m)
            for (int d = 0; d < total; ++d)
                input_words[std::size_t(m) * total + d] =
                    f32_to_bf16(catalog[(m % count) * total + d]);
    });
    input.copy_from_host(input_words.data(), input.bytes());
    cuda_check(cudaStreamSynchronize(nullptr), "Mix upload completion");
    cuda_check(cudaMemsetAsync(output.data(), 0xff, output.bytes(), stream), "poison Mix output");
    if (injection.bytes())
        cuda_check(cudaMemsetAsync(injection.data(), 0xff, injection.bytes(), stream),
                   "poison injection");
}

void Fixture::invoke(CudaExecutionView e) {
    if (weights.kind == Kind::Block)
        ops::hc_mix(z, ops::HcBf16MixWeights{weights.down, weights.injection, weights.up}, workspace,
                    x, j, e);
    else
        ops::hc_mix(z, ops::HcBf16FinalMixWeights{weights.down, weights.up}, workspace, x, e);
}

int Fixture::check(const std::string& label) const {
    int failed = input.verify_guards(label) + output.verify_guards(label) +
                 injection.verify_guards(label) + scratch.verify_guards(label);
    failed +=
        verify_exact((label + " input preserved").c_str(),
                     from_device<std::uint16_t>(input.data(), input_words.size()), input_words);
    if (workspace.used() != 0 || workspace.peak_used() != capacity) {
        std::cerr << label << ": workspace scope/capacity mismatch\n";
        ++failed;
    }
    return failed;
}

std::size_t Fixture::query(int first, int last) const { return capacity_for(weights, first, last); }

std::vector<float> input_catalog(Pattern pattern, int phase, Geometry g) {
    const int width = g.width;
    const int total = g.total();
    std::vector<float> values(std::size_t(total) * kCatalogColumns);
    fill_uniform(values, 4201U + phase, -1.F, 1.F);
    for (int m = 0; m < kCatalogColumns; ++m)
        for (int s = 0; s < kStreams; ++s) {
            const auto base = (std::size_t(m) * kStreams + s) * width;
            for (int d = 0; d < width; ++d) values[base + d] *= float(s + 1) * 0.5F;
            if (pattern != Pattern::Dense && pattern != Pattern::Zero) values[base + 23] = 1.F;
        }
    round_to_bf16(values);
    return values;
}
} // namespace ninfer::test::hc::mix
