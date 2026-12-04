#include "oracle.h"
#include "../criteria.h"

#include <atomic>
#include <thread>

namespace ninfer::test::hc::mix {
namespace {
double sigmoid(double x) {
    if (x >= 0) return 1.0 / (1.0 + std::exp(-x));
    const double e = std::exp(x);
    return e / (1.0 + e);
}

double dot(std::span<const float> w, std::span<const float> x) {
    double sum = 0;
    for (std::size_t k = 0; k < x.size(); ++k) sum += double(w[k]) * double(x[k]);
    return sum;
}
} // namespace

Column reference_column(const Weights& w, std::span<const float> z) {
    const int width = w.geometry.width;
    const int rank  = w.geometry.rank;
    const int total = w.geometry.total();
    std::vector<double> u(rank);
    for (int r = 0; r < rank; ++r) {
        const double a =
            dot(std::span{w.down_values.data() + std::size_t(r) * total, std::size_t(total)}, z) /
            4.0;
        u[r] = a * sigmoid(a);
    }
    Column result{std::vector<double>(width), {}};
    for (int s = 0; s < kStreams; ++s)
        for (int d = 0; d < width; ++d) {
            const auto row = s * width + d;
            double g       = 0;
            for (int r = 0; r < rank; ++r)
                g += double(w.up_values[std::size_t(row) * rank + r]) * u[r];
            result.output[d] += sigmoid(g) * double(z[row]) / 4.0;
        }
    if (w.kind == Kind::Block) {
        result.injection.resize(kStreams);
        for (int s = 0; s < kStreams; ++s)
            result.injection[s] =
                2.0 * sigmoid(dot(std::span{w.down_values.data() + std::size_t(rank + s) * total,
                                            std::size_t(total)},
                                  z) /
                              4.0);
    }
    return result;
}

std::vector<Column> reference(const Weights& weights, std::span<const float> catalog) {
    const int total   = weights.geometry.total();
    const int columns = int(catalog.size() / total);
    std::vector<Column> result(columns);
    const int threads = std::min(columns, int(std::max(1U, std::thread::hardware_concurrency())));
    std::vector<std::thread> workers;
    for (int worker = 0; worker < threads; ++worker)
        workers.emplace_back([&, worker] {
            for (int m = worker; m < columns; m += threads)
                result[m] =
                    reference_column(weights, catalog.subspan(std::size_t(m) * total, total));
        });
    for (auto& worker : workers) worker.join();
    return result;
}

int verify(const Fixture& f, std::span<const Column> ref, const std::string& label) {
    const int width            = f.weights.geometry.width;
    const auto output          = from_device_bf16(f.x.data, std::size_t(width) * f.columns);
    const auto injection_words = from_device<float>(
        f.j.data, f.weights.kind == Kind::Block ? std::size_t(kStreams) * f.columns : 0);
    const std::vector<double> injection(injection_words.begin(), injection_words.end());
    int failed = 0;
    std::atomic<int> column_failures = 0;
    parallel_rows(f.columns, std::uint64_t(f.columns) * width, [&](int first, int last) {
        int errors = 0;
        for (int m = first; m < last; ++m) {
            const auto& expected = ref[m % ref.size()];
            const auto tag       = label + " column=" + std::to_string(m);
            errors +=
                verify_reduction(tag, std::span{output}.subspan(std::size_t(m) * width, width),
                                 expected.output, kMixOutput);
            if (f.weights.kind == Kind::Block) {
                errors += verify_pointwise(
                    tag + " injection",
                    std::span{injection}.subspan(std::size_t(m) * kStreams, kStreams),
                    expected.injection, kMixInjection);
                for (int s = 0; s < kStreams; ++s)
                    if (injection[m * kStreams + s] < 0 || injection[m * kStreams + s] > 2)
                        ++errors;
            }
        }
        column_failures.fetch_add(errors, std::memory_order_relaxed);
    });
    failed += column_failures.load(std::memory_order_relaxed);
    return failed;
}
} // namespace ninfer::test::hc::mix
