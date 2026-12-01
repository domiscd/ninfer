#include "ops/suite.h"
#include "ninfer/ops/sequence.h"
#include "cuda_fixture.h"
#include "core/buffer.h"
#include "ops/op_tester.h"
#include "core/decode_graph.h"
#include "core/device.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kCandidates = 16;

// `capacity` is the proposal column capacity of the backing; the Op sees its first `steps`
// columns, so rows keep the capacity stride. `row_major` stores drafts as [B,capacity].
int substitute_case(int capacity, int steps, int replacement_rows, int batch, bool sparse,
                    bool row_major, bool graph) {
    const int limit = std::min(steps, replacement_rows);
    std::vector<std::int32_t> replacement(replacement_rows * batch), counts(batch);
    std::vector<std::int32_t> drafts(capacity * batch), ids(kCandidates * capacity * batch);
    std::vector<float> q(ids.size());
    for (std::size_t i = 0; i < replacement.size(); ++i)
        replacement[i] = 500000 + static_cast<int>(i);
    for (std::size_t i = 0; i < drafts.size(); ++i) drafts[i] = 100 + static_cast<int>(i);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = 9000 + static_cast<int>(i);
        q[i]   = 0.001F * static_cast<float>(1 + i % 97);
    }
    // Logical element (j,b): column-major backings hold it at b*capacity+j, row-major at
    // j*batch+b.
    const auto draft_index = [&](int j, int b) {
        return row_major ? j * batch + b : b * capacity + j;
    };
    DeviceBuffer d_replacement = to_device(replacement);
    DeviceBuffer d_counts      = to_device(counts);
    GuardedDeviceBuffer d_drafts(drafts.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer d_ids(ids.size() * sizeof(std::int32_t)), d_q(q.size() * sizeof(float));
    Tensor t_replacement(d_replacement.span(), DType::I32, {replacement_rows, batch});
    Tensor t_counts(d_counts.span(), DType::I32, {batch});
    Tensor t_drafts =
        row_major ? Tensor(d_drafts.span(), DType::I32, {batch, capacity}).permute({1, 0, 2, 3})
                  : Tensor(d_drafts.span(), DType::I32, {capacity, batch});
    t_drafts = t_drafts.slice(0, 0, steps);
    Tensor t_ids, t_q;
    if (sparse) {
        t_ids = Tensor(d_ids.span(), DType::I32, {kCandidates, capacity, batch}).slice(1, 0, steps);
        t_q   = Tensor(d_q.span(), DType::FP32, {kCandidates, capacity, batch}).slice(1, 0, steps);
    }
    DeviceContext context;
    cuda_synchronize();
    const auto launch = [&] {
        ops::substitute_proposals(t_replacement, t_counts, t_drafts, t_ids, t_q,
                                  context.execution_view());
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable executable;
    if (graph) {
        definition.capture(context.stream(), launch);
        executable.instantiate(definition);
    }
    int failures = 0;
    for (int phase = 0; phase <= limit; ++phase) {
        // Every phase starts from the unmodified proposal, as each decode round does.
        const auto upload = [&](GuardedDeviceBuffer& buffer, const void* host) {
            CUDA_CHECK(cudaMemcpyAsync(buffer.data(), host, buffer.bytes(), cudaMemcpyHostToDevice,
                                       context.stream()));
        };
        upload(d_drafts, drafts.data());
        upload(d_ids, ids.data());
        upload(d_q, q.data());
        for (int b = 0; b < batch; ++b) counts[b] = (phase + 3 * b) % (limit + 1);
        if (phase == 0) std::ranges::fill(counts, 0);
        CUDA_CHECK(cudaMemcpyAsync(d_counts.data(), counts.data(), d_counts.size(),
                                   cudaMemcpyHostToDevice, context.stream()));
        if (executable.ready())
            executable.launch(context.stream());
        else
            launch();
        context.synchronize();
        auto expected_drafts = drafts;
        auto expected_ids    = ids;
        auto expected_q      = q;
        for (int b = 0; b < batch; ++b)
            for (int j = 0; j < counts[b]; ++j) {
                const auto token                   = replacement[b * replacement_rows + j];
                expected_drafts[draft_index(j, b)] = token;
                if (!sparse) continue;
                const auto column = (std::size_t(b) * capacity + j) * kCandidates;
                for (int c = 0; c < kCandidates; ++c) {
                    expected_ids[column + c] = c ? INT_MAX : token;
                    expected_q[column + c]   = c ? 0.0F : 1.0F;
                }
            }
        failures += verify_exact("substituted drafts",
                                 from_device<std::int32_t>(d_drafts.data(), drafts.size()),
                                 expected_drafts);
        failures += verify_exact("proposal candidates",
                                 from_device<std::int32_t>(d_ids.data(), ids.size()), expected_ids);
        failures +=
            verify_exact("proposal q", from_device<float>(d_q.data(), q.size()), expected_q);
    }
    failures += verify_exact("replacement unchanged",
                             from_device<std::int32_t>(d_replacement, replacement.size()),
                             replacement);
    failures +=
        verify_exact("counts unchanged", from_device<std::int32_t>(d_counts, batch), counts);
    failures += d_drafts.verify_guards("substituted drafts");
    failures += d_ids.verify_guards("proposal candidates");
    failures += d_q.verify_guards("proposal q");
    if (sparse) {
        Tensor none;
        try {
            ops::substitute_proposals(t_replacement, t_counts, t_drafts, t_ids, none,
                                      context.execution_view());
            ++failures;
        } catch (const std::invalid_argument&) {}
        try {
            ops::substitute_proposals(t_replacement, t_counts, t_drafts, t_drafts, t_q,
                                      context.execution_view());
            ++failures;
        } catch (const std::invalid_argument&) {}
    }
    return failures;
}

} // namespace

void add_substitute_cases(ninfer::test::OpSuite& suite) {
    for (int k : {1, 7, 15})
        for (int batch : {1, 8})
            for (bool sparse : {false, true}) {
                const bool graph = k == 15 && batch == 8;
                suite.add("substitute_proposals/k" + std::to_string(k) + "/b" +
                              std::to_string(batch) + (sparse ? "/sparse" : "/onehot"),
                          [=] { return substitute_case(k, k, k, batch, sparse, false, graph); },
                          {{"execution", graph ? "graph" : "eager"}});
            }
    // A narrowed target reads fewer columns than the proposal backing holds.
    suite.add("substitute_proposals/prefix4_of15",
              [] { return substitute_case(15, 4, 15, 8, true, false, false); });
    // Fewer replacement rows than proposal columns, and row-major draft storage.
    suite.add("substitute_proposals/replacement3_of7",
              [] { return substitute_case(7, 7, 3, 4, true, false, false); });
    suite.add("substitute_proposals/row_major_drafts",
              [] { return substitute_case(5, 5, 5, 6, false, true, false); });
}

int main(int argc, char** argv) {
    ninfer::test::OpSuite suite;
    add_substitute_cases(suite);
    return suite.main(argc, argv);
}
