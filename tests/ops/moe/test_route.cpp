#include "fixture.h"
#include "core/decode_graph.h"

namespace ninfer::test::moe {
namespace {
// Width-2 token validity: dead tokens publish ID -1 with zero coefficients and shared gates,
// and live tokens keep the independent FP64 route oracle across Graph replays.
int route_validity(Fixture& fixture, CudaExecutionView execution) {
    constexpr int tokens = 18, width = 2;
    int failures         = 0;
    const auto batch     = fixture.batch(tokens);
    DeviceBatch input(batch);
    GuardedDeviceBuffer ids(batch.ids.size() * 4), coefficients(batch.coefficients.size() * 4),
        shared(tokens * 4);
    ops::ExpertRoutes routes{Tensor(ids.span(), DType::I32, {kTopK, tokens}),
                             Tensor(coefficients.span(), DType::FP32, {kTopK, tokens})};
    Tensor beta(shared.span(), DType::FP32, {tokens});
    const ops::RouteProfile profile{kHidden, kExperts, kTopK};
    const auto bytes = ops::topk_softmax_route_workspace_capacity_bytes(profile, tokens, tokens);
    GuardedDeviceBuffer scratch(bytes);
    MemoryArena arena(scratch.span());
    std::vector<int> columns(tokens / width);
    DeviceBuffer valid(execution.device(), columns.size() * sizeof(int));
    const ops::MoeTokenValidity validity{
        Tensor(valid.span(), DType::I32, {int(columns.size())}), width};
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    definition.capture(execution.stream(), [&] {
        ops::topk_softmax_route(input.x, profile, fixture.weights().control, routes, beta,
                                validity, arena, execution);
    });
    graph.instantiate(definition);
    for (int replay = 0; replay < 2; ++replay) {
        for (std::size_t row = 0; row < columns.size(); ++row) columns[row] = (row + replay) % 3;
        valid.copy_from_host(columns.data(), valid.size());
        graph.launch(execution.stream());
        cuda_synchronize(execution.stream());
        const auto label  = "route validity replay=" + std::to_string(replay);
        auto expected_ids = batch.ids;
        std::vector<double> alpha(batch.ids.size()), expected_beta(tokens);
        for (int t = 0; t < tokens; ++t) {
            const bool live      = t % width < columns[t / width];
            const auto& expected = fixture.logical(batch.patterns[t]).route;
            for (int j = 0; j < kTopK; ++j) {
                alpha[t * kTopK + j] = live ? expected.coefficients[j] : 0;
                if (!live) expected_ids[t * kTopK + j] = -1;
            }
            expected_beta[t] = live ? expected.shared : 0;
        }
        failures += verify_exact(label.c_str(), from_device<int>(ids.data(), batch.ids.size()),
                                 expected_ids);
        const auto actual_alpha = from_device<float>(coefficients.data(), alpha.size());
        const auto actual_beta  = from_device<float>(shared.data(), tokens);
        failures += verify_reduction(label + " coefficients",
                                     std::vector<double>(actual_alpha.begin(), actual_alpha.end()),
                                     alpha, kRouteAccuracy);
        failures += verify_reduction(label + " shared",
                                     std::vector<double>(actual_beta.begin(), actual_beta.end()),
                                     expected_beta, kRouteAccuracy);
        // Dead tokens publish exact zeros, not merely values within the reduction criterion.
        for (int t = 0; t < tokens; ++t) {
            if (t % width < columns[t / width]) continue;
            if (actual_beta[t] != 0) ++failures;
            for (int j = 0; j < kTopK; ++j)
                if (actual_alpha[t * kTopK + j] != 0) ++failures;
        }
        failures += ids.verify_guards(label) + coefficients.verify_guards(label) +
                    shared.verify_guards(label) + scratch.verify_guards(label);
    }
    if (arena.used() != 0 || arena.peak_used() != bytes) {
        std::cerr << "route validity workspace mismatch\n";
        ++failures;
    }
    return failures;
}
} // namespace

int test_route(Fixture& fixture, CudaExecutionView execution) {
    int failures = route_validity(fixture, execution);
    for (int tokens : {1, 2, 32, 33, 34, 129, 4097}) {
        const auto batch = fixture.batch(tokens);
        DeviceBatch input(batch);
        GuardedDeviceBuffer ids(batch.ids.size() * 4), coefficients(batch.coefficients.size() * 4),
            shared(tokens * 4);
        ops::ExpertRoutes routes{Tensor(ids.span(), DType::I32, {kTopK, tokens}),
                                 Tensor(coefficients.span(), DType::FP32, {kTopK, tokens})};
        Tensor beta(shared.span(), DType::FP32, {tokens});
        const ops::RouteProfile profile{kHidden, kExperts, kTopK};
        const auto bytes =
            ops::topk_softmax_route_workspace_capacity_bytes(profile, tokens, tokens);
        // The current address, not the arena's base or relative cursor, must be aligned.
        const std::size_t prefix = tokens == 1 ? 255 : 0;
        GuardedDeviceBuffer scratch(bytes + (prefix ? 256 : 0));
        MemoryArena arena(scratch.span().subspan(prefix ? 1 : 0));
        if (prefix) { (void)arena.alloc_bytes(prefix, 1); }
        const auto run = [&] {
            ops::topk_softmax_route(input.x, profile, fixture.weights().control, routes, beta,
                                    {}, arena, execution);
        };
        if (tokens == 33) {
            cudaGraph_t graph;
            cudaGraphExec_t executable;
            cuda_check(cudaStreamBeginCapture(execution.stream(), cudaStreamCaptureModeGlobal),
                       "capture route");
            run();
            cuda_check(cudaStreamEndCapture(execution.stream(), &graph), "end route capture");
            cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
                       "instantiate route");
            cuda_check(cudaGraphLaunch(executable, execution.stream()), "replay route");
            cuda_synchronize(execution.stream());
            cuda_check(cudaGraphExecDestroy(executable), "destroy route executable");
            cuda_check(cudaGraphDestroy(graph), "destroy route graph");
        } else {
            run();
            cuda_synchronize(execution.stream());
        }
        const auto label = "route T=" + std::to_string(tokens);
        failures +=
            verify_exact(label.c_str(), from_device<int>(ids.data(), batch.ids.size()), batch.ids);
        std::vector<double> alpha(batch.ids.size()), expected_beta(tokens);
        for (int t = 0; t < tokens; ++t) {
            const auto& expected = fixture.logical(batch.patterns[t]).route;
            for (int j = 0; j < kTopK; ++j) { alpha[t * kTopK + j] = expected.coefficients[j]; }
            expected_beta[t] = expected.shared;
        }
        const auto actual_alpha = from_device<float>(coefficients.data(), alpha.size());
        const auto actual_beta  = from_device<float>(shared.data(), tokens);
        failures += verify_reduction(label + " coefficients",
                                     std::vector<double>(actual_alpha.begin(), actual_alpha.end()),
                                     alpha, kRouteAccuracy);
        failures += verify_reduction(label + " shared",
                                     std::vector<double>(actual_beta.begin(), actual_beta.end()),
                                     expected_beta, kRouteAccuracy);
        failures += ids.verify_guards(label) + coefficients.verify_guards(label) +
                    shared.verify_guards(label) + scratch.verify_guards(label);
        if (arena.used() != prefix || arena.peak_used() != prefix + bytes) {
            std::cerr << label << " workspace mismatch\n";
            ++failures;
        }
    }
    return failures;
}
} // namespace ninfer::test::moe
