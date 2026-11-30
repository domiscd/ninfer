#include "fixture.h"
#include "core/decode_graph.h"

namespace ninfer::test::moe {
namespace {
// Token validity in flattened [width,rows] order. Dead tokens write zero (Write) or preserve
// the exact residual bits (AddResidual), including NaN seeds; live tokens keep the complete
// FP64 oracle. Graph replay changes only the valid-column contents.
int complete_validity(Fixture& fixture, CudaExecutionView execution, int tokens, int width,
                      bool sparse_rows = false) {
    const auto batch = fixture.batch(tokens);
    DeviceBatch input(batch);
    GuardedDeviceBuffer output_storage(batch.input.size() * 2);
    Tensor output(output_storage.span(), DType::BF16, {kHidden, tokens});
    std::vector<int> columns(tokens / width);
    auto valid = to_device(columns);
    const ops::MoeTokenValidity validity{Tensor(valid.span(), DType::I32, {tokens / width}), width};
    const auto& profile = fixture.profile();
    int failures        = 0;
    for (const auto mode : {ops::MoeEpilogue::Write, ops::MoeEpilogue::AddResidual}) {
        const auto bytes = ops::topk_softmax_swiglu_moe_workspace_capacity_bytes(
            profile, ops::ExpertSubsetKind::All, mode, tokens, tokens);
        GuardedDeviceBuffer scratch(bytes);
        MemoryArena arena(scratch.span());
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
        definition.capture(execution.stream(), [&] {
            ops::topk_softmax_swiglu_moe(input.x, profile, fixture.weights(), {}, mode, output,
                                         validity, arena, execution);
        });
        graph.instantiate(definition);
        for (int replay = 0; replay < 2; ++replay) {
            for (std::size_t row = 0; row < columns.size(); ++row)
                columns[row] = sparse_rows ? (row == std::size_t(replay + 1) ? width - replay : 0)
                                           : int((row + replay) % (width + 1));
            valid.copy_from_host(columns.data(), valid.size());
            auto seed     = batch.residual;
            auto expected = batch.complete;
            for (int t = 0; t < tokens; ++t) {
                const bool live = t % width < columns[t / width];
                for (int h = 0; h < kHidden; ++h) {
                    const auto index = std::size_t(t) * kHidden + h;
                    if (!live) {
                        seed[index]     = h % 2 ? 0x7fc1 : 0x8000;
                        expected[index] = 0;
                    } else if (mode == ops::MoeEpilogue::Write) {
                        expected[index] -= bf16_to_f32(batch.residual[index]);
                    }
                }
            }
            output_storage.copy_from_host(seed.data(), seed.size() * 2);
            graph.launch(execution.stream());
            cuda_synchronize(execution.stream());
            const auto bits = from_device<std::uint16_t>(output.data, seed.size());
            auto actual     = from_device_bf16(output.data, seed.size());
            const std::string label = "complete validity T=" + std::to_string(tokens) +
                                      " width=" + std::to_string(width) +
                                      " replay=" + std::to_string(replay);
            for (int t = 0; t < tokens; ++t) {
                if (t % width < columns[t / width]) continue;
                for (int h = 0; h < kHidden; ++h) {
                    const auto index         = std::size_t(t) * kHidden + h;
                    const auto expected_bits = mode == ops::MoeEpilogue::Write ? 0 : seed[index];
                    if (bits[index] != expected_bits) {
                        if (!failures)
                            std::cerr << label << ": dead token " << t << " changed its output\n";
                        ++failures;
                    }
                    actual[index] = 0;
                }
            }
            failures += verify_reduction(label, actual, expected, kCompleteA16);
            failures += scratch.verify_guards(label + " scratch") +
                        output_storage.verify_guards(label + " output");
        }
        if (arena.used() || arena.peak_used() != bytes) {
            std::cerr << "complete validity workspace mismatch\n";
            ++failures;
        }
    }
    return failures;
}
} // namespace

int test_complete(Fixture& fixture, CudaExecutionView execution) {
    const auto& profile          = fixture.profile();
    const bool q8                = profile.routed.ffn.gate_up_type == QType::Q8_G32_FP16;
    const bool q5                = profile.routed.ffn.down_type == QType::Q5_G64_FP16;
    const std::vector<int> cases = q8   ? std::vector<int>{1, 2, 19, 20, 383, 384, 768}
                                   : q5 ? std::vector<int>{1, 2, 15, 16, 46, 47, 768, 4097}
                                        : std::vector<int>{1, 2, 15, 16, 46, 47, 768};
    int failures                 = 0;
    std::size_t witness          = 0;
    for (int tokens : cases) {
        const auto batch = fixture.batch(tokens, tokens == 1 ? 1 : 0);
        DeviceBatch input(batch);
        GuardedDeviceBuffer storage(batch.residual.size() * 2);
        storage.copy_from_host(batch.residual.data(), storage.bytes());
        Tensor output(storage.span(), DType::BF16, {kHidden, tokens});
        const auto bytes = ops::topk_softmax_swiglu_moe_workspace_capacity_bytes(
            profile, ops::ExpertSubsetKind::All, ops::MoeEpilogue::AddResidual, tokens, tokens);
        witness = std::max(witness, bytes);
        GuardedDeviceBuffer scratch(bytes);
        GuardedDeviceBuffer observed(std::size_t(kTopK) * tokens * sizeof(std::int32_t));
        Tensor selected(observed.span(), DType::I32, {kTopK, tokens});
        MemoryArena arena(scratch.span());
        const auto run = [&] {
            cuda_check(cudaMemcpyAsync(output.data, input.residual.data, output.bytes(),
                                       cudaMemcpyDeviceToDevice, execution.stream()),
                       "seed residual");
            ops::topk_softmax_swiglu_moe(input.x, profile, fixture.weights(), {},
                                         ops::MoeEpilogue::AddResidual, output, {}, arena,
                                         execution, {}, &selected);
        };
        if (q5 && tokens == 2) {
            cudaGraph_t graph;
            cudaGraphExec_t executable;
            cuda_check(cudaStreamBeginCapture(execution.stream(), cudaStreamCaptureModeGlobal),
                       "capture MoE");
            run();
            cuda_check(cudaStreamEndCapture(execution.stream(), &graph), "end MoE capture");
            cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
                       "instantiate MoE");
            for (int i = 0; i < 2; ++i) {
                cuda_check(cudaGraphLaunch(executable, execution.stream()), "replay MoE");
            }
            cuda_synchronize(execution.stream());
            cuda_check(cudaGraphExecDestroy(executable), "destroy MoE executable");
            cuda_check(cudaGraphDestroy(graph), "destroy MoE graph");
        } else {
            run();
            cuda_synchronize(execution.stream());
        }
        const std::string label = "complete MoE T=" + std::to_string(tokens);
        failures += verify_reduction(label, from_device_bf16(output.data, batch.complete.size()),
                                     batch.complete, kCompleteA16);
        failures += storage.verify_guards(label);
        failures += scratch.verify_guards(label + " scratch");
        failures += observed.verify_guards(label + " observed routes");
        failures += verify_exact("complete routed IDs", from_device<int>(selected.data, batch.ids.size()), batch.ids);
        failures +=
            verify_exact("complete input preservation",
                         from_device<std::uint16_t>(input.x.data, batch.input.size()), batch.input);
        if (arena.used() != 0 || arena.peak_used() != bytes) {
            std::cerr << label << " workspace mismatch\n";
            ++failures;
        }
        if (tokens == 1) {
            for (const auto device :
                 {Device::cpu(), Device::cuda(execution.device().index() + 1)}) {
                auto invalid   = input.x;
                invalid.device = device;
                bool rejected  = false;
                try {
                    ops::topk_softmax_swiglu_moe(invalid, profile, fixture.weights(), {},
                                                 ops::MoeEpilogue::Write, output, {}, arena,
                                                 execution);
                } catch (const std::invalid_argument&) { rejected = true; }
                if (!rejected) {
                    std::cerr << "accepted a mismatched device\n";
                    ++failures;
                }
            }
        }
    }
    if (ops::topk_softmax_swiglu_moe_workspace_capacity_bytes(
            profile, ops::ExpertSubsetKind::All, ops::MoeEpilogue::AddResidual, 1, cases.back()) != witness) {
        std::cerr << "complete MoE interval capacity mismatch\n";
        ++failures;
    }
    // Write cannot consume the old destination, including when it contains NaNs.
    for (int tokens : {1, q8 ? 20 : 47}) {
        auto batch = fixture.batch(tokens);
        DeviceBatch input(batch);
        DeviceBuffer buffer(execution.device(), batch.input.size() * 2);
        buffer.fill(0xff);
        Tensor output(buffer.span(), DType::BF16, {kHidden, tokens});
        DeviceBuffer scratch(execution.device(),
                             ops::topk_softmax_swiglu_moe_workspace_capacity_bytes(
                                 profile, ops::ExpertSubsetKind::All, ops::MoeEpilogue::Write, tokens, tokens));
        MemoryArena arena(scratch.span());
        ops::topk_softmax_swiglu_moe(input.x, profile, fixture.weights(), {}, ops::MoeEpilogue::Write,
                                     output, {}, arena, execution);
        cuda_synchronize(execution.stream());
        auto reference = batch.complete;
        for (std::size_t i = 0; i < reference.size(); ++i) {
            reference[i] -= bf16_to_f32(batch.residual[i]);
        }
        failures +=
            verify_reduction("complete Write", from_device_bf16(output.data, reference.size()),
                             reference, kCompleteA16);
    }
    failures += complete_validity(fixture, execution, 18, 2);
    if (!q8) failures += complete_validity(fixture, execution, 768, 16, true);
    if (q5) failures += complete_validity(fixture, execution, 4098, 3);
    return failures;
}
} // namespace ninfer::test::moe
