// Fork coverage for SamplingConfig::repetition_penalty and prompt_presence, which upstream's
// vocabulary suite does not exercise. The oracle restates the adjusted-score formula documented
// for vocabulary_candidates() in ninfer/ops/sampling.h; it shares no code with the kernel.
#include "ops/suite.h"
#include "ops/op_tester.h"
#include "cuda_fixture.h"
#include "ninfer/ops/sampling.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::test;

std::uint64_t key(float score, int id) {
    if (score == 0) score = 0;
    const auto bits    = std::bit_cast<std::uint32_t>(score);
    const auto ordered = bits >> 31 ? ~bits : bits ^ 0x80000000U;
    return (std::uint64_t(ordered) << 32) | (UINT32_MAX - std::uint32_t(id));
}

// One IEEE FP32 multiply or divide, correctly rounded. A product of two FP32 values is exact in
// FP64; an FP64 quotient of FP32 operands rounds to the correctly rounded FP32 quotient because
// FP64 carries more than 2*24+2 significand bits.
float repetition_scaled(float x, float penalty) {
    const double exact = x < 0.0f ? double(x) * double(penalty) : double(x) / double(penalty);
    return static_cast<float>(exact);
}

struct RowSpec {
    float repetition;
    float presence;
    float frequency;
    float temperature;
    int top_k;
    bool prompt;
    bool counts;
    bool masked;
    bool negative; // all logits negative, so the sign-dependent multiply branch reaches the top
};

// Dyadic penalties keep every additive step exact; 0.8f and 1.25f rows have no additive
// penalties, so their scores are the rounded FP32 repetition product or quotient itself.
constexpr RowSpec kRows[] = {
    {2.0f, .25f, .125f, .75f, 20, true, true, false, false},  // penalize, all three penalties
    {0.5f, .25f, .125f, .75f, 7, true, false, false, true},   // boost negatives, overlay-only counts
    {0.8f, 0.0f, 0.0f, .75f, 20, true, true, false, false},   // rounded quotient boosts positives
    {0.8f, 0.0f, 0.0f, 0.0f, 20, false, true, false, true},   // greedy, rounded product, no prompt
    {1.25f, 0.0f, 0.0f, .75f, 20, true, true, true, false},   // grammar mask precedes penalties
    {1.0f, 0.0f, 0.0f, .75f, 20, true, false, false, false},  // neutral: prompt has no effect
    {2.0f, .25f, .125f, .75f, 20, true, true, true, false},   // inactive row: reads no operand
};
constexpr int kBatch = static_cast<int>(std::size(kRows));

int repetition_contract(int v, int t, int r, int k) {
    const int b = kBatch, domain = v * r - 3, steps = t - 1;
    const int words = (domain + 31) / 32;
    std::vector<std::uint16_t> logits(std::size_t(v) * t * b * r);
    std::vector<int> counts(std::size_t(domain) * b, 0), valid(b), prompt(words, 0);
    std::vector<int> drafts(std::size_t(std::max(1, steps)) * b);
    std::vector<std::uint32_t> masks(std::size_t(words) * t * b, UINT32_MAX);
    std::vector<ops::SamplingConfig> configs(b);
    for (int id = 0; id < domain; ++id)
        if (id % 7 == 3 || id == 31 || id == domain - 1)
            prompt[id / 32] |= std::bit_cast<int>(1U << (id % 32)); // bit 31 is the sign bit

    GuardedDeviceBuffer d_logits(logits.size() * 2), d_counts(counts.size() * 4),
        d_valid(std::size_t(b) * 4), d_drafts(drafts.size() * 4), d_masks(masks.size() * 4),
        d_prompt(prompt.size() * 4), d_configs(configs.size() * sizeof(ops::SamplingConfig)),
        d_keys(std::size_t(k) * t * b * r * 8),
        d_work(std::max<std::size_t>(
            256, ops::vocabulary_candidates_workspace_capacity_bytes(v, std::int64_t(t) * b, k)));
    MemoryArena workspace(d_work.span());

    for (int row = 0; row < b; ++row) {
        const auto& spec       = kRows[row];
        auto& c                = configs[row];
        c.temperature          = k == 1 ? 0.0f : spec.temperature;
        c.top_k                = spec.top_k;
        c.repetition_penalty   = spec.repetition;
        c.presence_penalty     = spec.presence;
        c.frequency_penalty    = spec.frequency;
        c.prompt_presence      = spec.prompt ? static_cast<const int*>(d_prompt.data()) : nullptr;
        c.token_counts         = spec.counts ? static_cast<int*>(d_counts.data()) + row * domain
                                             : nullptr;
        if (spec.masked)
            c.mask = {static_cast<const std::uint32_t*>(d_masks.data()) +
                          std::size_t(row) * t * words,
                      words};
        valid[row] = row == b - 1 ? 0 : t - row % t;
        if (row == b - 1) {
            // Inactive columns must read neither configs' counts, masks nor prompt bitsets.
            c.temperature     = std::numeric_limits<float>::quiet_NaN();
            c.token_counts    = reinterpret_cast<const int*>(std::uintptr_t(0x1000));
            c.prompt_presence = reinterpret_cast<const int*>(std::uintptr_t(0x3000));
            c.mask.words      = reinterpret_cast<const std::uint32_t*>(std::uintptr_t(0x2000));
        }
        if (spec.counts)
            for (int id = 0; id < domain; id += 5)
                counts[std::size_t(row) * domain + id] = 1 + (id / 5 + row) % 3;
        for (int col = 0; col < steps; ++col)
            drafts[std::size_t(row) * steps + col] = (col * 101 + row * 37 + 31) % domain;
        for (int col = 0; col < t; ++col)
            for (int id = 0; id < domain; ++id)
                if ((id + col) % 3 == 0)
                    masks[(std::size_t(row) * t + col) * words + id / 32] &= ~(1U << (id % 32));
    }
    for (int rank = 0; rank < r; ++rank)
        for (int row = 0; row < b; ++row)
            for (int col = 0; col < t; ++col)
                for (int local = 0; local < v; ++local) {
                    const int id    = rank * v + local;
                    const int phase = (id * 17 + col * 7 + row * 3) % 257;
                    // Multiples of 1/16 with at most seven significand bits are exact in BF16.
                    const float value = kRows[row].negative ? -float(phase % 128 + 1) * .0625F
                                                            : float(phase - 128) * .0625F;
                    logits[((std::size_t(rank) * b + row) * t + col) * v + local] =
                        id < domain ? f32_to_bf16(value) : f32_to_bf16(10000.0F);
                }

    d_logits.copy_from_host(logits.data(), logits.size() * 2);
    d_counts.copy_from_host(counts.data(), counts.size() * 4);
    d_valid.copy_from_host(valid.data(), valid.size() * 4);
    d_drafts.copy_from_host(drafts.data(), drafts.size() * 4);
    d_masks.copy_from_host(masks.data(), masks.size() * 4);
    d_prompt.copy_from_host(prompt.data(), prompt.size() * 4);
    d_configs.copy_from_host(configs.data(), configs.size() * sizeof(ops::SamplingConfig));
    d_keys.fill(0xa5);

    auto& device = cuda_environment().context;
    Tensor keys(d_keys.span(), DType::I64, {k, t, b, r});
    Tensor valid_view(d_valid.span(), DType::I32, {b});
    Tensor draft_view;
    if (steps) draft_view = Tensor(d_drafts.span(), DType::I32, {steps, b});
    const auto* cfg = static_cast<const ops::SamplingConfig*>(d_configs.data());
    for (int rank = 0; rank < r; ++rank) {
        Tensor input(d_logits.span().subspan(std::size_t(rank) * v * t * b * 2,
                                             std::size_t(v) * t * b * 2),
                     DType::BF16, {v, t, b});
        auto out = keys.slice(3, rank, 1);
        ops::vocabulary_candidates(input, rank * v, domain, cfg, valid_view, draft_view,
                                   ops::CandidateFormat::Keys, out, workspace,
                                   device.execution_view());
    }
    device.synchronize();

    std::vector<std::uint64_t> expected(std::size_t(k) * t * b * r, 0);
    for (int rank = 0; rank < r; ++rank)
        for (int row = 0; row < b; ++row)
            for (int col = 0; col < valid[row]; ++col) {
                const auto& c    = configs[row];
                const auto& spec = kRows[row];
                std::vector<std::pair<double, int>> candidates;
                for (int local = 0; local < v && rank * v + local < domain; ++local) {
                    const int id = rank * v + local;
                    if (spec.masked &&
                        !(masks[(std::size_t(row) * t + col) * words + id / 32] &
                          (1U << (id % 32))))
                        continue;
                    int count = spec.counts ? counts[std::size_t(row) * domain + id] : 0;
                    for (int j = 0; j < col; ++j) count += drafts[std::size_t(row) * steps + j] == id;
                    const bool in_prompt =
                        spec.prompt && ((std::uint32_t(prompt[id / 32]) >> (id % 32)) & 1U);
                    float penalized = bf16_to_f32(
                        logits[((std::size_t(rank) * b + row) * t + col) * v + local]);
                    if (in_prompt || count > 0)
                        penalized = repetition_scaled(penalized, spec.repetition);
                    const double score = double(penalized) -
                                         double(spec.presence) * (count > 0) -
                                         double(spec.frequency) * count;
                    candidates.emplace_back(score, id);
                }
                const int cap = c.temperature > 0 ? (c.top_k > 0 && c.top_k < 20 ? c.top_k : 20)
                                                  : 1;
                const int n = std::min(cap, int(candidates.size()));
                std::partial_sort(candidates.begin(), candidates.begin() + n, candidates.end(),
                                  [](const auto& a, const auto& b) {
                                      return a.first > b.first ||
                                             (a.first == b.first && a.second < b.second);
                                  });
                const auto index = (std::size_t(rank) * b + row) * t + col;
                for (int i = 0; i < n; ++i)
                    expected[index * k + i] = key(float(candidates[i].first), candidates[i].second);
            }

    const std::string label = "repetition v" + std::to_string(v) + " k" + std::to_string(k);
    int failures            = verify_exact((label + " keys").c_str(),
                                           from_device<std::uint64_t>(d_keys.data(), expected.size()),
                                           expected);
    failures += verify_exact((label + " counts read-only").c_str(),
                             from_device<int>(d_counts.data(), counts.size()), counts);
    failures += verify_exact((label + " prompt read-only").c_str(),
                             from_device<int>(d_prompt.data(), prompt.size()), prompt);
    failures += d_keys.verify_guards("repetition keys") +
                d_work.verify_guards("repetition workspace") +
                d_prompt.verify_guards("repetition prompt") +
                d_counts.verify_guards("repetition counts");
    if (workspace.used() != 0) {
        std::cerr << label << ": workspace left " << workspace.used() << " bytes in use\n";
        ++failures;
    }
    return failures;
}

} // namespace

void add_repetition_cases(ninfer::test::OpSuite& suite) {
    // Single-tile shards and multi-tile shards with a partial merge; two ranks place the
    // prompt bitset's global indexing across token_begin != 0.
    for (auto [v, t] : {std::array{257, 4}, std::array{124160, 2}})
        for (int cap : {1, 20})
            suite.add("vocabulary_candidates/repetition/v" + std::to_string(v) + "/t" +
                          std::to_string(t) + "/k" + std::to_string(cap),
                      [=] { return repetition_contract(v, t, 2, cap); }, {{"format", "bf16"}});
}
