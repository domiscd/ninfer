#include "ninfer/engine.h"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace ninfer;

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

RequestOptions request(std::uint32_t outputs, bool reuse = false) {
    RequestOptions r;
    r.execution.sampling.temperature    = 0.f;
    r.execution.requested_output_tokens = outputs;
    r.execution.allow_prefix_reuse      = reuse;
    return r;
}

PromptInput chat(std::string text, bool thinking = false) {
    PromptInput input;
    input.options.enable_thinking = thinking;
    input.messages.push_back({.role  = ChatRole::User,
                              .parts = {{.kind = MessagePartKind::Text, .text = std::move(text)}}});
    return input;
}

void verify_video(Engine& engine) {
    auto prompt = chat("Which two colors are shown in this video, in order? Only two color names.");
    MessagePart part;
    part.kind              = MessagePartKind::Media;
    part.media.kind        = MediaKind::Video;
    part.media.media_type  = "video/mp4";
    part.media.source_name = "red-blue.mp4";
    std::ifstream video(std::string(NINFER_SOURCE_DIR) +
                            "/tests/models/qwen4_exp/fixtures/red-blue.mp4",
                        std::ios::binary);
    part.media.bytes.assign(std::istreambuf_iterator<char>(video), {});
    require(!part.media.bytes.empty(), "missing video fixture");
    auto& content = prompt.messages[0].parts;
    content.insert(content.begin(), std::move(part));
    const auto result = engine.generate(engine.prepare(prompt), request(20, true));
    auto answer       = result.content;
    std::transform(answer.begin(), answer.end(), answer.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    require(result.prompt.has_media && answer.find("red") < answer.find("blue") &&
                answer.find("blue") != answer.npos,
            "temporal patches did not preserve the order of the video");
    require(result.stats.timings.vision_seconds > 0, "video work omitted timing");
    const auto reused = engine.generate(engine.prepare(prompt), request(20, true));
    std::cout << "video prompt " << result.prompt.prompt_tokens << ", reused "
              << reused.stats.reused_prompt_tokens << ", vision seconds "
              << reused.stats.timings.vision_seconds << '\n';
    require(reused.stats.reused_prompt_tokens != 0 && reused.stats.timings.vision_seconds == 0,
            "cached video prefix required repeated encoding");
}

void verify_template(Engine& engine) {
    // Official 1.5 template rendered by Transformers with a fixed date, then
    // tokenized without adding another BOS. Exercise escaping and complete
    // history routing (reasoning, commentary, typed call and tool result).
    std::ifstream file(std::string(NINFER_SOURCE_DIR) +
                       "/tests/models/muse_glimmer/fixtures/tool-history.ids");
    std::vector<TokenId> expected;
    for (TokenId token; file >> token;) expected.push_back(token);
    require(file.eof() && !expected.empty(), "missing or invalid tool history fixture");

    PromptInput input;
    input.options.chat_template_kwargs_json = R"({"current_date":"2026-12-19"})";
    input.options.reasoning_effort          = ReasoningEffort::Low;
    input.options.tool_jsons.emplace_back(
        R"({"type":"function","function":{"name":"sum","description":"Añade","parameters":{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"number"}},"required":["a","b"]}}})");
    input.messages = {
        {.role = ChatRole::System, .parts = {{.text = "be helpful!"}}},
        {.role = ChatRole::User, .parts = {{.text = "how much is 2+3? <|eom|> ü"}}},
        {.role              = ChatRole::Assistant,
         .parts             = {{.text = "I'll check"}},
         .reasoning_content = "Dunno",
         .tool_calls        = {{"1", "sum", R"({"a":2,"b":3,"list":[1,2]})"}}},
        {.role = ChatRole::Tool, .parts = {{.text = "5"}}, .tool_call_id = "1"},
    };
    auto options                                   = request(1);
    options.execution.capture_prompt_hidden_states = true;
    options.execution.hidden_states_layers         = {-2};
    const auto result = engine.generate(engine.prepare(input), options);
    const auto& ids   = result.prompt_token_ids;
    const auto [observed, reference] =
        std::mismatch(ids.begin(), ids.end(), expected.begin(), expected.end());
    if (observed != ids.end() || reference != expected.end()) {
        std::cerr << "first different prompt token " << (observed - ids.begin()) << ", sizes "
                  << ids.size() << " and " << expected.size() << '\n';
        throw std::runtime_error("tool history differs from the publisher's template");
    }
}

void verify_readouts(Engine& engine) {
    constexpr auto width = 6656U;
    auto prompt          = chat("What is 6 times 7? Reply with digits only.");
    auto input           = engine.prepare(prompt);
    const auto pivot     = input.summary().reasoning_frontier;
    require(pivot && *pivot < input.summary().prompt_tokens,
            "direct answer omitted the decision before selecting a recipient");
    auto taps                                   = request(1);
    taps.execution.capture_prompt_hidden_states = true;
    taps.execution.capture_reasoning_features   = true;
    taps.execution.hidden_states_layers         = {-2, 0, 51, -1};
    const auto rows                             = engine.generate(std::move(input), taps);
    const auto tokens                           = rows.prompt.prompt_tokens;
    require(rows.prompt_hidden_size == width && rows.prompt_token_ids.size() == tokens &&
                rows.prompt_token_types.size() == tokens &&
                rows.prompt_hidden_rows.size() == tokens * 4 * width &&
                rows.reasoning_features.size() == width,
            "invalid hidden-state shape");
    for (auto i = 0U; i < width; ++i) {
        const auto bits = rows.prompt_hidden_rows[(*pivot * 4 - 1) * width + i];
        require(std::bit_cast<float>(std::uint32_t(bits) << 16) == rows.reasoning_features[i],
                "reasoning features do not select the pre-recipient normalized row");
    }
    taps.execution.capture_reasoning_features = false;
    taps.execution.hidden_states_layers       = {0};
    const auto single                         = engine.generate(engine.prepare(prompt), taps);
    require(single.prompt_hidden_rows.size() == tokens * width, "invalid single hidden tap");
    for (auto t = 0U; t < tokens; ++t)
        require(std::equal(single.prompt_hidden_rows.data() + t * width,
                           single.prompt_hidden_rows.data() + (t + 1) * width,
                           rows.prompt_hidden_rows.data() + (t * 4 + 1) * width),
                "hidden taps are not in token-major order");

    std::vector<std::uint16_t> previous;
    for (const auto point : {HiddenStateTapPoint::AttnInput, HiddenStateTapPoint::AttnOutput,
                             HiddenStateTapPoint::MlpInput, HiddenStateTapPoint::MlpOutput}) {
        taps.execution.hidden_states_tap_point = point;
        auto captured                          = engine.generate(engine.prepare(prompt), taps);
        require(captured.prompt_hidden_rows.size() == tokens * width &&
                    captured.prompt_hidden_rows != previous &&
                    std::all_of(captured.prompt_hidden_rows.begin(),
                                captured.prompt_hidden_rows.end(),
                                [](std::uint16_t word) { return (word & 0x7f80U) != 0x7f80U; }),
                "missing, duplicated or non-finite block tap");
        previous = std::move(captured.prompt_hidden_rows);
    }
}

void verify_pressure(const char* path, bool use_draft) {
    EngineOptions options;
    options.artifact_path                     = path;
    options.context_cache.enabled             = false;
    options.context_cache.host_capacity_bytes = 0;
    options.max_context                       = use_draft ? 20480 : 12288;
    options.prefill_chunk                     = 256;
    options.max_concurrency                   = 2;
    options.use_cuda_graph                    = false;
    if (use_draft) {
        options.speculative.backend      = SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens = 7;
    }
    // One full context and two short private working sets fit. The two
    // extended histories cannot fit together even without writer copies.
    options.context_capacity =
        ContextCapacityPolicy::explicit_capacity((use_draft ? 600ULL : 400ULL) << 20);
    Engine engine(options);
    const auto count   = use_draft ? 19200U : 11400U;
    const auto prepare = [&](const std::string& phrase) {
        const auto seed = engine.tokenize_text(phrase);
        std::vector<TokenId> ids(count);
        for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = seed[i % seed.size()];
        return engine.prepare_tokens(std::move(ids));
    };
    auto a                                   = prepare("The sky is blue. ");
    auto b                                   = prepare("The grass is green. ");
    auto opts                                = request(48);
    opts.stop.include_model_defaults         = false;
    opts.output.raw                          = true;
    opts.execution.logprobs.enabled          = true;
    opts.execution.logprobs.prompt_positions = {0, 2048, count - 2};
    auto first                               = engine.submit(std::move(a), opts);
    auto second                              = engine.submit(std::move(b), opts);
    const auto check                         = [](const GenerationResult& r) {
        require(r.generated_token_ids.size() == 48 && r.prompt_logprobs.size() == 3 &&
                                            r.finish_reason == FinishReason::OutputLimit,
                                        "a paused request lost or duplicated output or prompt readouts");
    };
    check(first.wait());
    check(second.wait());
    const auto stats = engine.snapshot().runtime;
    std::cout << "preemptions " << stats.preemptions << ", replay " << stats.replay_restores
              << ", replayed tokens " << stats.replayed_tokens << '\n';
    require(stats.preemptions && stats.replay_restores && stats.replayed_tokens &&
                !stats.paused_requests && !stats.replaying_requests && !stats.running_requests,
            "pressure case did not complete and retire a replayed request");
}

void verify_invariance(const char* path, int draft_tokens) {
    EngineOptions options;
    options.artifact_path    = path;
    options.max_context      = 4096;
    options.max_concurrency  = 2;
    options.context_capacity = ContextCapacityPolicy::explicit_capacity(1ULL << 30);
    if (draft_tokens) {
        options.speculative.backend      = SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens = draft_tokens;
    }
    auto opts                           = request(80);
    opts.execution.logprobs.enabled     = true;
    opts.execution.allow_packed_prefill = true;
    opts.stop.include_model_defaults    = false;
    opts.output.raw                     = true;
    std::string text;
    for (int i = 0; i < 350; ++i) text += "The following row is padding. ";
    const auto long_prompt  = chat(text + "Write a short guide to growing apples from seeds.");
    const auto short_prompt = chat("Write a 250 word scene about a fox in the snow at sunset.");
    const auto compare      = [](const GenerationResult& a, const GenerationResult& b) {
        require(a.generated_token_ids.size() == 80 &&
                         b.generated_token_ids == a.generated_token_ids,
                     "greedy continuation depends on batching, graphs or chunking");
        require(a.token_logprobs.size() == 80 && b.token_logprobs.size() == 80,
                     "missing decode token logprobs");
        for (std::size_t i = 0; i < 80; ++i) {
            const auto before = a.token_logprobs[i].sampled.raw_logprob;
            const auto after  = b.token_logprobs[i].sampled.raw_logprob;
            if (before != after) {
                std::cerr << "logprob " << i << ": " << before << " vs " << after << '\n';
                throw std::runtime_error("logprob depends on batching, graphs or chunking");
            }
        }
    };
    GenerationResult first, second;
    for (bool graph : {false, true}) {
        options.prefill_chunk  = graph ? 3072 : 256;
        options.use_cuda_graph = graph;
        Engine engine(options);
        const auto a = engine.generate(engine.prepare(long_prompt), opts);
        const auto b = engine.generate(engine.prepare(short_prompt), opts);
        if (graph) {
            compare(first, a);
            compare(second, b);
        } else {
            first  = a;
            second = b;
        }
        auto short_input        = engine.prepare(short_prompt);
        auto long_input         = engine.prepare(long_prompt);
        auto shorter            = engine.submit(std::move(short_input), opts);
        auto longer             = engine.submit(std::move(long_input), opts);
        const auto joined_short = shorter.wait();
        const auto joined_long  = longer.wait();
        require(joined_long.stats.decode_by_batch.size() >= 2 &&
                    joined_long.stats.decode_by_batch[1].total.count,
                "no concurrent decode");
        compare(a, joined_long);
        compare(b, joined_short);
        std::cout << "graph " << graph << ", K " << draft_tokens << ", shared rounds "
                  << joined_long.stats.decode_by_batch[1].total.count << ": PASS" << std::endl;
    }
}

// A publishing request cuts its prefill after the leading system block, which leaves a short
// launch for the question. The read-only requests prefill the prompt whole, then resume from the
// state it published.
void verify_prefix_routes(const char* path) {
    EngineOptions options;
    options.artifact_path    = path;
    options.max_context      = 8192;
    options.prefill_chunk    = 3072;
    options.max_concurrency  = 1;
    options.context_capacity = ContextCapacityPolicy::explicit_capacity(1ULL << 30);
    Engine engine(options);
    auto read_only                                = request(16, true);
    read_only.execution.logprobs.enabled          = true;
    read_only.stop.include_model_defaults         = false;
    read_only.output.raw                          = true;
    read_only.execution.allow_prefix_publication  = false;
    auto publishing                               = read_only;
    publishing.execution.allow_prefix_publication = true;
    for (int rows : {30, 120, 200}) {
        std::string text = "Answer from this log of " + std::to_string(rows) + " entries.\n";
        for (int i = 0; i < rows; ++i)
            text += "Entry " + std::to_string(i) + ": " + std::to_string(i * 7 % 90) +
                    " valves for site " + std::to_string(i * 11 % 40) + ".\n";
        auto prompt = chat("Which site received the most valves? Explain briefly.");
        prompt.messages.insert(prompt.messages.begin(),
                               {.role = ChatRole::System, .parts = {{.text = text}}});
        const auto whole = engine.generate(engine.prepare(prompt), read_only);
        const auto cut   = engine.generate(engine.prepare(prompt), publishing);
        const auto hit   = engine.generate(engine.prepare(prompt), read_only);
        require(!whole.stats.reused_prompt_tokens && !cut.stats.reused_prompt_tokens &&
                    hit.stats.reused_prompt_tokens,
                "prefix route case did not cover whole, cut and resumed prefills");
        for (const auto* other : {&cut, &hit}) {
            require(whole.token_logprobs.size() == 16 && other->token_logprobs.size() == 16,
                    "missing prefix route logprobs");
            for (std::size_t i = 0; i < 16; ++i) {
                const auto before = whole.token_logprobs[i].sampled.raw_logprob;
                const auto after  = other->token_logprobs[i].sampled.raw_logprob;
                if (whole.generated_token_ids[i] == other->generated_token_ids[i] &&
                    before == after)
                    continue;
                std::cerr << "prompt " << whole.prompt.prompt_tokens << ", token " << i << ": "
                          << before << " vs " << after << '\n';
                throw std::runtime_error("output depends on the prefix route");
            }
        }
        std::cout << "prefix routes, prompt " << whole.prompt.prompt_tokens << ", reused "
                  << hit.stats.reused_prompt_tokens << ": PASS" << std::endl;
    }
}

void verify_scoring(const char* path) {
    EngineOptions options;
    options.artifact_path    = path;
    options.purpose          = EnginePurpose::CausalScoring;
    options.max_context      = 4096;
    options.prefill_chunk    = 1280;
    options.context_capacity = ContextCapacityPolicy::explicit_capacity(512ULL << 20);
    Engine engine(options);
    std::string text;
    for (int i = 0; i < 370; ++i) text += "The following row is padding. ";
    const auto tokens = engine.tokenize_text(text);
    require(tokens.size() > 2048, "scoring fixture does not wrap the sliding window");
    CausalScoreReadout capture;
    capture.capture_hidden_rows = true;
    const auto full             = engine.score_tokens(tokens, 1, capture);
    const auto plain            = engine.score_tokens(tokens, 1, {});
    require(full.hidden_size == 6656 && full.hidden_rows.size() == (tokens.size() - 1) * 6656 &&
                plain.hidden_rows.empty() && !plain.hidden_size &&
                full.target_logprobs == plain.target_logprobs,
            "hidden capture changed causal scores");
    const auto suffix = engine.score_tokens(tokens, 1325, capture);
    require(suffix.hidden_rows.size() == (tokens.size() - 1325) * 6656 &&
                std::equal(suffix.hidden_rows.begin(), suffix.hidden_rows.end(),
                           full.hidden_rows.begin() + 1324 * 6656),
            "causal hidden rows do not start at first_target - 1");
}

void verify_generation(Engine& engine) {
    auto prompt       = chat("What is 6 times 7? Reply with digits only.");
    const auto result = engine.generate(engine.prepare(prompt), request(16));
    require(result.content.find("42") != result.content.npos && result.reasoning.empty() &&
                result.finish_reason == FinishReason::StopToken,
            "direct generation did not publish a clean answer");
    auto budget                      = request(64);
    budget.execution.thinking.budget = 4;
    auto thinking                    = chat("Compute 17 times 23. Reply with digits only.", true);
    const auto forced                = engine.generate(engine.prepare(thinking), budget);
    require(forced.reasoning_tokens == 4 && forced.stats.thinking.applied &&
                forced.stats.thinking.injected_tokens != 0 && !forced.content.empty(),
            "reasoning control did not complete a user-directed message");

    // Cross the window in one prefill, then exercise append/verify, terminal
    // settlement, cache recovery and a fresh computation of the same history.
    std::string text;
    for (int i = 0; i < 380; ++i) text += "The following row is padding. ";
    auto count   = chat(text + "List the integers from 1 to 40, separated by a comma and a space.");
    auto options = request(48, true);
    const auto long_run = engine.generate(engine.prepare(count), options);
    require(long_run.prompt.prompt_tokens > 2048 && long_run.prompt.prompt_tokens < 3072 &&
                long_run.stats.speculative.backend == SpeculativeBackend::DFlash2 &&
                long_run.stats.speculative.accepted_tokens &&
                long_run.generated_token_ids.size() == 48,
            "DFlash2 did not verify and accept proposals across a ring overwrite");
    const auto reused = engine.generate(engine.prepare(count), options);
    require(reused.stats.reused_prompt_tokens > 2048 &&
                reused.generated_token_ids == long_run.generated_token_ids,
            "cached count lost its prompt state or deterministic continuation");

    auto sample                                 = request(40);
    sample.execution.sampling.temperature       = .8f;
    sample.execution.sampling.top_p             = .9f;
    sample.execution.sampling.seed              = 735;
    sample.execution.sampling.frequency_penalty = .2f;
    auto prose  = chat("Write a short story about a fox in the snow.");
    auto first  = engine.generate(engine.prepare(prose), sample);
    auto second = engine.generate(engine.prepare(prose), sample);
    require(!first.generated_token_ids.empty() &&
                first.generated_token_ids == second.generated_token_ids &&
                first.stats.speculative.drafted_tokens != 0,
            "seeded speculative generation did not reproduce the conditional path");
    auto a = engine.submit(engine.prepare(count), request(30, true));
    auto b = engine.submit(engine.prepare(prompt), request(16));
    require(a.wait().generated_token_ids.size() == 30 &&
                b.wait().content.find("42") != std::string::npos,
            "mixed-budget concurrent requests lost a continuation");
}

} // namespace

int main(int argc, char** argv) {
    const auto* path = std::getenv("NINFER_TEST_MUSE_GLIMMER_ARTIFACT");
    if (!path || !*path) {
        std::cout << "skip: set NINFER_TEST_MUSE_GLIMMER_ARTIFACT to the full NVFP4 artifact\n";
        return 77;
    }
    try {
        if (argc >= 2 && std::string_view(argv[1]) == "pressure") {
            verify_pressure(path, argc >= 3);
            return 0;
        }
        if (argc >= 2 && std::string_view(argv[1]) == "invariance") {
            verify_prefix_routes(path);
            verify_invariance(path, argc >= 3 ? std::stoi(argv[2]) : 0);
            return 0;
        }
        ninfer::EngineOptions options;
        options.artifact_path              = path;
        options.max_context                = 4096;
        options.prefill_chunk              = 3072;
        options.max_concurrency            = 2;
        options.use_cuda_graph             = argc < 2 || std::stoi(argv[1]) != 0;
        options.enable_vision              = true;
        options.observability.gpu_timing   = true;
        options.vision_memory_budget_bytes = 256ULL << 20;
        options.context_capacity = ninfer::ContextCapacityPolicy::explicit_capacity(1536ULL << 20);
        options.speculative.backend      = ninfer::SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens = argc < 3 ? 7 : std::stoul(argv[2]);
        {
            ninfer::Engine engine(options);
            verify_generation(engine);
            verify_video(engine);
            verify_readouts(engine);
            verify_template(engine);
        }
        verify_scoring(path);
        std::cout
            << "Muse Glimmer real generation, cache, sampling, video, DFlash2 and readouts: PASS\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
