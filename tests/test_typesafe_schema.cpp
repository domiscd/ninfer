#include "serve/typesafe_systemone.h"
#include "serve/http_server.h"
#include "serve/openai_chat.h"
#include "text/grammar.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;
using namespace ninfer::serve;

int check(bool condition, const std::string& label) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << label << '\n';
    return 1;
}

bool close_to(double a, double b, double eps = 1e-5) { return std::fabs(a - b) < eps; }

// An independent base64 encoder (RFC 4648 with padding) for expected data URIs.
std::string encode64(const std::string& bytes) {
    static const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    unsigned value = 0;
    int bits       = 0;
    for (const unsigned char c : bytes) {
        value = (value << 8U) | c;
        bits += 8;
        while (bits >= 6) {
            bits -= 6;
            out += alphabet[(value >> static_cast<unsigned>(bits)) & 63U];
        }
    }
    if (bits > 0) { out += alphabet[(value << static_cast<unsigned>(6 - bits)) & 63U]; }
    while (out.size() % 4 != 0) { out += '='; }
    return out;
}

// The prompt text of content that must hold no image.
std::string text_of(const SystemOneContent& content) {
    return content.has_images() ? std::string("<has images>") : content.text();
}

} // namespace

int main() {
    int failures = 0;

    // 1. Mathematics: Softmax normalized probabilities
    {
        const auto empty_p = softmax_probabilities({});
        failures += check(empty_p.empty(), "softmax empty input");

        const auto single_p = softmax_probabilities({2.5});
        failures +=
            check(single_p.size() == 1 && close_to(single_p[0], 1.0), "softmax single candidate");

        const auto equal_p = softmax_probabilities({1.0, 1.0, 1.0});
        failures += check(equal_p.size() == 3 && close_to(equal_p[0], 1.0 / 3.0) &&
                              close_to(equal_p[1], 1.0 / 3.0) && close_to(equal_p[2], 1.0 / 3.0),
                          "softmax equal logprobs");

        // Extreme difference (numerical stability, no overflow/NaN)
        const auto extreme_p = softmax_probabilities({1000.0, -1000.0});
        failures += check(extreme_p.size() == 2 && close_to(extreme_p[0], 1.0) &&
                              close_to(extreme_p[1], 0.0),
                          "softmax extreme logprobs");

        // Sum to 1.0 check
        const auto multi_p = softmax_probabilities({-0.1, -1.2, -3.4, -0.5});
        double sum         = 0.0;
        for (double p : multi_p) { sum += p; }
        failures += check(close_to(sum, 1.0), "softmax probabilities sum to 1.0");

        // Independent formula on moderate represented inputs, evaluated in long double.
        const std::vector<double> oracle_lps{-2.0, -3.5, -6.0};
        for (const double temperature : {0.25, 1.0, 4.0}) {
            long double denominator = 0.0L;
            for (const double lp : oracle_lps) {
                denominator += std::exp(static_cast<long double>(lp) / temperature);
            }
            const auto actual = softmax_probabilities(oracle_lps, temperature);
            for (std::size_t i = 0; i < actual.size(); ++i) {
                const long double expected =
                    std::exp(static_cast<long double>(oracle_lps[i]) / temperature) / denominator;
                failures += check(close_to(actual[i], static_cast<double>(expected), 1e-12),
                                  "temperature softmax agrees with independent formula");
            }
        }
        // Reproduced by a real Qwen3.8 decision: scaling negative scores before applying the
        // old -9900 floor incorrectly turned a confident B into a uniform/A result.
        const auto cold = softmax_probabilities({-8.0, -0.2}, 1e-6);
        failures += check(cold[0] == 0.0 && cold[1] == 1.0,
                          "low temperature preserves the actual winner");
        const auto tiny = softmax_probabilities({-8.0, -0.2},
                                                std::numeric_limits<double>::denorm_min());
        failures += check(tiny[0] == 0.0 && tiny[1] == 1.0,
                          "smallest positive temperature remains well-defined");
        const auto shifted = softmax_probabilities({-10008.0, -10000.2}, 0.25);
        const auto unshifted = softmax_probabilities({-8.0, -0.2}, 0.25);
        failures += check(close_to(shifted[0], unshifted[0], 1e-12) &&
                              close_to(shifted[1], unshifted[1], 1e-12),
                          "finite scores remain valid below the old sentinel threshold");
        const double masked = -std::numeric_limits<double>::infinity();
        const auto mixed = softmax_probabilities({masked, -4.0, -2.0}, 10000.0);
        failures += check(mixed[0] == 0.0 && mixed[2] > mixed[1],
                          "unavailable candidates stay zero at high temperature");
        const auto unavailable = softmax_probabilities({masked, masked}, 0.1);
        failures += check(unavailable[0] == 0.5 && unavailable[1] == 0.5,
                          "all unavailable candidates retain uniform fallback");
    }

    // 2. Confidence. Choice: 1 - (1 - max) / (1 - 1/n). Score: 1 - E|level - mode| divided by the
    // same distance for a uniform distribution, floor(n^2/4)/n. Expected values are TypeSafe's
    // published documentation examples.
    {
        failures += check(close_to(calculate_choice_confidence({}), 0.0), "choice confidence empty");
        failures += check(close_to(calculate_choice_confidence({0.7}), 1.0), "choice single option");
        failures += check(close_to(calculate_choice_confidence({1.0 / 3, 1.0 / 3, 1.0 / 3}), 0.0),
                          "choice uniform is 0");
        failures += check(close_to(calculate_choice_confidence({0.61, 0.35, 0.04}), 0.415),
                          "choice doc example 0.61 of 3");
        failures += check(close_to(calculate_choice_confidence({0.34, 0.40, 0.02, 0.24}), 0.2),
                          "choice doc example 0.40 of 4");
        failures += check(close_to(calculate_choice_confidence({0.0, 0.74, 0.0, 0.0, 0.26}), 0.675),
                          "choice doc example 0.74 of 5");

        failures += check(close_to(calculate_score_confidence({0.0, 0.57, 0.43}), 0.355),
                          "score doc example 3 levels split");
        failures += check(close_to(calculate_score_confidence({0.0, 0.74, 0.26}), 0.61),
                          "score doc example 3 levels");
        failures += check(close_to(calculate_score_confidence({0.0, 0.0, 0.48, 0.52}), 0.52),
                          "score doc example 4 levels credits the adjacent level");
        failures += check(close_to(calculate_score_confidence({0.0, 0.14, 0.86, 0.0, 0.0}),
                                   1.0 - 0.14 / 1.2),
                          "score doc example 5 levels");
        failures += check(close_to(calculate_score_confidence({0.0, 0.0, 0.0, 1.0}), 1.0),
                          "score certain level");
        failures += check(close_to(calculate_score_confidence({0.25, 0.25, 0.25, 0.25}), 0.0),
                          "score uniform is 0");
        failures += check(close_to(calculate_score_confidence({1.0}), 1.0), "score single level");
        failures += check(close_to(calculate_score_confidence({0.5, 0.0, 0.0, 0.0, 0.5}), 0.0),
                          "score split between the ends clamps to 0");
        // Ties take the first level: 0.47/0.47/0.06 measures distance from level 0.
        failures += check(
            close_to(calculate_score_confidence({0.47, 0.47, 0.06, 0.0, 0.0, 0.0, 0.0, 0.0}),
                     1.0 - (0.47 + 2 * 0.06) / 2.0),
            "score tie measured from the first mode");

        failures += check(close_to(calculate_expected_score({0.0, 0.95, 0.05}), 1.05),
                          "expected score");
        failures += check(close_to(calculate_expected_score({0.25, 0.25, 0.25, 0.25}), 1.5),
                          "expected score uniform");
    }

    // 3. Labels
    {
        failures += check(choice_label_for_index(0, false) == "A" &&
                              choice_label_for_index(25, false) == "Z" &&
                              choice_label_for_index(26, false) == "a" &&
                              choice_label_for_index(52, false) == "0" &&
                              choice_label_for_index(61, false) == "9" &&
                              choice_label_for_index(62, false).empty(),
                          "single-token labels A-Z, a-z, 0-9");
        failures += check(choice_label_for_index(0, true) == "A0" &&
                              choice_label_for_index(9, true) == "A9" &&
                              choice_label_for_index(10, true) == "B0" &&
                              choice_label_for_index(254, true) == "Z4",
                          "two-token labels letter then digit");
        failures += check(systemone_billed_input_tokens(400, 0, true) == 400 &&
                              systemone_billed_input_tokens(420, 380, false) == 40 &&
                              systemone_billed_input_tokens(50, 80, false) == 0,
                          "state billed once, later branches bill fresh tokens");
        failures += check(systemone_executed_model("qwen3.8-27b", 1.0) == "qwen3.8-27b" &&
                              systemone_executed_model("qwen3.8-27b", 1.5) == "qwen3.8-27b-t1.5",
                          "answers report the executed model and its temperature");
    }

    const auto plus = [](Json body, const char* key, Json value) {
        body[key] = std::move(value);
        return body;
    };
    const auto request_with = [](Json questions) {
        return Json{{"model", "jev-latest"}, {"state", "Help! My payouts have been failing."},
                    {"questions", std::move(questions)}};
    };

    // 4. Prompts for the request shapes production clients send are fixed text: a change moves
    // every calibrated threshold.
    {
        const SystemOneRequest request = parse_systemone_request(request_with(Json{
            {"inicial", {{"type", "noul"},
                         {"instructions", "Is this the initial petition?"},
                         {"criteria", {{"true", "Petition"}, {"false", "Other document"}}}}},
            {"department", {{"type", "choice"},
                            {"instructions", "Which team?"},
                            {"criteria", {{"billing", "Payments"}, {"technical", nullptr}}}}},
            {"move", {{"type", "choice"},
                      {"instructions", "Pick"},
                      {"criteria", {{"A", "left"}, {"B", "right"}, {"C", nullptr}}}}},
            {"frustration", {{"type", "score"},
                             {"instructions", "How frustrated?"},
                             {"criteria", Json::array({"Calm", "Angry"})}}}}));
        failures += check(text_of(build_question_prompt(request.questions[0])) ==
                              "Question: Is this the initial petition?\n\nCriteria:\n"
                              "- Yes: Petition\n- No: Other document\n\n"
                              "Answer with only Yes or No:\n",
                          "noul prompt text unchanged");
        failures += check(text_of(build_question_prompt(request.questions[1])) ==
                              "Question: Which team?\n\nOptions:\n- A: [billing] Payments\n"
                              "- B: [technical]\n\n"
                              "Select the best option. Answer with only the option letter:\n",
                          "lettered choice prompt text unchanged");
        failures += check(text_of(build_question_prompt(request.questions[2])) ==
                              "Question: Pick\n\nOptions:\n- A: left\n- B: right\n- C\n\n"
                              "Select the best option. Answer with only the option letter:\n",
                          "verbatim single-character keys unchanged");
        failures += check(text_of(build_question_prompt(request.questions[3])) ==
                              "Question: How frustrated?\n\nRating levels:\n- 0: Calm\n"
                              "- 1: Angry\n\nSelect the rating level that best applies. "
                              "Answer with only the level number:\n",
                          "score prompt text unchanged");
        // The Chat messages a text-only request runs as: string contents, and an explicit
        // prefix boundary as a single text part.
        SystemOneMessages messages = build_systemone_messages(request);
        failures += check(systemone_chat_messages(messages, request.images) ==
                              Json::array({Json{{"role", "system"},
                                                {"content",
                                                 "You are an evaluation assistant. State to "
                                                 "evaluate:\nHelp! My payouts have been failing."}}}),
                          "text-only shared prefix is the system string");
        messages.back().cache_breakpoint = true;
        messages.push_back(SystemOneTurn{.content = build_question_prompt(request.questions[0])});
        const Json chat = systemone_chat_messages(messages, request.images);
        failures += check(
            chat[0]["content"] ==
                    Json::array({Json{{"type", "text"},
                                      {"text", "You are an evaluation assistant. State to "
                                               "evaluate:\nHelp! My payouts have been failing."},
                                      {"prompt_cache_breakpoint", Json{{"mode", "explicit"}}}}}) &&
                chat[1] == Json{{"role", "user"},
                                {"content", text_of(build_question_prompt(request.questions[0]))}},
            "text-only prefix boundary and question turn");
        failures += check(first_token_candidates(request.questions[0]) ==
                                  std::vector<std::string>{"Yes", "No"} &&
                              first_token_candidates(request.questions[1]) ==
                                  std::vector<std::string>{"A", "B"} &&
                              first_token_candidates(request.questions[3]) ==
                                  std::vector<std::string>{"0", "1"},
                          "first-token candidates");
    }

    // 5. Inputs Jev accepts that earlier builds rejected or rendered wrongly.
    {
        const SystemOneRequest request = parse_systemone_request(request_with(Json{
            {"nulls", {{"type", "noul"},
                       {"instructions", "Urgent?"},
                       {"criteria", {{"true", nullptr}, {"false", nullptr}}}}},
            {"criteria_only", {{"type", "noul"}, {"criteria", {{"true", "Time-sensitive"}}}}},
            {"bare_choice", {{"type", "choice"}, {"criteria", {{"x", nullptr}, {"y", nullptr}}}}},
            {"one_level", {{"type", "score"}, {"criteria", Json::array({"Only"})}}},
            {"structured_levels",
             {{"type", "score"},
              {"instructions", "Rate"},
              {"criteria", Json::array({"Calm", Json{{"level", "Upset"}}, Json::array({"a", "b"})})}}},
            {"extra_field", {{"type", "noul"}, {"instructions", "Q?"}, {"foo", 1}}}}));
        const std::string nulls = text_of(build_question_prompt(request.questions[0]));
        failures += check(nulls.find("null") == std::string::npos &&
                              nulls.find("Criteria") == std::string::npos,
                          "null noul criteria are undescribed");
        failures += check(text_of(build_question_prompt(request.questions[1]))
                              .starts_with("Question: Based on the criteria below"),
                          "criteria-only noul gets a default question");
        failures += check(text_of(build_question_prompt(request.questions[2]))
                              .starts_with("Question: Which option best fits the state?"),
                          "choice without instructions");
        failures += check(request.questions[3].score_levels.size() == 1,
                          "one-level score accepted");
        failures += check(request.questions[4].score_legend[1] == Json{{"level", "Upset"}} &&
                              request.questions[4].score_legend[2] == Json::array({"a", "b"}),
                          "structured levels kept for the legend");
    }

    // 6. Large choices: up to 62 options take one token each; 63 to 255 take a letter and a digit.
    {
        const auto options = [](std::size_t n) {
            Json criteria = Json::object();
            for (std::size_t i = 0; i < n; ++i) { criteria["o" + std::to_string(i)] = nullptr; }
            return criteria;
        };
        const auto question_for = [&](std::size_t n) {
            return parse_systemone_request(request_with(Json{
                {"d", {{"type", "choice"}, {"instructions", "Which?"}, {"criteria", options(n)}}}}))
                .questions[0];
        };
        const SystemOneQuestion q62 = question_for(62);
        failures += check(!q62.two_token_labels && q62.choice_options[61].label == "9",
                          "62 options stay single-token");
        const SystemOneQuestion q63 = question_for(63);
        failures += check(q63.two_token_labels && q63.choice_options[0].label == "A0" &&
                              q63.choice_options[62].label == "G2",
                          "63 options use letter-digit labels");
        failures += check(first_token_candidates(q63) ==
                              std::vector<std::string>{"A", "B", "C", "D", "E", "F", "G"},
                          "two-token first position reads the label letters");
        const std::string prompt = text_of(build_question_prompt(q63));
        failures += check(prompt.find("- A0: [o0]\n") != std::string::npos &&
                              prompt.find("only the option code") != std::string::npos,
                          "two-token prompt");
        const SystemOneQuestion q255 = question_for(255);
        failures += check(q255.choice_options[254].label == "Z4" &&
                              first_token_candidates(q255).size() == 26,
                          "255 options span A0 to Z4");
    }

    // 7. Rejections in TypeSafe's shapes and statuses.
    {
        const auto rejected = [&](const Json& body, int status, const std::string& label) {
            try {
                (void)parse_systemone_request(body);
            } catch (const SystemOneError& error) {
                if (error.status() == status) { return error.detail(); }
                std::cerr << "FAIL (status " << error.status() << "): " << label << '\n';
                ++failures;
                return Json();
            }
            std::cerr << "FAIL (accepted): " << label << '\n';
            ++failures;
            return Json();
        };
        const Json noul{{"type", "noul"}, {"instructions", "Urgent?"}};

        Json detail = rejected(Json{{"model", "jev-latest"}, {"questions", {{"n", noul}}}}, 422,
                               "missing state");
        failures += check(detail.is_array() && detail[0]["type"] == "missing" &&
                              detail[0]["loc"] == Json::array({"body", "state"}),
                          "missing state is a pydantic error list");
        detail = rejected(Json{{"model", "jev-latest"}, {"state", 5}, {"questions", {{"n", noul}}}},
                          422, "numeric state");
        failures += check(detail.size() == 3 && detail[0]["type"] == "string_type" &&
                              detail[0]["loc"] == Json::array({"body", "state", "str"}),
                          "content union reports each member");
        detail = rejected(Json{{"state", "s"}, {"questions", Json::object()}}, 422,
                          "missing model and empty questions");
        failures += check(detail.size() == 2 && detail[1]["type"] == "too_short",
                          "every schema violation is listed");
        detail = rejected(request_with(Json{{"n", {{"instructions", "Q?"}}}}), 422, "missing type");
        failures += check(detail[0]["type"] == "union_tag_not_found", "missing type tag");
        detail = rejected(request_with(Json{{"n", {{"type", "noul"}, {"instructions", 5}}}}), 422,
                          "numeric instructions");
        failures += check(detail[0]["loc"] ==
                              Json::array({"body", "questions", "n", "noul", "instructions", "str"}),
                          "question errors carry the type in their location");
        detail = rejected(request_with(Json{{"s", {{"type", "score"},
                                                   {"instructions", "Q?"},
                                                   {"criteria", Json::array({"a", nullptr})}}}}),
                          422, "null score level");
        failures += check(detail[0]["loc"] ==
                              Json::array({"body", "questions", "s", "score", "criteria", 1, "str"}),
                          "null score level");
        rejected(request_with(Json{{"s", {{"type", "score"}, {"criteria", Json::array()}}}}), 422,
                 "zero score levels");
        rejected(request_with(Json{{"n", {{"type", "noul"}, {"criteria", "yes"}}}}), 422,
                 "string noul criteria");
        rejected(request_with(Json{{"d", {{"type", "choice"}, {"criteria", Json::array()}}}}), 422,
                 "array choice criteria");

        failures += check(rejected(plus(request_with(Json{{"n", noul}}), "stream", true),
                                   400, "stream") == Json{{"error_type", "api_usage_error"},
                                                          {"message", "Invalid request."}},
                          "unknown top-level fields are a usage error");
        rejected(request_with(Json{{"n", {{"type", "binary"}, {"instructions", "Q?"}}}}), 400,
                 "unknown type");
        rejected(Json{{"model", ""}, {"state", "s"}, {"questions", {{"n", noul}}}}, 400,
                 "empty model");
        failures += check(rejected(request_with(Json{{"", noul}}), 400, "empty id") ==
                              "Question key cannot be empty.",
                          "empty question id");
        failures += check(rejected(request_with(Json{{"n", {{"type", "noul"}, {"instructions", ""}}}}),
                                   400, "noul without content") ==
                              "Noul question must have criteria or instructions: n",
                          "noul needs instructions or criteria");
        failures += check(rejected(request_with(Json{{"d", {{"type", "choice"},
                                                            {"criteria", Json::object()}}}}),
                                   400, "empty choice") ==
                              "Choice question must have at least one choice: d",
                          "empty choice criteria");
        Json criteria = Json::object();
        for (int i = 0; i < 256; ++i) { criteria["o" + std::to_string(i)] = nullptr; }
        failures += check(rejected(request_with(Json{{"d", {{"type", "choice"},
                                                            {"criteria", criteria}}}}),
                                   400, "256 options") ==
                              "Too many choices. Must have at most 255 choices.",
                          "choice option limit");
        Json levels = Json::array();
        for (int i = 0; i < 11; ++i) { levels.push_back("level"); }
        failures += check(rejected(request_with(Json{{"s", {{"type", "score"}, {"criteria", levels}}}}),
                                   400, "11 levels") ==
                              "Too many score levels. Must have at most 10 levels.",
                          "score level limit");
        for (const double invalid : {-0.5, std::numeric_limits<double>::infinity()}) {
            rejected(plus(request_with(Json{{"n", noul}}), "temperature", invalid), 400,
                     "invalid temperature");
        }
        rejected(Json{{"model", "qwen3.8-27b-tinf"}, {"state", "s"}, {"questions", {{"n", noul}}}},
                 400, "infinite temperature suffix");
        failures += check(close_to(parse_systemone_request(
                                       Json{{"model", "qwen3.8-27b-t1.5"}, {"state", "s"},
                                            {"questions", {{"n", noul}}}})
                                       .temperature,
                                   1.5) &&
                              close_to(parse_systemone_request(
                                           Json{{"model", "gpt-turbo"}, {"state", "s"},
                                                {"questions", {{"n", noul}}}})
                                           .temperature,
                                       1.0),
                          "only a numeric -t suffix sets the temperature");

        try {
            (void)parse_systemone_body("{not json");
            failures += check(false, "invalid JSON rejected");
        } catch (const SystemOneError& error) {
            failures += check(error.status() == 422 && error.detail()[0]["type"] == "json_invalid",
                              "invalid JSON is 422 json_invalid");
        }
        try {
            (void)parse_systemone_body("");
            failures += check(false, "empty body rejected");
        } catch (const SystemOneError& error) {
            failures += check(error.status() == 422 && error.detail()[0]["type"] == "missing",
                              "empty body is 422 missing");
        }
    }

    // 8. Answers in TypeSafe's shape.
    {
        const SystemOneRequest request = parse_systemone_request(request_with(Json{
            {"is_urgent", {{"type", "noul"}, {"instructions", "Urgent?"}}},
            {"department", {{"type", "choice"},
                            {"instructions", "Which team?"},
                            {"criteria", {{"billing", nullptr}, {"technical", nullptr}, {"sales", nullptr}}}}},
            {"frustration", {{"type", "score"},
                             {"instructions", "How frustrated?"},
                             {"criteria", Json::array({"Calm", Json{{"level", "Frustrated"}}, "Very angry"})}}}}));
        std::vector<SystemOneAnswer> answers(3);
        answers[0].probabilities = {0.95};
        answers[1].probabilities = {0.12, 0.88, 0.0};
        answers[2].probabilities = {0.0, 0.95, 0.05};
        const Json out = make_systemone_response_json(request, "qwen3.8-27b", answers,
                                                      SystemOneUsage{.input_tokens = 318});
        failures += check(out["model"] == "qwen3.8-27b" && out["usage"]["input_tokens"] == 318 &&
                              out["usage"]["output_tokens"] == 0 &&
                              !out["usage"].contains("vision_tokens"),
                          "model and usage");
        failures += check(out["answers"]["is_urgent"] == Json{{"type", "noul"}, {"noul", 0.95}},
                          "noul answer");
        const Json& choice = out["answers"]["department"];
        std::vector<std::string> keys;
        for (auto field = choice.begin(); field != choice.end(); ++field) { keys.push_back(field.key()); }
        failures += check(keys == std::vector<std::string>{"type", "choice", "confidence", "probabilities"},
                          "choice fields in Jev's order");
        failures += check(choice["choice"] == "technical" &&
                              close_to(choice["confidence"].get<double>(), 0.82) &&
                              close_to(choice["probabilities"]["technical"].get<double>(), 0.88),
                          "choice answer");
        const Json& score = out["answers"]["frustration"];
        failures += check(close_to(score["score"].get<double>(), 1.05) &&
                              close_to(score["confidence"].get<double>(), 0.925) &&
                              score["legend"]["1"] == Json{{"level", "Frustrated"}} &&
                              score["legend"]["2"] == "Very angry",
                          "score answer returns levels as sent");
        const Json with_vision = make_systemone_response_json(
            request, "qwen3.8-27b", answers, SystemOneUsage{.input_tokens = 1, .vision_tokens = 80});
        failures += check(with_vision["usage"]["vision_tokens"] == 80, "vision usage evidence");
    }

    // 9. Transport errors, auth and model discovery in TypeSafe's shape.
    {
        ApiError context;
        context.status  = 400;
        context.code    = "context_length_exceeded";
        context.message = "prompt exceeds the context";
        failures += check(systemone_error_from(context).detail() ==
                              Json{{"error_type", "max_tokens_exceeded"}},
                          "context overflow is max_tokens_exceeded");
        ApiError overloaded;
        overloaded.status  = 429;
        overloaded.message = "inference request queue is full";
        const SystemOneError busy = systemone_error_from(overloaded);
        failures += check(busy.status() == 429 && busy.detail()["error_type"] == "rate_limit_error",
                          "queue overflow keeps 429 for SDK retries");
        failures += check(systemone_missing_api_key().status() == 403 &&
                              systemone_invalid_api_key().status() == 401,
                          "missing key 403, wrong key 401");

        httplib::Response response;
        write_typesafe_failure(response, systemone_method_not_allowed());
        failures += check(response.status == 405 && response.get_header_value("Allow") == "POST" &&
                              Json::parse(response.body) == Json{{"detail", "Method Not Allowed"}},
                          "405 body");

        const Json models = systemone_model_entries("qwen3.8-27b", 1790430686);
        failures += check(models.size() == 3 && models[0]["name"] == "qwen3.8-27b" &&
                              models[1]["name"] == "jev-latest" &&
                              models[0]["release_date"] == "2026-09-26",
                          "TypeSafe model entries");
    }

    // 10. Image assets (Jev 1.14): references in state, instructions and criteria become images
    // on the chat media route.
    {
        using Part = SystemOneContent::Part;
        using Parts = std::vector<Part>;
        const std::string png   = std::string("\x89PNG\r\n\x1a\n", 8) + "pixels";
        const std::string png64 = encode64(png);
        const SystemOneTransport images_on{.images_enabled = true};
        const auto asset = [](const std::string& data) {
            return Json{{"type", "image"}, {"format", "png"}, {"data_base64", data}};
        };
        const auto image_request = [](Json state, Json questions, Json assets) {
            return Json{{"model", "jev-latest"},
                        {"state", std::move(state)},
                        {"questions", std::move(questions)},
                        {"assets", std::move(assets)}};
        };
        const Json move{{"move", {{"type", "choice"},
                                  {"instructions", "Which way?"},
                                  {"criteria", {{"A", "left"}, {"B", "right"}}}}}};
        const Json urgent{{"q", {{"type", "noul"}, {"instructions", "Urgent?"}}}};

        // A reference inside a string is replaced in place.
        SystemOneRequest request = parse_systemone_request(
            image_request("Camera: img-1 at dusk", move, Json{{"img-1", asset(png64)}}), {},
            images_on);
        failures += check(request.images.size() == 1 && request.images[0].reference == "img-1" &&
                              request.images[0].data_uri == "data:image/png;base64," + png64,
                          "a base64 asset becomes a data URI");
        failures += check(request.state.parts() ==
                              Parts{{.text = "Camera: "}, {.image = 0}, {.text = " at dusk"}},
                          "a reference inside a string is replaced in place");

        // A state with images sits in a user turn after the system prompt, so it stays the shared
        // prefix; the boundary after it marks its last part.
        const SystemOneMessages shared = build_systemone_messages(request);
        failures += check(shared.size() == 2 && shared[0].role == SystemOneTurn::Role::System &&
                              shared[0].content.is_text("You are an evaluation assistant.") &&
                              shared[1].role == SystemOneTurn::Role::User &&
                              shared[1].content.parts() == Parts{{.text = "State to evaluate:\nCamera: "},
                                                                 {.image = 0},
                                                                 {.text = " at dusk"}},
                          "a state with images moves into a user turn");
        SystemOneMessages messages       = shared;
        messages.back().cache_breakpoint = true;
        messages.push_back(SystemOneTurn{.content = build_question_prompt(request.questions[0])});
        const Json wire = systemone_chat_messages(messages, request.images);
        failures += check(
            wire[1]["content"] ==
                Json::array({Json{{"type", "text"}, {"text", "State to evaluate:\nCamera: "}},
                             Json{{"type", "image_url"},
                                  {"image_url", Json{{"url", request.images[0].data_uri}}}},
                             Json{{"type", "text"},
                                  {"text", " at dusk"},
                                  {"prompt_cache_breakpoint", Json{{"mode", "explicit"}}}}}) &&
                wire[2]["content"].is_string(),
            "image parts with the prefix boundary after the state");
        const auto chat = parse_chat_completion_request(
            Json{{"model", "qwen3.8-27b"}, {"messages", wire}}, RequestLimits{});
        failures += check(chat.generation.media_item_count() == 1 &&
                              chat.generation.messages[1].content[1].kind == ContentKind::Image &&
                              chat.generation.messages[1].content[1].source.kind ==
                                  ninfer::product::media_acquire::SourceKind::Data &&
                              chat.generation.messages[1].content[2].cache_boundary_after,
                          "System One images reach the Engine through the chat media route");

        // A string that is exactly a reference becomes the bare image; structured state keeps its
        // JSON layout and the quotes of other strings; object keys stay text.
        request = parse_systemone_request(
            image_request(Json{{"frames", Json::array({"f1", "f2"})},
                               {"note", "see f1 \"here\""},
                               {"f1", 3}},
                          move, Json{{"f1", asset(png64)}, {"f2", asset(png64)}}),
            {}, images_on);
        failures += check(request.state.parts() ==
                              Parts{{.text = "{\n  \"frames\": [\n    "},
                                    {.image = 0},
                                    {.text = ",\n    "},
                                    {.image = 1},
                                    {.text = "\n  ],\n  \"note\": \"see "},
                                    {.image = 0},
                                    {.text = " \\\"here\\\"\",\n  \"f1\": 3\n}"}},
                          "references in structured state");

        // Without a reference, structured content renders exactly as dump(2) even when the request
        // has assets, and instructions are read for references.
        const Json plain_state = Json::parse(
            R"({"a":[1,2.5,-0.0,1e100,true,false,null,{},[]],)"
            R"("b":{"c":"quote \" back \\ nl \n tab \t ü 日本","d":{"e":[]}},"":""})");
        request = parse_systemone_request(
            image_request(plain_state,
                          Json{{"q", {{"type", "noul"}, {"instructions", "Is f1 open?"}}}},
                          Json{{"f1", asset(png64)}}),
            {}, images_on);
        failures += check(request.state.is_text(plain_state.dump(2)),
                          "reference-free JSON renders exactly as dump(2)");
        failures += check(request.questions[0].instructions.parts() ==
                              Parts{{.text = "Is "}, {.image = 0}, {.text = " open?"}},
                          "references in instructions");

        // Criteria: Choice descriptions, Score levels and Noul criteria. Answers keep the
        // references as sent.
        request = parse_systemone_request(
            image_request(
                "Pick the matching face.",
                Json{{"face", {{"type", "choice"},
                               {"criteria", {{"happy", "smile"}, {"sad", "Frowning: frown"}}}}},
                     {"level", {{"type", "score"},
                                {"criteria", Json::array({"calm", Json{{"example", "angry"}}})}}},
                     {"open", {{"type", "noul"},
                               {"criteria", {{"true", "like door"}, {"false", "closed"}}}}}},
                Json{{"smile", asset(png64)}, {"frown", asset(png64)}, {"angry", asset(png64)},
                     {"door", asset(png64)}}),
            {}, images_on);
        const SystemOneQuestion& face = request.questions[0];
        failures += check(face.choice_options[0].description.parts() == Parts{{.image = 0}} &&
                              face.choice_options[1].description.parts() ==
                                  Parts{{.text = "Frowning: "}, {.image = 1}},
                          "references in Choice descriptions");
        failures += check(build_question_prompt(face).parts() ==
                              Parts{{.text = "Question: Which option best fits the state?\n\n"
                                             "Options:\n- A: [happy] "},
                                    {.image = 0},
                                    {.text = "\n- B: [sad] Frowning: "},
                                    {.image = 1},
                                    {.text = "\n\nSelect the best option. Answer with only the "
                                             "option letter:\n"}},
                          "a Choice prompt interleaves its images");
        failures += check(request.questions[1].score_levels[1].parts() ==
                              Parts{{.text = "{\n  \"example\": "}, {.image = 2}, {.text = "\n}"}} &&
                              request.questions[2].true_criteria.parts() ==
                                  Parts{{.text = "like "}, {.image = 3}},
                          "references in Score levels and Noul criteria");
        std::vector<SystemOneAnswer> answers(3);
        answers[0].probabilities = {0.5, 0.5};
        answers[1].probabilities = {0.5, 0.5};
        answers[2].probabilities = {0.5};
        failures += check(make_systemone_response_json(request, "m", answers, {})["answers"]["level"]
                                  ["legend"]["1"] == Json{{"example", "angry"}},
                          "the legend repeats references, not images");
        const SystemOneLetterPrompt lettered = build_letter_prompt(request, face, 0, false);
        failures += check(lettered.messages[1].content.has_images() &&
                              systemone_chat_messages(lettered.messages, request.images)[1]["content"]
                                  .is_array(),
                          "policy readouts carry the images too");

        // Leftmost first, the longest reference at a position, never overlapping.
        request = parse_systemone_request(
            image_request("a category; abc",
                          Json{{"q", {{"type", "noul"}, {"instructions", "cat or bc?"}}}},
                          Json{{"cat", asset(png64)}, {"category", asset(png64)},
                               {"ab", asset(png64)}, {"bc", asset(png64)}}),
            {}, images_on);
        failures += check(request.state.parts() == Parts{{.text = "a "},
                                                         {.image = 1},
                                                         {.text = "; "},
                                                         {.image = 2},
                                                         {.text = "c"}} &&
                              request.questions[0].instructions.parts() ==
                                  Parts{{.image = 0}, {.text = " or "}, {.image = 3}, {.text = "?"}},
                          "leftmost-longest, non-overlapping matches");

        // EXIF orientation is cleared, so the model sees the stored pixel grid; `part` wins over
        // `data_base64`, and the format comes from the bytes.
        std::string jpeg("\xFF\xD8", 2);
        // EXIF IFD0 with one little-endian SHORT Orientation entry, value 6 (rotate 90 degrees).
        for (const int byte : std::initializer_list<int>{
                 0xFF, 0xE1, 0x00, 0x22, 'E', 'x', 'i', 'f', 0, 0, 'I', 'I', 42, 0, 8, 0, 0, 0,
                 1,    0,    0x12, 0x01, 3,   0,   1,   0,   0, 0, 6,   0,   0,  0, 0, 0, 0, 0}) {
            jpeg.push_back(static_cast<char>(byte));
        }
        jpeg += std::string("\xFF\xD9", 2);
        std::string upright = jpeg;
        upright[2 + 28]     = 1;
        const SystemOneTransport door{
            .images_enabled = true,
            .uploads = {SystemOneUpload{.name = "door", .content_type = "image/jpeg", .content = jpeg}}};
        request = parse_systemone_request(
            image_request("door-ref", move,
                          Json{{"door-ref", {{"type", "image"}, {"part", "door"}, {"data_base64", "!!"}}}}),
            {}, door);
        failures += check(request.images[0].data_uri == "data:image/jpeg;base64," + encode64(upright) &&
                              request.state.parts() == Parts{{.image = 0}},
                          "a multipart image, its EXIF orientation cleared");
        request = parse_systemone_request(
            image_request("r", urgent, Json{{"r", {{"format", "jpg"}, {"data_base64", encode64(jpeg)}}}}),
            {}, images_on);
        failures += check(request.images[0].data_uri == "data:image/jpeg;base64," + encode64(upright),
                          "a base64 image, its EXIF orientation cleared");
        failures += check(parse_systemone_request(plus(request_with(urgent), "assets", nullptr))
                                  .images.empty() &&
                              parse_systemone_request(request_with(urgent), {}, images_on).images.empty(),
                          "null assets and an unused header are accepted");

        // Rejections: the header, references, assets, multipart parts and sizes.
        const auto refused = [&](const Json& body, const SystemOneTransport& transport, int status,
                                 const std::string& label) {
            try {
                (void)parse_systemone_request(body, {}, transport);
            } catch (const SystemOneError& error) {
                if (error.status() == status) { return error.detail(); }
                std::cerr << "FAIL (status " << error.status() << " " << error.detail().dump()
                          << "): " << label << '\n';
                ++failures;
                return Json();
            }
            std::cerr << "FAIL (accepted): " << label << '\n';
            ++failures;
            return Json();
        };
        const auto message_has = [](const Json& detail, const std::string& text) {
            return detail.is_object() && detail.value("error_type", "") == "api_usage_error" &&
                   detail.value("message", "").find(text) != std::string::npos;
        };
        const Json one{{"r", asset(png64)}};
        failures += check(message_has(refused(image_request("r", urgent, one), {}, 400, "no header"),
                                      "TypeSafe-Danger-Zone-Images: true"),
                          "assets need the images header");
        failures += check(message_has(refused(image_request("r", urgent,
                                                            Json{{"r", asset(png64)}, {"s", asset(png64)}}),
                                              images_on, 400, "unreferenced asset"),
                                      "not referenced"),
                          "every asset must be referenced");
        refused(image_request("x", urgent, Json{{"", asset(png64)}}), images_on, 400, "empty reference");
        refused(image_request("x", urgent, Json{{" \t", asset(png64)}}), images_on, 400,
                "whitespace reference");
        const std::string long_reference(kMaximumAssetReferenceBytes + 1, 'r');
        refused(image_request(long_reference, urgent, Json{{long_reference, asset(png64)}}), images_on,
                413, "reference over 1024 bytes");
        Json many = Json::object();
        std::string many_state;
        for (int i = 0; i < 65; ++i) {
            const std::string reference = std::string(1020, 'r') + std::to_string(1000 + i);
            many[reference]             = asset(png64);
            many_state += reference + " ";
        }
        refused(image_request(many_state, urgent, many), images_on, 413, "references over 65536 bytes");
        refused(image_request("r", urgent, Json{{"r", {{"type", "video"}, {"format", "png"}, {"data_base64", png64}}}}),
                images_on, 400, "asset type other than image");
        refused(image_request("r", urgent, Json{{"r", {{"format", "gif"}, {"data_base64", png64}}}}), images_on,
                400, "unsupported format");
        refused(image_request("r", urgent, Json{{"r", {{"data_base64", png64}}}}), images_on, 400,
                "base64 without a format");
        refused(image_request("r", urgent, Json{{"r", {{"format", "png"}}}}), images_on, 400,
                "neither data nor part");
        refused(image_request("r", urgent, Json{{"r", asset("data:image/png;base64," + png64)}}), images_on,
                400, "data URI prefix");
        for (const char* invalid : {"abc", "ab=c", "a*==", "YQ==YQ==", "YQ= ="}) {
            refused(image_request("r", urgent, Json{{"r", asset(invalid)}}), images_on, 400,
                    std::string("invalid base64 ") + invalid);
        }
        refused(image_request("r", urgent, Json{{"r", asset("")}}), images_on, 400, "empty image");
        refused(image_request("r", urgent,
                              Json{{"r", asset(std::string((kMaximumAssetImageBytes + 2) / 3 * 4 + 4, 'A'))}}),
                images_on, 413, "base64 longer than 16 MiB encodes");
        refused(image_request("r", urgent,
                              Json{{"r", asset(std::string((kMaximumAssetImageBytes + 2) / 3 * 4, 'A'))}}),
                images_on, 413, "decoded image over 16 MiB");

        // Each reference is one more copy in a prompt: distinct images, the expanded request and
        // the number of references are bounded before any copy is made.
        const std::string twelve_mib = encode64(std::string(12U << 20, 'p'));
        refused(image_request("a b c", urgent,
                              Json{{"a", asset(twelve_mib)}, {"b", asset(twelve_mib)}, {"c", asset(twelve_mib)}}),
                images_on, 413, "distinct images over 32 MiB");
        const std::string one_mib = encode64(std::string(1U << 20, 'p'));
        std::string repeated;
        for (int i = 0; i < 33; ++i) { repeated += "m "; }
        refused(image_request(repeated, urgent, Json{{"m", asset(one_mib)}}), images_on, 413,
                "expanded images over 32 MiB");
        std::string many_references;
        for (std::size_t i = 0; i <= kMaximumImageOccurrences; ++i) { many_references += "@ "; }
        refused(image_request(many_references, urgent, Json{{"@", asset(png64)}}), images_on, 413,
                "more than 1024 references");
        std::string allowed_references;
        for (std::size_t i = 0; i < kMaximumImageOccurrences; ++i) { allowed_references += "@ "; }
        failures += check(parse_systemone_request(image_request(allowed_references, urgent,
                                                                Json{{"@", asset(png64)}}),
                                                  {}, images_on)
                                  .state.parts()
                                  .size() == 2 * kMaximumImageOccurrences,
                          "1024 references are accepted");

        Json detail = refused(image_request("r", urgent, "x"), images_on, 422, "assets not an object");
        failures += check(detail[0]["type"] == "dict_type" &&
                              detail[0]["loc"] == Json::array({"body", "assets"}),
                          "assets must be an object");
        detail = refused(image_request("r", urgent, Json::object()), images_on, 422, "empty assets");
        failures += check(detail[0]["type"] == "too_short", "assets need one entry");
        detail = refused(image_request("r", urgent, Json{{"r", 5}}), images_on, 422, "asset not an object");
        failures += check(detail[0]["type"] == "model_attributes_type", "an asset must be an object");
        detail = refused(image_request("r", urgent, Json{{"r", {{"format", "png"}, {"data_base64", 5}}}}),
                         images_on, 422, "numeric data_base64");
        failures += check(detail[0]["loc"] == Json::array({"body", "assets", "r", "data_base64"}),
                          "asset fields must be strings");

        const auto uploads = [](std::vector<SystemOneUpload> parts) {
            return SystemOneTransport{.images_enabled = true, .uploads = std::move(parts)};
        };
        const Json door_asset{{"r", {{"part", "door"}}}};
        refused(image_request("r", urgent, door_asset), images_on, 400, "asset part not in the request");
        refused(image_request("r", urgent, Json{{"r", asset(png64)}}),
                uploads({{.name = "door", .content = jpeg}}), 400, "part no asset names");
        refused(image_request("r s", urgent, Json{{"r", {{"part", "door"}}}, {"s", {{"part", "door"}}}}),
                uploads({{.name = "door", .content = jpeg}}), 400, "two assets name one part");
        refused(image_request("r", urgent, door_asset),
                uploads({{.name = "door", .content = jpeg}, {.name = "door", .content = jpeg}}), 400,
                "duplicate part names");
        refused(image_request("r", urgent, door_asset),
                uploads({{.name = "door", .content_type = "text/plain", .content = jpeg}}), 400,
                "text part");
        for (const char* type : {"", "image/png", "IMAGE/JPEG", "image/jpg", "application/octet-stream",
                                 "image/jpeg; name=door.jpg"}) {
            failures += check(parse_systemone_request(image_request("r", urgent, door_asset), {},
                                                      uploads({{.name = "door", .content_type = type,
                                                                .content = jpeg}}))
                                      .images.size() == 1,
                              std::string("accepted part type ") + type);
        }
        const std::string oversized(kMaximumAssetImageBytes + 1, 'x');
        refused(image_request("r", urgent, door_asset), uploads({{.name = "door", .content = oversized}}),
                413, "part over 16 MiB");

        failures += check(systemone_images_enabled("true") && systemone_images_enabled(" true ") &&
                              !systemone_images_enabled("True") && !systemone_images_enabled("") &&
                              !systemone_images_enabled("1"),
                          "the images header value is exactly true");

        // multipart/form-data: the `request` part is the body; the other parts are uploads.
        const std::string json_text =
            image_request("door-ref", move, Json{{"door-ref", {{"type", "image"}, {"part", "door"}}}}).dump();
        httplib::Request http;
        http.set_header("Content-Type", "multipart/form-data; boundary=x");
        http.set_header(kSystemOneImagesHeader, "true");
        http.form.fields.emplace(
            "request", httplib::FormField{"request", json_text, httplib::Headers{{"Content-Type", "application/json"}}});
        http.form.files.emplace("door", httplib::FormData{"door", jpeg, "door.jpg", "image/jpeg", {}});
        const SystemOneHttpInput input = read_systemone_input(http);
        failures += check(input.body == json_text && input.transport.images_enabled &&
                              input.transport.uploads.size() == 1 &&
                              input.transport.uploads[0].name == "door" &&
                              input.transport.uploads[0].content_type == "image/jpeg" &&
                              parse_systemone_request(parse_systemone_body(input.body), {}, input.transport)
                                      .images[0]
                                      .data_uri == "data:image/jpeg;base64," + encode64(upright),
                          "a multipart request reads its request part and file parts");
        const auto multipart_refused = [&](httplib::Request bad, const std::string& label) {
            try {
                (void)read_systemone_input(bad);
                failures += check(false, label);
            } catch (const SystemOneError& error) {
                failures += check(error.status() == 400 && error.detail()["error_type"] == "api_usage_error",
                                  label);
            }
        };
        httplib::Request missing;
        missing.set_header("Content-Type", "multipart/form-data; boundary=x");
        missing.form.files.emplace("door", httplib::FormData{"door", jpeg, "door.jpg", "image/jpeg", {}});
        multipart_refused(missing, "a multipart form needs a request part");
        httplib::Request text_request = missing;
        text_request.form.fields.emplace(
            "request", httplib::FormField{"request", json_text, httplib::Headers{{"Content-Type", "text/plain"}}});
        multipart_refused(text_request, "the request part must be JSON");
        httplib::Request twice = http;
        twice.form.files.emplace("request", httplib::FormData{"request", json_text, "r.json", "application/json", {}});
        multipart_refused(twice, "one request part");
        httplib::Request plain_http;
        plain_http.body = json_text;
        const SystemOneHttpInput plain_input = read_systemone_input(plain_http);
        failures += check(plain_input.body == json_text && !plain_input.transport.images_enabled &&
                              plain_input.transport.uploads.empty(),
                          "a JSON request's body is the request");
    }

    // 11. Box (Jev 1.14): request rules, the grounding prompt, edges, the output constraint, the
    // greedy path and the digit tree.
    {
        using Part  = SystemOneContent::Part;
        using Parts = std::vector<Part>;
        const std::string png = std::string("\x89PNG\r\n\x1a\n", 8) + "pixels";
        const Json assets{{"photo", {{"type", "image"}, {"format", "png"}, {"data_base64", encode64(png)}}}};
        const SystemOneTransport images_on{.images_enabled = true};
        const auto box_request = [&](Json state, Json questions) {
            return Json{{"model", "jev-latest"}, {"state", std::move(state)},
                        {"questions", std::move(questions)}, {"assets", assets}};
        };
        const Json find_mug{{"mug", {{"type", "box"}, {"instructions", "the red mug"}}},
                            {"present", {{"type", "noul"}, {"instructions", "Is there a red mug?"}}}};

        SystemOneRequest request = parse_systemone_request(box_request("photo", find_mug), {}, images_on);
        const SystemOneQuestion& mug = request.questions[0];
        failures += check(mug.type == SystemOneQuestionType::Box &&
                              policy_option_count(mug) == 0 &&
                              text_of(build_question_prompt(mug)) ==
                                  "Locate the object described as \"the red mug\" in this image, and "
                                  "output its bbox coordinates in JSON format.",
                          "a Box question asks for the native grounding JSON");
        failures += check(first_token_candidates(mug) ==
                              std::vector<std::string>{"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"},
                          "a Box reads digit candidates");
        request = parse_systemone_request(
            box_request("Kitchen counter.",
                        Json{{"b", {{"type", "box"}, {"instructions", "In photo, the mug"},
                                    {"criteria", {{"ignored", true}}}}}}),
            {}, images_on);
        failures += check(build_question_prompt(request.questions[0]).parts() ==
                              Parts{{.text = "Locate the object described as \"In "},
                                    {.image = 0},
                                    {.text = ", the mug\" in this image, and output its bbox "
                                             "coordinates in JSON format."}},
                          "an image in Box instructions sits in its prompt; criteria are ignored");
        request = parse_systemone_request(box_request("photo", Json{{"b", {{"type", "box"}}}}), {},
                                          images_on);
        failures += check(text_of(build_question_prompt(request.questions[0]))
                              .starts_with("Locate the object described as \"the main object\""),
                          "a Box without instructions locates the main object");

        const auto box_refused = [&](const Json& body, const SystemOneTransport& transport, int status,
                                     const std::string& label) {
            try {
                (void)parse_systemone_request(body, {}, transport);
                failures += check(false, label);
            } catch (const SystemOneError& error) {
                failures += check(error.status() == status, label);
            }
        };
        box_refused(Json{{"model", "jev-latest"}, {"state", "s"},
                         {"questions", {{"b", {{"type", "box"}, {"instructions", "the mug"}}}}}},
                    images_on, 400, "a Box needs an image");
        box_refused(Json{{"model", "jev-latest"}, {"state", "s"},
                         {"questions", {{"b", {{"type", "box"}, {"instructions", "the mug"}}}}}},
                    {}, 400, "a Box needs the images header");
        box_refused(box_request("photo", Json{{"b", {{"type", "box"}, {"instructions", 5}}}}), images_on, 422,
                    "Box instructions are content");
        Json boxes = Json::object();
        for (std::size_t i = 0; i < kMaximumBoxQuestions; ++i) {
            boxes["b" + std::to_string(i)] = Json{{"type", "box"}, {"instructions", "the mug"}};
        }
        failures += check(parse_systemone_request(box_request("photo", boxes), {}, images_on).questions.size() ==
                              kMaximumBoxQuestions,
                          "64 Box questions are accepted");
        boxes["one more"] = Json{{"type", "box"}, {"instructions", "the mug"}};
        box_refused(box_request("photo", boxes), images_on, 400, "at most 64 Box questions");

        // Edges: 0..1000 grid to fractions, swapped into order, clamped, never degenerate.
        const auto same = [](const SystemOneBox& box, double top, double bottom, double left, double right) {
            return close_to(box.top, top, 1e-12) && close_to(box.bottom, bottom, 1e-12) &&
                   close_to(box.left, left, 1e-12) && close_to(box.right, right, 1e-12);
        };
        failures += check(same(box_from_coordinates({100, 200, 300, 400}), 0.2, 0.4, 0.1, 0.3) &&
                              same(box_from_coordinates({300, 400, 100, 200}), 0.2, 0.4, 0.1, 0.3) &&
                              same(box_from_coordinates({0, 0, 1200, 1000}), 0.0, 1.0, 0.0, 1.0) &&
                              same(box_from_coordinates({500, 500, 500, 500}), 0.5, 0.501, 0.5, 0.501) &&
                              same(box_from_coordinates({1000, 7, 1000, 7}), 0.007, 0.008, 0.999, 1.0),
                          "box edges from coordinates");

        // The constraint, compiled the way the Engine compiles it: the head is the assistant's own
        // continuation, then exactly four integers 0..1000 and the bracket.
        {
            std::vector<std::string> vocabulary;
            for (int i = 0; i < 256; ++i) { vocabulary.emplace_back(1, static_cast<char>(i)); }
            vocabulary.emplace_back();
            ninfer::text::GrammarCompiler compiler(std::move(vocabulary), {256}, 16 * 1024 * 1024);
            const auto accepts = [&](std::string_view rest) {
                auto session = compiler.compile(ninfer::OutputConstraint::regex(box_output_regex()), {},
                                                kBoxAnswerHead);
                std::vector<std::uint32_t> words(session->mask_words());
                const auto allows = [&](unsigned token) {
                    return session->masks({}, words) == 0 && (words[token / 32] & (1U << (token % 32)));
                };
                for (const unsigned char token : rest) {
                    if (!allows(token)) { return false; }
                    session->accept(static_cast<std::int32_t>(token));
                    session->confirm();
                }
                return allows(256);
            };
            failures += check(accepts("123, 4, 1000, 0]") && accepts("0, 0, 999, 10]"),
                              "the box constraint accepts four coordinates");
            for (const char* rejected : {"1001, 0, 1, 1]", "012, 0, 1, 1]", "1,2, 3, 4]", "1, 2, 3, 4",
                                         "1, 2, 3]", "1, 2, 3, 4, 5]", "-1, 2, 3, 4]"}) {
                failures += check(!accepts(rejected), std::string("the box constraint rejects ") + rejected);
            }
        }

        // The greedy path: digits per edge and the distribution before each digit and after the last.
        {
            const std::vector<std::string> tokens{"1", "2", "3", ",", " ", "4", "5", ",", " ",
                                                  "6", ",", " ", "1", "0", "0", "0", "]", ""};
            std::vector<std::optional<int>> digits;
            std::vector<SystemOneDigits> distributions;
            for (std::size_t i = 0; i < tokens.size(); ++i) {
                const bool digit = tokens[i].size() == 1 && tokens[i][0] >= '0' && tokens[i][0] <= '9';
                digits.push_back(digit ? std::optional<int>(tokens[i][0] - '0') : std::nullopt);
                SystemOneDigits marker{};
                marker[0] = static_cast<double>(i) / 100.0; // identifies the position
                distributions.push_back(marker);
            }
            const auto path = read_box_path(digits, distributions);
            failures += check(path && path->edges == std::array<std::string, 4>{"123", "45", "6", "1000"},
                              "greedy coordinates");
            failures += check(path && path->path[0].size() == 4 && path->path[1].size() == 3 &&
                                  path->path[2].size() == 2 && path->path[3].size() == 5 &&
                                  close_to(path->path[0][3][0], 0.03) && close_to(path->path[1][0][0], 0.05) &&
                                  close_to(path->path[1][2][0], 0.07) && close_to(path->path[3][0][0], 0.12) &&
                                  close_to(path->path[3][4][0], 0.16),
                              "each edge's path distributions");
            digits.resize(15);
            distributions.resize(15);
            failures += check(!read_box_path(digits, distributions),
                              "a generation cut inside the last number has no box");
        }

        // The digit tree against an explicit value distribution: the oracle derives each node's
        // exact conditional digit probabilities from it, and an unpruned tree must recover it.
        const std::vector<std::pair<std::uint32_t, double>> truth{
            {0, 0.05}, {7, 0.1}, {70, 0.15}, {100, 0.1}, {1000, 0.2}, {345, 0.25}, {999, 0.15}};
        const auto conditional = [&](const std::string& node) {
            double below = 0.0;
            SystemOneDigits digits{};
            for (const auto& [value, mass] : truth) {
                const std::string text = std::to_string(value);
                if (!text.starts_with(node)) { continue; }
                below += mass;
                if (text.size() > node.size()) { digits[text[node.size()] - '0'] += mass; }
            }
            for (double& p : digits) { p /= below; }
            return digits;
        };
        SystemOneEdgeTree exact(0.0);
        while (const auto node = exact.next()) { exact.supply(*node, conditional(*node)); }
        std::vector<double> levels(1001, 0.0);
        for (const auto& [value, mass] : truth) { levels[value] = mass; }
        double recovered = 0.0;
        bool matches     = true;
        for (const auto& [value, mass] : exact.values()) {
            recovered += mass;
            matches = matches && close_to(mass, levels[value], 1e-12);
        }
        failures += check(matches && close_to(recovered, 1.0, 1e-12) &&
                              close_to(exact.confidence(), calculate_score_confidence(levels), 1e-12),
                          "an unpruned tree recovers the distribution and its Score confidence");
        SystemOneEdgeTree pruned(0.2);
        std::size_t reads = 0;
        while (const auto node = pruned.next()) {
            pruned.supply(*node, conditional(*node));
            ++reads;
        }
        double kept = 0.0;
        for (const auto& [value, mass] : pruned.values()) { kept += mass; }
        failures += check(reads == pruned.supplied() && reads < exact.supplied() && kept < 1.0 &&
                              kept >= 0.6,
                          "pruning reads fewer nodes and drops light branches");
        SystemOneEdgeTree certain;
        SystemOneDigits five{};
        five[5] = 1.0;
        certain.supply("", five);
        SystemOneDigits none{};
        certain.supply("5", none);
        failures += check(!certain.next() && close_to(certain.confidence(), 1.0) &&
                              certain.values().size() == 1 && certain.values()[0].first == 5,
                          "a certain edge has confidence 1");
        try {
            certain.supply("7", five);
            failures += check(false, "the tree rejects an unexpected node");
        } catch (const std::logic_error&) {}

        // The answer in TypeSafe's shape.
        request = parse_systemone_request(box_request("photo", find_mug), {}, images_on);
        std::vector<SystemOneAnswer> answers(2);
        answers[0].box        = SystemOneBox{.top = 0.2, .bottom = 0.6, .left = 0.1, .right = 0.35};
        answers[0].confidence = 0.8;
        answers[1].probabilities = {0.9};
        Json out = make_systemone_response_json(request, "qwen3.8-27b", answers,
                                                SystemOneUsage{.input_tokens = 900, .output_tokens = 21});
        std::vector<std::string> keys;
        for (auto field = out["answers"]["mug"].begin(); field != out["answers"]["mug"].end(); ++field) {
            keys.push_back(field.key());
        }
        std::vector<std::string> edges;
        for (auto field = out["answers"]["mug"]["box"].begin(); field != out["answers"]["mug"]["box"].end();
             ++field) {
            edges.push_back(field.key());
        }
        failures += check(keys == std::vector<std::string>{"type", "box", "confidence"} &&
                              edges == std::vector<std::string>{"top", "bottom", "left", "right"} &&
                              out["answers"]["mug"]["type"] == "box" &&
                              out["answers"]["mug"]["box"]["right"] == 0.35 &&
                              out["answers"]["mug"]["confidence"] == 0.8 &&
                              out["usage"]["output_tokens"] == 21,
                          "Box answer shape and generated tokens");
        answers[0].confidence.reset();
        out = make_systemone_response_json(request, "qwen3.8-27b", answers, {});
        failures += check(out["answers"]["mug"]["confidence"].is_null(), "an unread confidence is null");
    }

    // Decision policy: parsing, defaults, prompts, mathematics.
    {
        Json body{{"model", "jev-latest"},
                  {"state", "Customer: I was charged twice."},
                  {"questions", Json{{"dept", Json{{"type", "choice"},
                                                   {"instructions", "Which department?"},
                                                   {"criteria", Json{{"billing", "Charges and refunds"},
                                                                     {"shipping", "Delivery"},
                                                                     {"general", nullptr}}}}},
                                     {"urgent", Json{{"type", "noul"},
                                                     {"instructions", "Is it urgent?"},
                                                     {"criteria", Json{{"true", "Demands money back"},
                                                                       {"false", nullptr}}}}},
                                     {"mood", Json{{"type", "score"},
                                                   {"instructions", "How upset?"},
                                                   {"criteria", Json::array({"Calm", "Annoyed", "Hostile"})}}}}}};
        const SystemOneRequest plain = parse_systemone_request(body);
        failures += check(!plain.policy.active() &&
                              plain.policy.readout == ninfer::product::SystemOnePolicy::Readout::Single,
                          "no policy field keeps the single readout");
        ninfer::product::SystemOnePolicy defaults;
        defaults.readout          = ninfer::product::SystemOnePolicy::Readout::Averaged;
        defaults.reasoning_budget = 1024;
        const SystemOneRequest defaulted = parse_systemone_request(body, defaults);
        failures += check(defaulted.policy.readout == ninfer::product::SystemOnePolicy::Readout::Averaged &&
                              defaulted.policy.reasoning_budget == 1024,
                          "server defaults apply when policy is omitted");
        body["policy"] = Json{{"readout", "averaged"}, {"reasoning_budget", 512},
                              {"escalate_entropy", 0.5}, {"answer_weight", 0.8}};
        const SystemOneRequest explicit_policy = parse_systemone_request(body, defaults);
        failures += check(explicit_policy.policy.reasoning_budget == 512 &&
                              close_to(explicit_policy.policy.escalate_entropy, 0.5) &&
                              close_to(explicit_policy.policy.answer_weight, 0.8),
                          "explicit policy overrides the defaults");
        body["policy"] = Json{{"readout", "single"}};
        failures += check(parse_systemone_request(body, defaults).policy.readout ==
                              ninfer::product::SystemOnePolicy::Readout::Single,
                          "explicit single readout overrides an averaged default");
        for (const auto& invalid : std::vector<Json>{"averaged", Json{{"readout", "triple"}},
                                                     Json{{"reasoning_budget", -1}},
                                                     Json{{"escalate_entropy", 1.5}},
                                                     Json{{"answer_weight", "high"}},
                                                     Json{{"unknown", 1}}}) {
            body["policy"] = invalid;
            try {
                (void)parse_systemone_request(body);
                failures += check(false, "invalid policy rejected");
            } catch (const SystemOneError& error) {
                failures += check(error.status() == 400, "invalid policy is a usage error");
            }
        }
        body.erase("policy");
        const SystemOneRequest request = parse_systemone_request(body);
        const SystemOneQuestion& dept  = request.questions.at(0);
        const SystemOneQuestion& urgent = request.questions.at(1);
        const SystemOneQuestion& mood  = request.questions.at(2);
        failures += check(policy_option_count(dept) == 3 && policy_option_count(urgent) == 2 &&
                              policy_option_count(mood) == 3,
                          "policy option counts");

        const SystemOneLetterPrompt rotated = build_letter_prompt(request, dept, 1, false);
        failures += check(rotated.letters == std::vector<std::string>{"A", "B", "C"} &&
                              rotated.options == std::vector<std::size_t>{1, 2, 0},
                          "rotated letters name the next option");
        failures += check(rotated.messages.size() == 2 &&
                              rotated.messages[0].role == SystemOneTurn::Role::System &&
                              rotated.messages[0].content.is_text(
                                  "You are a decision engine. You read a state and answer one "
                                  "bounded question by choosing exactly one of the given options. "
                                  "Reply with the option letter only.") &&
                              rotated.messages[1].role == SystemOneTurn::Role::User &&
                              rotated.messages[1].content.is_text(
                                  "State:\nCustomer: I was charged twice.\n\nWhich department?"
                                  "\n\nOptions:\nA. shipping: Delivery\nB. general\n"
                                  "C. billing: Charges and refunds\n\n"
                                  "Answer with the letter of the best option."),
                          "lettered prompt renders the rotated option order");
        const SystemOneLetterPrompt framed = build_letter_prompt(request, urgent, 0, true);
        failures += check(framed.options == std::vector<std::size_t>{0, 1} &&
                              framed.messages[1].content.is_text(
                                  "Evidence:\nCustomer: I was charged twice.\n\nCriterion:\n"
                                  "Is it urgent?\n\nOptions:\nA. no: no\n"
                                  "B. yes: Demands money back\n\nSelected option token:"),
                          "framed prompt lists no then yes with criteria");
        const SystemOneLetterPrompt levels = build_letter_prompt(request, mood, 0, true);
        failures += check(text_of(levels.messages[1].content)
                                  .find("Options (levels ordered lowest to highest):\nA. 0: Calm\n") !=
                              std::string::npos,
                          "framed score prompt orders levels");
        failures += check(text_of(build_letter_prompt(request, mood, 0, false).messages[1].content)
                                  .find("How upset?\n\nLevels, lowest to highest:\nA. 0: Calm") !=
                              std::string::npos,
                          "lettered score prompt names the level scale");

        const std::vector<double> swapped = native_to_option_order(urgent, {0.8, 0.2});
        failures += check(close_to(swapped[0], 0.2) && close_to(swapped[1], 0.8),
                          "noul native order Yes, No becomes no, yes");
        failures += check(close_to(normalized_entropy({0.5, 0.5}), 1.0) &&
                              close_to(normalized_entropy({1.0, 0.0, 0.0}), 0.0) &&
                              close_to(normalized_entropy({1.0}), 0.0),
                          "normalized entropy");
        const std::vector<double> mean = average_distributions({{0.2, 0.8}, {0.6, 0.4}});
        failures += check(close_to(mean[0], 0.4) && close_to(mean[1], 0.6), "distribution average");
        const std::vector<std::string> letters{"A", "B", "C"};
        failures += check(parse_letter_answer(" B.\n", letters) == std::optional<std::size_t>{1} &&
                              parse_letter_answer("C)", letters) == std::optional<std::size_t>{2} &&
                              !parse_letter_answer("D", letters) &&
                              !parse_letter_answer("A B", letters) &&
                              !parse_letter_answer("", letters),
                          "letter answers parse strictly");
    }

    if (failures == 0) {
        std::cout << "PASS: all typesafe schema tests succeeded\n";
    } else {
        std::cerr << "FAIL: " << failures << " typesafe schema test checks failed\n";
    }

    return failures == 0 ? 0 : 1;
}
