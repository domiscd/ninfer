#include "product/config/options.h"
#include "serve/embedding_service.h"
#include "serve/ollama_embed.h"
#include "serve/openai_embeddings.h"

#include <nlohmann/json.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

int check(bool condition, const char* label) {
    if (!condition) {
        std::cerr << "FAIL: " << label << "\n";
        return 1;
    }
    return 0;
}

template <typename Fn>
ninfer::serve::ApiError expect_api_error(Fn&& fn, int& failures, const char* label) {
    try {
        fn();
    } catch (const ninfer::serve::ApiException& ex) {
        return ex.error();
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << label << " threw non-ApiException: " << ex.what() << "\n";
        ++failures;
        return {};
    }
    std::cerr << "FAIL: " << label << " did not throw\n";
    ++failures;
    return {};
}

std::vector<std::uint8_t> decode_base64(std::string_view input) {
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::vector<std::uint8_t> out;
    if (input.size() % 4 != 0) return out;
    for (std::size_t i = 0; i < input.size(); i += 4) {
        const int a = val(input[i]);
        const int b = val(input[i + 1]);
        const int c = input[i + 2] == '=' ? 0 : val(input[i + 2]);
        const int d = input[i + 3] == '=' ? 0 : val(input[i + 3]);
        if (a < 0 || b < 0 || c < 0 || d < 0) return {};
        const std::uint32_t triple = (static_cast<std::uint32_t>(a) << 18U) |
                                     (static_cast<std::uint32_t>(b) << 12U) |
                                     (static_cast<std::uint32_t>(c) << 6U) |
                                     static_cast<std::uint32_t>(d);
        out.push_back(static_cast<std::uint8_t>((triple >> 16U) & 0xFFU));
        if (input[i + 2] != '=') {
            out.push_back(static_cast<std::uint8_t>((triple >> 8U) & 0xFFU));
        }
        if (input[i + 3] != '=') {
            out.push_back(static_cast<std::uint8_t>(triple & 0xFFU));
        }
    }
    return out;
}

std::vector<float> decode_f32_le_base64(std::string_view b64) {
    const auto bytes = decode_base64(b64);
    std::vector<float> out;
    if (bytes.size() % 4 != 0) return out;
    out.reserve(bytes.size() / 4);
    for (std::size_t i = 0; i < bytes.size(); i += 4) {
        const std::uint32_t bits = static_cast<std::uint32_t>(bytes[i]) |
                                   (static_cast<std::uint32_t>(bytes[i + 1]) << 8U) |
                                   (static_cast<std::uint32_t>(bytes[i + 2]) << 16U) |
                                   (static_cast<std::uint32_t>(bytes[i + 3]) << 24U);
        out.push_back(std::bit_cast<float>(bits));
    }
    return out;
}

void write_fake_v3_artifact(const std::filesystem::path& path, const nlohmann::json& directory) {
    const std::string dir_str = directory.dump();
    unsigned char header[32]{};
    static constexpr char kMagic[8] = {'N', 'I', 'N', 'F', 'E', 'R', '\0', '\3'};
    std::memcpy(header, kMagic, 8);
    const std::uint64_t len = dir_str.size();
    for (unsigned i = 0; i < 8; ++i) {
        header[8 + i] = static_cast<unsigned char>((len >> (8U * i)) & 0xFFU);
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    out.write(dir_str.data(), static_cast<std::streamsize>(dir_str.size()));
}

int test_max_batch_tokens_option() {
    int f = 0;
    {
        std::vector<std::string> args = {"ninfer-serve", "model.ninfer"};
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        const auto opts = ninfer::product::parse_serve_options(static_cast<int>(argv.size()), argv.data());
        f += check(opts.launch.engine.embedding.max_batch_tokens == 8192,
                   "--max-batch-tokens defaults to 8192");
    }
    {
        std::vector<std::string> args = {"ninfer-serve", "model.ninfer", "--max-batch-tokens", "4096"};
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        const auto opts = ninfer::product::parse_serve_options(static_cast<int>(argv.size()), argv.data());
        f += check(opts.launch.engine.embedding.max_batch_tokens == 4096,
                   "--max-batch-tokens parses explicit value");
        const auto view = ninfer::product::configuration_view(opts);
        bool found      = false;
        for (const auto& item : view.items) {
            if (item.key == "embedding.max_batch_tokens") {
                found = std::get<std::uint64_t>(item.value) == 4096;
            }
        }
        f += check(found, "configuration_view exports embedding.max_batch_tokens");
    }
    {
        std::vector<std::string> args = {"ninfer-serve", "model.ninfer", "--max-batch-tokens=0"};
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        bool threw = false;
        try {
            (void)ninfer::product::parse_serve_options(static_cast<int>(argv.size()), argv.data());
        } catch (const std::invalid_argument&) { threw = true; }
        f += check(threw, "--max-batch-tokens rejects 0");
    }
    return f;
}

int test_openai_embeddings_parsing() {
    using namespace ninfer::serve;
    const EmbeddingValidationLimits limits{.native_output_dim = 768};
    int f = 0;

    // 1. Single string input, defaults
    {
        const RequestJson body = {{"model", "embeddinggemma-2"}, {"input", "hello world"}};
        const auto req         = parse_openai_embedding_request(body, limits);
        f += check(req.model == "embeddinggemma-2", "openai model parsed");
        f += check(req.encoding_format == EmbeddingEncodingFormat::Float, "default encoding is float");
        f += check(!req.engine_request.truncate, "openai sets truncate=false (strict overflow)");
        f += check(req.engine_request.normalize, "openai sets normalize=true");
        f += check(!req.engine_request.dimensions.has_value(), "default dimensions unset");
        f += check(req.engine_request.inputs.size() == 1 &&
                       std::get<std::string>(req.engine_request.inputs[0]) == "hello world",
                   "single string input parsed");
    }

    // 2. Empty string is allowed as 1 text input (BOS+EOS)
    {
        const RequestJson body = {{"model", "m"}, {"input", ""}};
        const auto req         = parse_openai_embedding_request(body, limits);
        f += check(req.engine_request.inputs.size() == 1 &&
                       std::get<std::string>(req.engine_request.inputs[0]).empty(),
                   "empty string accepted as 1 text input");
    }

    // 3. Array of strings + Matryoshka dimensions + base64
    {
        const RequestJson body = {{"model", "m"},
                                  {"input", RequestJson::array({"first", "second"})},
                                  {"dimensions", 256},
                                  {"encoding_format", "base64"},
                                  {"user", "caller-1"}};
        const auto req         = parse_openai_embedding_request(body, limits);
        f += check(req.encoding_format == EmbeddingEncodingFormat::Base64, "base64 encoding parsed");
        f += check(req.engine_request.dimensions == 256U, "Matryoshka dimensions=256 parsed");
        f += check(req.engine_request.inputs.size() == 2 &&
                       std::get<std::string>(req.engine_request.inputs[1]) == "second",
                   "array<string> parsed in order");
    }

    // 4. Single token ID array: array<int>
    {
        const RequestJson body = {{"model", "m"}, {"input", RequestJson::array({2, 100, 200, 1})}};
        const auto req         = parse_openai_embedding_request(body, limits);
        f += check(req.engine_request.inputs.size() == 1, "array<int> yields 1 input");
        const auto& ids = std::get<std::vector<ninfer::TokenId>>(req.engine_request.inputs[0]);
        f += check(ids == std::vector<ninfer::TokenId>({2, 100, 200, 1}), "token IDs preserved");
    }

    // 5. Nested token ID arrays: array<array<int>>
    {
        const RequestJson body = {
            {"model", "m"},
            {"input", RequestJson::array({RequestJson::array({2, 10, 1}),
                                          RequestJson::array({2, 20, 30, 1})})}};
        const auto req         = parse_openai_embedding_request(body, limits);
        f += check(req.engine_request.inputs.size() == 2, "array<array<int>> yields 2 inputs");
        f += check(std::get<std::vector<ninfer::TokenId>>(req.engine_request.inputs[1]) ==
                       std::vector<ninfer::TokenId>({2, 20, 30, 1}),
                   "second token sequence preserved");
    }

    // 6. Validation errors -> HTTP 400
    {
        auto err = expect_api_error(
            [&] { (void)parse_openai_embedding_request(RequestJson{{"model", "m"}}, limits); }, f,
            "missing input");
        f += check(err.status == 400 && err.param == "input", "missing input -> 400 param=input");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"model", "m"}, {"input", RequestJson::array()}}, limits);
            },
            f, "empty input array");
        f += check(err.status == 400 && err.param == "input", "empty array -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"model", "m"},
                                {"input", RequestJson::array({RequestJson::array()})}},
                    limits);
            },
            f, "empty nested token array");
        f += check(err.status == 400, "empty nested token array -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"model", "m"}, {"input", RequestJson::array({"a", 42})}}, limits);
            },
            f, "mixed input array");
        f += check(err.status == 400 && err.param == "input", "mixed array -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"model", "m"}, {"input", RequestJson::array({-1, 5})}}, limits);
            },
            f, "negative token id");
        f += check(err.status == 400 && err.param == "input", "negative token id -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"model", "m"}, {"input", "ok"}, {"dimensions", 0}}, limits);
            },
            f, "dimensions=0");
        f += check(err.status == 400 && err.param == "dimensions", "dimensions=0 -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"model", "m"}, {"input", "ok"}, {"dimensions", 769}}, limits);
            },
            f, "dimensions=769");
        f += check(err.status == 400 && err.param == "dimensions", "dimensions>768 -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"model", "m"}, {"input", "ok"}, {"dimensions", 128.5}}, limits);
            },
            f, "non-integer dimensions");
        f += check(err.status == 400 && err.param == "dimensions", "float dimensions -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"model", "m"}, {"input", "ok"}, {"encoding_format", "int8"}},
                    limits);
            },
            f, "invalid encoding_format");
        f += check(err.status == 400 && err.param == "encoding_format",
                   "invalid encoding_format -> 400");
    }

    return f;
}

int test_openai_embeddings_serialization_and_base64() {
    using namespace ninfer::serve;
    int f = 0;

    ninfer::EmbeddingResult res;
    res.dimensions   = 4;
    res.embeddings   = {1.0F, -0.5F, 0.25F, -0.0F, 0.125F, 2.5F, -3.75F, 42.0F};
    res.input_tokens = {5, 7};
    res.total_tokens = 12;

    // Float format
    {
        const std::string raw =
            make_openai_embedding_response("embeddinggemma-2", res, EmbeddingEncodingFormat::Float);
        const auto j = nlohmann::json::parse(raw);
        f += check(j.at("object") == "list", "openai object == list");
        f += check(j.at("model") == "embeddinggemma-2", "openai model echoed");
        f += check(j.at("usage").at("prompt_tokens") == 12 &&
                       j.at("usage").at("total_tokens") == 12,
                   "openai usage matches total_tokens");
        f += check(j.at("data").size() == 2, "openai data has 2 entries");
        f += check(j.at("data")[0].at("object") == "embedding" &&
                       j.at("data")[0].at("index") == 0 &&
                       j.at("data")[0].at("embedding").size() == 4,
                   "openai data[0] schema exact");
        f += check(std::fabs(j.at("data")[1].at("embedding")[3].get<double>() - 42.0) < 1e-6,
                   "openai data[1] values preserved");
    }

    // Base64 IEEE-754 LE FP32 format
    {
        const std::string raw = make_openai_embedding_response(
            "embeddinggemma-2", res, EmbeddingEncodingFormat::Base64);
        const auto j = nlohmann::json::parse(raw);
        f += check(j.at("data")[0].at("embedding").is_string(), "base64 embedding is string");
        const auto v0 = decode_f32_le_base64(j.at("data")[0].at("embedding").get<std::string>());
        const auto v1 = decode_f32_le_base64(j.at("data")[1].at("embedding").get<std::string>());
        f += check(v0.size() == 4 && v1.size() == 4, "base64 decoded lengths match dim=4");
        for (std::size_t i = 0; i < 4; ++i) {
            f += check(std::bit_cast<std::uint32_t>(v0[i]) ==
                           std::bit_cast<std::uint32_t>(res.embeddings[i]),
                       "base64 row 0 bit-exact IEEE-754 LE FP32");
            f += check(std::bit_cast<std::uint32_t>(v1[i]) ==
                           std::bit_cast<std::uint32_t>(res.embeddings[4 + i]),
                       "base64 row 1 bit-exact IEEE-754 LE FP32");
        }
        // Known vector check: 1.0f = 0x3F800000 -> LE bytes [0x00, 0x00, 0x80, 0x3F] -> "AACAPw=="
        const float one = 1.0F;
        f += check(encode_f32_le_base64(std::span<const float>(&one, 1)) == "AACAPw==",
                   "1.0f LE base64 matches RFC 4648 reference");
    }

    return f;
}

int test_ollama_embed_contract() {
    using namespace ninfer::serve;
    const EmbeddingValidationLimits limits{.native_output_dim = 768};
    int f = 0;

    // Default truncate = true
    {
        const RequestJson body = {{"model", "embeddinggemma-2"},
                                  {"input", "search_query: what is NInfer?"},
                                  {"keep_alive", "5m"}};
        const auto req         = parse_ollama_embed_request(body, limits);
        f += check(req.engine_request.truncate == true, "ollama defaults truncate=true");
        f += check(req.engine_request.inputs.size() == 1 &&
                       std::get<std::string>(req.engine_request.inputs[0]) ==
                           "search_query: what is NInfer?",
                   "ollama string input parsed");
    }

    // Explicit truncate=false, array<string>, dimensions=128
    {
        const RequestJson body = {{"model", "embeddinggemma-2"},
                                  {"input", RequestJson::array({"doc a", "doc b"})},
                                  {"truncate", false},
                                  {"dimensions", 128}};
        const auto req         = parse_ollama_embed_request(body, limits);
        f += check(req.engine_request.truncate == false, "ollama explicit truncate=false");
        f += check(req.engine_request.dimensions == 128U, "ollama dimensions=128 parsed");
        f += check(req.engine_request.inputs.size() == 2, "ollama array<string> parsed");
    }

    // Reject token IDs and invalid fields
    {
        auto err = expect_api_error(
            [&] {
                (void)parse_ollama_embed_request(
                    RequestJson{{"model", "m"}, {"input", RequestJson::array({1, 2, 3})}}, limits);
            },
            f, "ollama rejects int array");
        f += check(err.status == 400 && err.param == "input", "ollama rejects int array -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_ollama_embed_request(
                    RequestJson{{"model", "m"}, {"input", "hi"}, {"truncate", "yes"}}, limits);
            },
            f, "ollama rejects non-bool truncate");
        f += check(err.status == 400 && err.param == "truncate", "non-bool truncate -> 400");

        const auto err_json = nlohmann::json::parse(make_ollama_error_body(err));
        f += check(err_json.is_object() && err_json.contains("error") &&
                       err_json.at("error").is_string() && err_json.size() == 1,
                   "ollama error body is {error: string}");
    }

    // Response schema (nanoseconds, load_duration=0, prompt_eval_count)
    {
        ninfer::EmbeddingResult res;
        res.dimensions   = 3;
        res.embeddings   = {0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F};
        res.total_tokens = 19;
        const std::string raw =
            make_ollama_embed_response("embeddinggemma-2", res, 642'500ULL);
        const auto j = nlohmann::json::parse(raw);
        f += check(j.at("model") == "embeddinggemma-2", "ollama response model");
        f += check(j.at("embeddings").is_array() && j.at("embeddings").size() == 2 &&
                       j.at("embeddings")[0].size() == 3,
                   "ollama response embeddings shape [2, 3]");
        f += check(j.at("total_duration") == 642500, "ollama total_duration in nanoseconds");
        f += check(j.at("load_duration") == 0, "ollama load_duration == 0");
        f += check(j.at("prompt_eval_count") == 19, "ollama prompt_eval_count == total_tokens");
    }

    return f;
}

int test_detect_artifact_purpose() {
    namespace fs       = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "ninfer_embed_purpose_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    int f = 0;

    const fs::path embed_art = dir / "embed.ninfer";
    write_fake_v3_artifact(
        embed_art,
        {{"components",
          {{"text",
            {{"config",
              {{"architectures", {"GemmaEmbedding2"}},
               {"model_type", "gemma_embedding2"}}}}}}}});
    f += check(ninfer::serve::detect_artifact_purpose(embed_art) == ninfer::EnginePurpose::Embedding,
               "GemmaEmbedding2 v3 artifact detected as EnginePurpose::Embedding");

    const fs::path gen_art = dir / "gen.ninfer";
    write_fake_v3_artifact(
        gen_art,
        {{"components",
          {{"text", {{"config", {{"architectures", {"Qwen3_5ForCausalLM"}}}}}}}}});
    f += check(ninfer::serve::detect_artifact_purpose(gen_art) == ninfer::EnginePurpose::Generation,
               "Qwen3_5ForCausalLM v3 artifact detected as EnginePurpose::Generation");

    f += check(ninfer::serve::detect_artifact_purpose(dir / "missing.ninfer") ==
                   ninfer::EnginePurpose::Generation,
               "missing file falls back to Generation for Engine error handling");

    fs::remove_all(dir, ec);
    return f;
}

int test_multimodal_embeddings_wire_and_flags() {
    using namespace ninfer::serve;
    int f = 0;
    const EmbeddingValidationLimits limits{.native_output_dim = 768};

    // CLI flags: auto-load default (nullopt), --no-vision (false), --vision (true), --no-audio (false)
    {
        std::vector<std::string> args = {"ninfer-serve", "model.ninfer"};
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        const auto opts =
            ninfer::product::parse_serve_options(static_cast<int>(argv.size()), argv.data());
        f += check(!opts.launch.engine.embedding.enable_vision.has_value(),
                   "default embedding.enable_vision is unset (auto-load)");
        f += check(!opts.launch.engine.embedding.enable_audio.has_value(),
                   "default embedding.enable_audio is unset");
    }
    {
        std::vector<std::string> args = {"ninfer-serve", "model.ninfer", "--no-vision",
                                         "--no-audio"};
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        const auto opts =
            ninfer::product::parse_serve_options(static_cast<int>(argv.size()), argv.data());
        f += check(opts.launch.engine.embedding.enable_vision.has_value() &&
                       !*opts.launch.engine.embedding.enable_vision,
                   "--no-vision sets embedding.enable_vision=false");
        f += check(opts.launch.engine.embedding.enable_audio.has_value() &&
                       !*opts.launch.engine.embedding.enable_audio,
                   "--no-audio sets embedding.enable_audio=false");
    }

    // OpenAI/vLLM content-parts single item (text + image_url + video_url)
    {
        const RequestJson body = {
            {"model", "embeddinggemma-2"},
            {"input",
             RequestJson::array(
                 {{{"type", "text"}, {"text", "Describe:"}},
                  {{"type", "image_url"},
                   {"image_url", {{"url", "data:image/png;base64,iVBORw0="}, {"max_soft_tokens", 70}}}},
                  {{"type", "video_url"},
                   {"video_url",
                    {{"url", "file:///C:/tmp/my%20clip.mp4"}, {"fps", 2.0}, {"max_frames", 16}}}}})},
        };
        const auto req = parse_openai_embedding_request(body, limits);
        f += check(req.engine_request.inputs.size() == 1, "content-parts -> 1 input");
        f += check(req.media_sources.size() == 2, "content-parts -> 2 media sources");
        f += check(req.media_sources[0].kind == ninfer::MediaKind::Image &&
                       req.media_sources[0].source.kind ==
                           ninfer::product::media_acquire::SourceKind::Data,
                   "image_url data URI parsed");
        f += check(req.media_sources[1].kind == ninfer::MediaKind::Video &&
                       req.media_sources[1].source.kind ==
                           ninfer::product::media_acquire::SourceKind::Path &&
                       req.media_sources[1].source.value.find("my clip.mp4") != std::string::npos,
                   "video_url file:// URI decoded");
        const auto& mm = std::get<ninfer::MultimodalEmbeddingInput>(req.engine_request.inputs[0]);
        f += check(mm.parts.size() == 3 && mm.parts[1].max_soft_tokens == 70 &&
                       mm.parts[2].video_fps == 2.0 && mm.parts[2].video_max_frames == 16,
                   "per-part max_soft_tokens/fps/max_frames preserved");
    }

    // OpenAI/vLLM batch of content-parts arrays
    {
        const RequestJson body = {
            {"input",
             RequestJson::array(
                 {RequestJson::array({{{"type", "image_url"},
                                       {"image_url", {{"url", "data:image/png;base64,AAAA"}}}}}),
                  RequestJson::array({{{"type", "text"}, {"text", "hi"}}})})},
        };
        const auto req = parse_openai_embedding_request(body, limits);
        f += check(req.engine_request.inputs.size() == 2 && req.media_sources.size() == 1 &&
                       req.media_sources[0].input_index == 0,
                   "batch of content-part arrays parsed");
    }

    // OpenAI/vLLM top-level messages array
    {
        const RequestJson body = {
            {"messages",
             RequestJson::array(
                 {{{"role", "system"}, {"content", "Prefix: "}},
                  {{"role", "user"},
                   {"content",
                    RequestJson::array(
                        {{{"type", "text"}, {"text", "Look:"}},
                         {{"type", "image_url"},
                          {"image_url", {{"url", "data:image/png;base64,AAAA"}}}}})}}})},
        };
        const auto req = parse_openai_embedding_request(body, limits);
        f += check(req.engine_request.inputs.size() == 1 && req.media_sources.size() == 1,
                   "messages -> 1 multimodal input");
        const auto& mm = std::get<ninfer::MultimodalEmbeddingInput>(req.engine_request.inputs[0]);
        f += check(mm.parts.size() == 3 && mm.parts[0].text == "Prefix: " &&
                       mm.parts[1].text == "Look:",
                   "messages places system text before user parts");
    }

    // Sentence-Transformers dict (single + batch + multi-image space separator)
    {
        const RequestJson body = {
            {"input",
             {{"text", "Compare <|image|> and <|video|>"},
              {"image", "data:image/png;base64,AAAA"},
              {"video", "data:video/mp4;base64,BBBB"},
              {"max_soft_tokens", 140}}},
        };
        const auto req = parse_openai_embedding_request(body, limits);
        f += check(req.engine_request.inputs.size() == 1 && req.media_sources.size() == 2,
                   "ST dict single parsed");
        const auto& mm = std::get<ninfer::MultimodalEmbeddingInput>(req.engine_request.inputs[0]);
        f += check(mm.max_soft_tokens == 140 && mm.parts.size() == 3, "ST dict parts & budget");
    }
    {
        const RequestJson body = {
            {"input",
             RequestJson::array(
                 {{{"image", RequestJson::array({"data:image/png;base64,AA==",
                                                 "data:image/png;base64,BB=="})}},
                  {{"text", "second"}}})},
        };
        const auto req = parse_openai_embedding_request(body, limits);
        f += check(req.engine_request.inputs.size() == 2 && req.media_sources.size() == 2,
                   "ST dict batch parsed");
        const auto& mm0 = std::get<ninfer::MultimodalEmbeddingInput>(req.engine_request.inputs[0]);
        f += check(mm0.parts.size() == 3 && mm0.parts[1].kind == ninfer::MessagePartKind::Text &&
                       mm0.parts[1].text == " ",
                   "ST media-only multi-item inserts space separator");
    }

    // Heterogeneous multimodal batch: string + OpenAI parts array + ST dict
    {
        const RequestJson body = {
            {"input",
             RequestJson::array(
                 {"plain query",
                  RequestJson::array({{{"type", "image_url"},
                                       {"image_url", {{"url", "data:image/png;base64,AA=="}}}}}),
                  RequestJson{{"text", "clip: <|video|>"},
                              {"video", "data:video/mp4;base64,AA=="}}})}};
        const auto req = parse_openai_embedding_request(body, limits);
        f += check(req.engine_request.inputs.size() == 3 && req.media_sources.size() == 2,
                   "heterogeneous batch parsed");
        f += check(std::holds_alternative<std::string>(req.engine_request.inputs[0]) &&
                       req.media_sources[0].input_index == 1 &&
                       req.media_sources[1].input_index == 2,
                   "heterogeneous batch media indices align");
    }

    // Audio wire formats: audio_url, input_audio, ST dict audio, interleaved batch
    {
        const RequestJson body = {
            {"model", "embeddinggemma-2"},
            {"input",
             RequestJson::array(
                 {{{"type", "text"}, {"text", "Listen:"}},
                  {{"type", "audio_url"},
                   {"audio_url", {{"url", "data:audio/wav;base64,UklGRg=="}}}},
                  {{"type", "input_audio"},
                   {"input_audio", {{"data", "UklGRg=="}, {"format", "wav"}}}}})},
        };
        const auto req = parse_openai_embedding_request(body, limits);
        f += check(req.engine_request.inputs.size() == 1 && req.media_sources.size() == 2,
                   "audio_url + input_audio parsed");
        f += check(req.media_sources[0].kind == ninfer::MediaKind::Audio &&
                       req.media_sources[0].source.kind ==
                           ninfer::product::media_acquire::SourceKind::Data &&
                       req.media_sources[1].kind == ninfer::MediaKind::Audio &&
                       req.media_sources[1].source.kind ==
                           ninfer::product::media_acquire::SourceKind::Data &&
                       req.media_sources[1].source.value == "data:audio/wav;base64,UklGRg==",
                   "audio_url and input_audio normalized to data URIs");
    }
    {
        const RequestJson body = {
            {"input",
             {{"text", "Compare <|image|> and <|audio|>"},
              {"image", "data:image/png;base64,AAAA"},
              {"audio", "data:audio/wav;base64,UklGRg=="}}},
        };
        const auto req = parse_openai_embedding_request(body, limits);
        f += check(req.engine_request.inputs.size() == 1 && req.media_sources.size() == 2 &&
                       req.media_sources[0].kind == ninfer::MediaKind::Image &&
                       req.media_sources[1].kind == ninfer::MediaKind::Audio,
                   "ST dict text + image + audio parsed");
    }
    {
        const RequestJson body = {
            {"input", {{"audio", RequestJson::array({"data:audio/wav;base64,AA==",
                                                     "file:///C:/tmp/clip%201.wav"})}}},
        };
        const auto req = parse_openai_embedding_request(body, limits);
        f += check(req.engine_request.inputs.size() == 1 && req.media_sources.size() == 2 &&
                       req.media_sources[1].source.kind ==
                           ninfer::product::media_acquire::SourceKind::Path &&
                       req.media_sources[1].source.value.find("clip 1.wav") != std::string::npos,
                   "ST dict audio array + file:// URI parsed");
    }

    // Clean 400 errors: invalid input_audio, input+messages mutual exclusion, security guards
    {
        auto err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"input", RequestJson::array({{{"type", "input_audio"},
                                                               {"input_audio", {{"format", "wav"}}}}})}},
                    limits);
            },
            f, "input_audio without data rejected");
        f += check(err.status == 400, "input_audio without data -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"input", RequestJson::array({{{"type", "input_audio"},
                                                               {"input_audio",
                                                                {{"data", "UklGRg=="},
                                                                 {"format", "exe"}}}}})}},
                    limits);
            },
            f, "input_audio unknown format rejected");
        f += check(err.status == 400, "input_audio unknown format -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"input", RequestJson::array({{{"type", "input_audio"},
                                                               {"input_audio",
                                                                {{"data", "AAAA"},
                                                                 {"url", "file:///C:/Windows/win.ini"}}}}})}},
                    limits);
            },
            f, "input_audio injected url rejected");
        f += check(err.status == 400, "input_audio injected url -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"input", RequestJson::array({{{"type", "input_audio"},
                                                               {"input_audio",
                                                                {{"data", "data:image/png;base64,AAAA"}}}}})}},
                    limits);
            },
            f, "input_audio non-audio data URI rejected");
        f += check(err.status == 400, "input_audio non-audio data URI -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"input", RequestJson::array({{{"type", "audio_url"},
                                                               {"audio_url",
                                                                {{"url", "data:audio/wav;base64,AAAA"},
                                                                 {"data", "AAAA"}}}}})}},
                    limits);
            },
            f, "audio_url ambiguous url+data rejected");
        f += check(err.status == 400, "audio_url ambiguous url+data -> 400");

        for (const char* fmt : {"WAV", "mp3", "opus", "webm", "flac", "m4a", "ogg"}) {
            const auto ok_req = parse_openai_embedding_request(
                RequestJson{{"input", RequestJson::array({{{"type", "input_audio"},
                                                           {"input_audio",
                                                            {{"data", "UklGRg=="}, {"format", fmt}}}}})}},
                limits);
            f += check(ok_req.media_sources.size() == 1 &&
                           ok_req.media_sources[0].kind == ninfer::MediaKind::Audio,
                       "allowed input_audio format accepted");
        }

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"input", RequestJson::array(
                                              {{{"type", "audio_url"},
                                                {"audio_url",
                                                 {{"url", "file://attacker/share/a.wav"}}}}})}},
                    limits);
            },
            f, "audio_url remote file:// rejected");
        f += check(err.status == 400, "audio_url remote file:// -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"input", "hi"},
                                {"messages", RequestJson::array({{{"role", "user"}, {"content", "hi"}}})}},
                    limits);
            },
            f, "input + messages rejected");
        f += check(err.status == 400, "input + messages -> 400");

        // Security & edge-case regressions: UNC/remote file://, NUL byte, unbounded fps, system parts
        for (const char* bad_file : {
                 "file://attacker/share/x.png",
                 "file:////10.0.0.1/share/x.png",
                 "file:///%2f%2f10.0.0.1/share/x.png",
                 "file:///%5c%5c10.0.0.1/share/x.png",
                 "file:///C:/tmp/a%00b.png",
             }) {
            const std::string lbl_rej = std::string("bad file URI rejected: ") + bad_file;
            const std::string lbl_400 = std::string("bad file URI -> 400: ") + bad_file;
            err = expect_api_error(
                [&] {
                    (void)parse_openai_embedding_request(
                        RequestJson{{"input", RequestJson::array(
                                                  {{{"type", "image_url"},
                                                    {"image_url", {{"url", bad_file}}}}})}},
                        limits);
                },
                f, lbl_rej.c_str());
            f += check(err.status == 400, lbl_400.c_str());
        }

        // Unbounded video fps rejected (> 120)
        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{
                        {"input", RequestJson::array(
                                      {{{"type", "video_url"},
                                        {"video_url",
                                         {{"url", "data:video/mp4;base64,AA=="}, {"fps", 1e9}}}}})}},
                    limits);
            },
            f, "unbounded fps rejected");
        f += check(err.status == 400, "fps=1e9 -> 400");

        // System message non-text & audio parts rejected
        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{
                        {"messages",
                         RequestJson::array(
                             {{{"role", "system"},
                               {"content",
                                RequestJson::array(
                                    {{{"type", "audio_url"},
                                      {"audio_url", {{"url", "data:audio/wav;base64,AAAA"}}}}})}},
                              {{"role", "user"}, {"content", "hello"}}})}},
                    limits);
            },
            f, "system message audio_url rejected");
        f += check(err.status == 400, "system audio_url -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{
                        {"messages",
                         RequestJson::array(
                             {{{"role", "system"},
                               {"content",
                                RequestJson::array(
                                    {{{"type", "image_url"},
                                      {"image_url", {{"url", "data:image/png;base64,AAAA"}}}}})}},
                              {{"role", "user"}, {"content", "hello"}}})}},
                    limits);
            },
            f, "system message image_url rejected");
        f += check(err.status == 400, "system image_url -> 400");
    }

    return f;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_max_batch_tokens_option();
    failures += test_openai_embeddings_parsing();
    failures += test_openai_embeddings_serialization_and_base64();
    failures += test_ollama_embed_contract();
    failures += test_detect_artifact_purpose();
    failures += test_multimodal_embeddings_wire_and_flags();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
