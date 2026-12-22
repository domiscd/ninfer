#include "serve/openai_embeddings.h"

#include <nlohmann/json.hpp>

#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::serve {
namespace {

using Json = nlohmann::ordered_json;

[[noreturn]] void embed_bad_request(std::string message, std::string param = {},
                                    std::string code = {}) {
    ApiError error;
    error.status  = 400;
    error.type    = "invalid_request_error";
    error.message = std::move(message);
    error.param   = std::move(param);
    error.code    = std::move(code);
    throw ApiException(std::move(error));
}

ninfer::TokenId parse_token_id(const RequestJson& value, std::string_view param) {
    if (!value.is_number_integer()) {
        embed_bad_request("token IDs must be non-negative integers", std::string(param));
    }
    if (value.is_number_unsigned()) {
        const auto raw = value.get<std::uint64_t>();
        if (raw > static_cast<std::uint64_t>(std::numeric_limits<ninfer::TokenId>::max())) {
            embed_bad_request("token ID is out of range", std::string(param));
        }
        return static_cast<ninfer::TokenId>(raw);
    }
    const auto raw = value.get<std::int64_t>();
    if (raw < 0 || raw > static_cast<std::int64_t>(std::numeric_limits<ninfer::TokenId>::max())) {
        embed_bad_request("token IDs must be non-negative 32-bit integers", std::string(param));
    }
    return static_cast<ninfer::TokenId>(raw);
}

std::vector<ninfer::TokenId> parse_token_array(const RequestJson& arr, std::string_view param) {
    if (!arr.is_array() || arr.empty()) {
        embed_bad_request("token input array must be non-empty", std::string(param));
    }
    std::vector<ninfer::TokenId> tokens;
    tokens.reserve(arr.size());
    for (const RequestJson& elem : arr) {
        tokens.push_back(parse_token_id(elem, param));
    }
    return tokens;
}

std::optional<std::uint32_t> parse_dimensions(const RequestJson& body,
                                              const EmbeddingValidationLimits& limits) {
    if (!body.contains("dimensions") || body.at("dimensions").is_null()) { return std::nullopt; }
    const RequestJson& value = body.at("dimensions");
    if (!value.is_number_integer()) {
        embed_bad_request("dimensions must be a positive integer", "dimensions");
    }
    std::uint64_t dim = 0;
    if (value.is_number_unsigned()) {
        dim = value.get<std::uint64_t>();
    } else {
        const auto signed_dim = value.get<std::int64_t>();
        if (signed_dim <= 0) {
            embed_bad_request("dimensions must be a positive integer", "dimensions");
        }
        dim = static_cast<std::uint64_t>(signed_dim);
    }
    if (dim == 0 || dim > std::numeric_limits<std::uint32_t>::max()) {
        embed_bad_request("dimensions must be a positive 32-bit integer", "dimensions");
    }
    if (limits.native_output_dim > 0 && dim > limits.native_output_dim) {
        embed_bad_request("dimensions must be between 1 and " +
                              std::to_string(limits.native_output_dim),
                          "dimensions");
    }
    return static_cast<std::uint32_t>(dim);
}

std::optional<std::uint32_t> parse_optional_u32_range(const RequestJson& obj, const char* key,
                                                      std::uint32_t lo, std::uint32_t hi,
                                                      std::string_view param) {
    if (!obj.contains(key) || obj.at(key).is_null()) { return std::nullopt; }
    const RequestJson& value = obj.at(key);
    if (!value.is_number_integer()) {
        embed_bad_request(std::string(key) + " must be an integer", std::string(param));
    }
    std::int64_t raw = value.is_number_unsigned()
                           ? static_cast<std::int64_t>(std::min<std::uint64_t>(
                                 value.get<std::uint64_t>(),
                                 static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())))
                           : value.get<std::int64_t>();
    if (raw < static_cast<std::int64_t>(lo) || raw > static_cast<std::int64_t>(hi)) {
        embed_bad_request(std::string(key) + " must be in [" + std::to_string(lo) + ", " +
                              std::to_string(hi) + "]",
                          std::string(param));
    }
    return static_cast<std::uint32_t>(raw);
}

constexpr double kMaxVideoFps = 120.0;

std::optional<double> parse_optional_positive_double(const RequestJson& obj, const char* key,
                                                     std::string_view param,
                                                     double max_value = kMaxVideoFps) {
    if (!obj.contains(key) || obj.at(key).is_null()) { return std::nullopt; }
    const RequestJson& value = obj.at(key);
    if (!value.is_number()) {
        embed_bad_request(std::string(key) + " must be a positive number", std::string(param));
    }
    const double v = value.get<double>();
    if (!std::isfinite(v) || !(v > 0.0) || v > max_value) {
        embed_bad_request(std::string(key) + " must be finite and in (0, " +
                              std::to_string(static_cast<int>(max_value)) + "]",
                          std::string(param));
    }
    return v;
}

int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::string percent_decode(std::string_view input, std::string_view param) {
    std::string out;
    out.reserve(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (input[i] == '%') {
            if (i + 2 >= input.size()) {
                embed_bad_request("malformed percent-encoding in file URI", std::string(param));
            }
            const int hi = hex_nibble(input[i + 1]);
            const int lo = hex_nibble(input[i + 2]);
            if (hi < 0 || lo < 0) {
                embed_bad_request("malformed percent-encoding in file URI", std::string(param));
            }
            const char ch = static_cast<char>((hi << 4) | lo);
            if (ch == '\0') {
                embed_bad_request("file URI must not contain NUL bytes", std::string(param));
            }
            out.push_back(ch);
            i += 2;
        } else {
            if (input[i] == '\0') {
                embed_bad_request("file URI must not contain NUL bytes", std::string(param));
            }
            out.push_back(input[i]);
        }
    }
    return out;
}

std::string decode_file_uri_to_path(std::string_view uri, std::string_view param) {
    // Strictly accept local-host RFC 8089 URIs only: file:///C:/path, file:///abs/path,
    // or file://localhost/path. Reject remote authorities, UNC/SMB shares, and NUL bytes.
    constexpr std::string_view kScheme = "file://";
    std::string_view rest              = uri.substr(kScheme.size());
    if (rest.starts_with("localhost/")) {
        rest.remove_prefix(std::string_view("localhost").size());
    }
    if (rest.empty() || rest.front() != '/') {
        embed_bad_request("file URI must specify a local path without a remote host",
                          std::string(param));
    }
    if (rest.size() >= 2 && (rest[1] == '/' || rest[1] == '\\')) {
        embed_bad_request("file URI must not reference a UNC or network share path",
                          std::string(param));
    }
    std::string decoded = percent_decode(rest, param);
    if (decoded.empty() || decoded.front() != '/' ||
        (decoded.size() >= 2 && (decoded[1] == '/' || decoded[1] == '\\'))) {
        embed_bad_request("file URI must not reference a UNC or network share path",
                          std::string(param));
    }
#if defined(_WIN32)
    // On Windows require an explicit drive-letter path ("/C:/..." or "/C:\...") so bare
    // root-relative or UNC-like paths cannot reach network shares.
    if (decoded.size() < 4 || !std::isalpha(static_cast<unsigned char>(decoded[1])) ||
        decoded[2] != ':' || (decoded[3] != '/' && decoded[3] != '\\')) {
        embed_bad_request("Windows file URI must specify an absolute drive path (file:///C:/...)",
                          std::string(param));
    }
    decoded.erase(decoded.begin());
#endif
    return decoded;
}

std::string extract_data_uri_mime(std::string_view uri) {
    constexpr std::string_view kPrefix = "data:";
    if (!uri.starts_with(kPrefix)) { return {}; }
    const std::size_t end = uri.find_first_of(";,", kPrefix.size());
    if (end == std::string_view::npos || end <= kPrefix.size()) { return {}; }
    return std::string(uri.substr(kPrefix.size(), end - kPrefix.size()));
}

ninfer::product::media_acquire::Source parse_media_uri_string(const std::string& uri,
                                                              std::string_view field,
                                                              std::string_view param) {
    if (uri.empty()) {
        embed_bad_request(std::string(field) + " URL must not be empty", std::string(param));
    }
    ninfer::product::media_acquire::Source src;
    if (uri.starts_with("data:")) {
        src.kind       = ninfer::product::media_acquire::SourceKind::Data;
        src.media_type = extract_data_uri_mime(uri);
        src.value      = uri;
    } else if (uri.starts_with("http://") || uri.starts_with("https://")) {
        src.kind  = ninfer::product::media_acquire::SourceKind::Url;
        src.value = uri;
    } else if (uri.starts_with("file://")) {
        src.kind  = ninfer::product::media_acquire::SourceKind::Path;
        src.value = decode_file_uri_to_path(uri, param);
    } else {
        embed_bad_request(std::string(field) + " must use data:, http(s)://, or file:// URI",
                          std::string(param));
    }
    return src;
}

struct ParsedMediaDescriptor {
    ninfer::product::media_acquire::Source source;
    std::optional<std::uint32_t> max_soft_tokens;
    std::optional<double> video_fps;
    std::optional<std::uint32_t> video_max_frames;
};

ParsedMediaDescriptor parse_media_value(const RequestJson& value, const char* field,
                                        bool is_video, std::string_view param) {
    ParsedMediaDescriptor out;
    if (value.is_string()) {
        out.source = parse_media_uri_string(value.get_ref<const std::string&>(), field, param);
        return out;
    }
    if (value.is_object()) {
        if (!value.contains("url") || !value.at("url").is_string()) {
            embed_bad_request(std::string(field) + " object must contain a string 'url'",
                              std::string(param));
        }
        out.source =
            parse_media_uri_string(value.at("url").get_ref<const std::string&>(), field, param);
        out.max_soft_tokens = parse_optional_u32_range(value, "max_soft_tokens", 70, 1120, param);
        if (is_video) {
            out.video_fps        = parse_optional_positive_double(value, "fps", param);
            out.video_max_frames = parse_optional_u32_range(value, "max_frames", 1, 256, param);
        }
        return out;
    }
    embed_bad_request(std::string(field) + " must be a URL string or object with 'url'",
                      std::string(param));
}

bool starts_with_ci(std::string_view s, std::string_view prefix) noexcept {
    if (s.size() < prefix.size()) { return false; }
    for (std::size_t i = 0; i < prefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

bool is_allowed_audio_format(std::string_view fmt) noexcept {
    return fmt == "wav" || fmt == "wave" || fmt == "x-wav" || fmt == "mp3" || fmt == "mpeg" ||
           fmt == "ogg" || fmt == "flac" || fmt == "x-flac" || fmt == "m4a" || fmt == "x-m4a" ||
           fmt == "mp4" || fmt == "opus" || fmt == "webm" || fmt == "aac" || fmt == "aiff" ||
           fmt == "aif" || fmt == "x-aiff";
}

ParsedMediaDescriptor parse_inline_audio_data_object(const RequestJson& value, const char* field,
                                                     std::string_view param) {
    ParsedMediaDescriptor out;
    const std::string& raw_data = value.at("data").get_ref<const std::string&>();
    if (raw_data.empty()) {
        embed_bad_request(std::string(field) + " 'data' must not be empty", std::string(param));
    }
    if (starts_with_ci(raw_data, "data:")) {
        const std::string mime = extract_data_uri_mime(raw_data);
        if (!starts_with_ci(mime, "audio/")) {
            embed_bad_request(std::string(field) + " data URI must have an 'audio/*' MIME type",
                              std::string(param));
        }
        out.source.kind       = ninfer::product::media_acquire::SourceKind::Data;
        out.source.media_type = mime;
        out.source.value      = raw_data;
        return out;
    }
    std::string fmt = "wav";
    if (value.contains("format") && !value.at("format").is_null()) {
        if (!value.at("format").is_string()) {
            embed_bad_request(std::string(field) + " 'format' must be a string",
                              std::string(param));
        }
        fmt = value.at("format").get<std::string>();
        if (fmt.empty() || fmt.size() > 16) {
            embed_bad_request(std::string(field) + " 'format' is invalid", std::string(param));
        }
        for (char& ch : fmt) {
            const unsigned char uc = static_cast<unsigned char>(ch);
            ch                     = static_cast<char>(std::tolower(uc));
        }
        if (!is_allowed_audio_format(fmt)) {
            embed_bad_request(std::string(field) + " unsupported audio format '" + fmt + "'",
                              std::string(param));
        }
    }
    out.source.kind       = ninfer::product::media_acquire::SourceKind::Data;
    out.source.media_type = "audio/" + fmt;
    out.source.value      = "data:audio/" + fmt + ";base64," + raw_data;
    return out;
}

ParsedMediaDescriptor parse_audio_url_value(const RequestJson& value, const char* field,
                                            std::string_view param) {
    ParsedMediaDescriptor out;
    if (value.is_string()) {
        out.source = parse_media_uri_string(value.get_ref<const std::string&>(), field, param);
        return out;
    }
    if (value.is_object()) {
        const bool has_url  = value.contains("url") && !value.at("url").is_null();
        const bool has_data = value.contains("data") && !value.at("data").is_null();
        if (has_url && has_data) {
            embed_bad_request(std::string(field) + " object must not contain both 'url' and 'data'",
                              std::string(param));
        }
        if (has_url) {
            if (!value.at("url").is_string()) {
                embed_bad_request(std::string(field) + " 'url' must be a string",
                                  std::string(param));
            }
            out.source =
                parse_media_uri_string(value.at("url").get_ref<const std::string&>(), field, param);
            return out;
        }
        if (has_data) {
            if (!value.at("data").is_string()) {
                embed_bad_request(std::string(field) + " 'data' must be a string",
                                  std::string(param));
            }
            return parse_inline_audio_data_object(value, field, param);
        }
        embed_bad_request(std::string(field) +
                              " object must contain a string 'url' or base64 'data'",
                          std::string(param));
    }
    embed_bad_request(std::string(field) + " must be a URL string or object with 'url' or 'data'",
                      std::string(param));
}

ParsedMediaDescriptor parse_input_audio_value(const RequestJson& value, std::string_view param) {
    if (!value.is_object()) {
        embed_bad_request("input_audio must be an object containing a base64 string 'data'",
                          std::string(param));
    }
    if (value.contains("url")) {
        embed_bad_request("input_audio does not accept 'url'; use 'audio_url' for URLs",
                          std::string(param));
    }
    if (!value.contains("data") || !value.at("data").is_string()) {
        embed_bad_request("input_audio must be an object containing a base64 string 'data'",
                          std::string(param));
    }
    return parse_inline_audio_data_object(value, "input_audio", param);
}

struct MultimodalDefaults {
    std::optional<std::uint32_t> max_soft_tokens;
    std::optional<double> video_fps;
    std::optional<std::uint32_t> video_max_frames;
};

void append_content_parts_array(const RequestJson& parts_arr, std::size_t input_index,
                                std::string_view param, ninfer::MultimodalEmbeddingInput& mm,
                                std::vector<OpenAIEmbeddingMediaSource>& media_sources) {
    if (!parts_arr.is_array() || parts_arr.empty()) {
        embed_bad_request("multimodal content parts array must not be empty", std::string(param));
    }
    for (std::size_t i = 0; i < parts_arr.size(); ++i) {
        const RequestJson& part = parts_arr[i];
        const std::string p     = std::string(param) + "[" + std::to_string(i) + "]";
        if (!part.is_object() || !part.contains("type") || !part.at("type").is_string()) {
            embed_bad_request("content part must be an object with a string 'type'", p);
        }
        const std::string& type = part.at("type").get_ref<const std::string&>();
        if (type == "text") {
            if (!part.contains("text") || !part.at("text").is_string()) {
                embed_bad_request("text content part must contain a string 'text'", p);
            }
            ninfer::EmbeddingPart ep;
            ep.kind = ninfer::MessagePartKind::Text;
            ep.text = part.at("text").get<std::string>();
            mm.parts.push_back(std::move(ep));
        } else if (type == "image_url" || type == "image") {
            const char* field = part.contains("image_url") ? "image_url" : "image";
            if (!part.contains(field)) {
                embed_bad_request("image content part must contain 'image_url' or 'image'", p);
            }
            auto desc = parse_media_value(part.at(field), field, /*is_video=*/false, p);
            if (!desc.max_soft_tokens) {
                desc.max_soft_tokens =
                    parse_optional_u32_range(part, "max_soft_tokens", 70, 1120, p);
            }
            const std::size_t part_idx = mm.parts.size();
            ninfer::EmbeddingPart ep;
            ep.kind            = ninfer::MessagePartKind::Media;
            ep.media.kind      = ninfer::MediaKind::Image;
            ep.max_soft_tokens = desc.max_soft_tokens;
            mm.parts.push_back(std::move(ep));
            media_sources.push_back(OpenAIEmbeddingMediaSource{
                .input_index = input_index,
                .part_index  = part_idx,
                .kind        = ninfer::MediaKind::Image,
                .source      = std::move(desc.source),
            });
        } else if (type == "video_url" || type == "video") {
            const char* field = part.contains("video_url") ? "video_url" : "video";
            if (!part.contains(field)) {
                embed_bad_request("video content part must contain 'video_url' or 'video'", p);
            }
            auto desc = parse_media_value(part.at(field), field, /*is_video=*/true, p);
            if (!desc.max_soft_tokens) {
                desc.max_soft_tokens =
                    parse_optional_u32_range(part, "max_soft_tokens", 70, 1120, p);
            }
            if (!desc.video_fps) {
                desc.video_fps = parse_optional_positive_double(part, "fps", p);
            }
            if (!desc.video_max_frames) {
                desc.video_max_frames = parse_optional_u32_range(part, "max_frames", 1, 256, p);
            }
            const std::size_t part_idx = mm.parts.size();
            ninfer::EmbeddingPart ep;
            ep.kind             = ninfer::MessagePartKind::Media;
            ep.media.kind       = ninfer::MediaKind::Video;
            ep.max_soft_tokens  = desc.max_soft_tokens;
            ep.video_fps        = desc.video_fps;
            ep.video_max_frames = desc.video_max_frames;
            mm.parts.push_back(std::move(ep));
            media_sources.push_back(OpenAIEmbeddingMediaSource{
                .input_index = input_index,
                .part_index  = part_idx,
                .kind        = ninfer::MediaKind::Video,
                .source      = std::move(desc.source),
            });
        } else if (type == "audio_url" || type == "audio") {
            const char* field = part.contains("audio_url") ? "audio_url" : "audio";
            if (!part.contains(field)) {
                embed_bad_request("audio content part must contain 'audio_url' or 'audio'", p);
            }
            auto desc                  = parse_audio_url_value(part.at(field), field, p);
            const std::size_t part_idx = mm.parts.size();
            ninfer::EmbeddingPart ep;
            ep.kind       = ninfer::MessagePartKind::Media;
            ep.media.kind = ninfer::MediaKind::Audio;
            mm.parts.push_back(std::move(ep));
            media_sources.push_back(OpenAIEmbeddingMediaSource{
                .input_index = input_index,
                .part_index  = part_idx,
                .kind        = ninfer::MediaKind::Audio,
                .source      = std::move(desc.source),
            });
        } else if (type == "input_audio") {
            if (!part.contains("input_audio")) {
                embed_bad_request("input_audio content part must contain 'input_audio'", p);
            }
            auto desc                  = parse_input_audio_value(part.at("input_audio"), p);
            const std::size_t part_idx = mm.parts.size();
            ninfer::EmbeddingPart ep;
            ep.kind       = ninfer::MessagePartKind::Media;
            ep.media.kind = ninfer::MediaKind::Audio;
            mm.parts.push_back(std::move(ep));
            media_sources.push_back(OpenAIEmbeddingMediaSource{
                .input_index = input_index,
                .part_index  = part_idx,
                .kind        = ninfer::MediaKind::Audio,
                .source      = std::move(desc.source),
            });
        } else {
            embed_bad_request("unsupported content part type '" + type + "'", p);
        }
    }
}

void append_st_dict_input(const RequestJson& obj, std::size_t input_index, std::string_view param,
                          const MultimodalDefaults& defaults,
                          std::vector<ninfer::EmbeddingInput>& inputs,
                          std::vector<OpenAIEmbeddingMediaSource>& media_sources) {
    if (!obj.is_object()) {
        embed_bad_request("multimodal input item must be an object", std::string(param));
    }

    ninfer::MultimodalEmbeddingInput mm;
    mm.max_soft_tokens = parse_optional_u32_range(obj, "max_soft_tokens", 70, 1120, param);
    if (!mm.max_soft_tokens) { mm.max_soft_tokens = defaults.max_soft_tokens; }
    mm.video_fps        = parse_optional_positive_double(obj, "fps", param);
    if (!mm.video_fps) { mm.video_fps = defaults.video_fps; }
    mm.video_max_frames = parse_optional_u32_range(obj, "max_frames", 1, 256, param);
    if (!mm.video_max_frames) { mm.video_max_frames = defaults.video_max_frames; }

    bool has_text = false;
    std::string text_value;
    if (obj.contains("text") && !obj.at("text").is_null()) {
        if (!obj.at("text").is_string()) {
            embed_bad_request("multimodal input 'text' must be a string", std::string(param));
        }
        text_value = obj.at("text").get<std::string>();
        has_text   = !text_value.empty();
    }

    std::vector<std::pair<ninfer::MediaKind, ParsedMediaDescriptor>> media_items;
    auto collect_media = [&](const char* key, ninfer::MediaKind kind, bool is_video) {
        if (!obj.contains(key) || obj.at(key).is_null()) { return; }
        const RequestJson& v = obj.at(key);
        if (v.is_array()) {
            if (v.empty()) {
                embed_bad_request(std::string("multimodal input '") + key +
                                      "' array must not be empty",
                                  std::string(param));
            }
            for (std::size_t idx = 0; idx < v.size(); ++idx) {
                const std::string item_param =
                    std::string(param) + "." + key + "[" + std::to_string(idx) + "]";
                media_items.emplace_back(
                    kind, (kind == ninfer::MediaKind::Audio)
                              ? parse_audio_url_value(v[idx], key, item_param)
                              : parse_media_value(v[idx], key, is_video, item_param));
            }
        } else {
            const std::string item_param = std::string(param) + "." + key;
            media_items.emplace_back(
                kind, (kind == ninfer::MediaKind::Audio)
                          ? parse_audio_url_value(v, key, item_param)
                          : parse_media_value(v, key, is_video, item_param));
        }
    };
    collect_media("image", ninfer::MediaKind::Image, /*is_video=*/false);
    collect_media("video", ninfer::MediaKind::Video, /*is_video=*/true);
    collect_media("audio", ninfer::MediaKind::Audio, /*is_video=*/false);

    if (!has_text && media_items.empty()) {
        if (obj.contains("text") && obj.at("text").is_string()) {
            // Allow explicit {"text": ""} just like raw "" text input.
            inputs.emplace_back(std::string{});
            return;
        }
        embed_bad_request(
            "multimodal input object must contain at least one of 'text', 'image', 'video', or 'audio'",
            std::string(param));
    }

    if (has_text) {
        ninfer::EmbeddingPart tp;
        tp.kind = ninfer::MessagePartKind::Text;
        tp.text = std::move(text_value);
        mm.parts.push_back(std::move(tp));
    }

    for (std::size_t i = 0; i < media_items.size(); ++i) {
        // Match EmbeddingGemma2Processor default when text is omitted and multiple media items exist.
        if (!has_text && i > 0) {
            ninfer::EmbeddingPart sep;
            sep.kind = ninfer::MessagePartKind::Text;
            sep.text = " ";
            mm.parts.push_back(std::move(sep));
        }
        auto& [kind, desc]         = media_items[i];
        const std::size_t part_idx = mm.parts.size();
        ninfer::EmbeddingPart ep;
        ep.kind             = ninfer::MessagePartKind::Media;
        ep.media.kind       = kind;
        ep.max_soft_tokens  = desc.max_soft_tokens;
        ep.video_fps        = desc.video_fps;
        ep.video_max_frames = desc.video_max_frames;
        mm.parts.push_back(std::move(ep));
        media_sources.push_back(OpenAIEmbeddingMediaSource{
            .input_index = input_index,
            .part_index  = part_idx,
            .kind        = kind,
            .source      = std::move(desc.source),
        });
    }

    inputs.emplace_back(std::move(mm));
}

void parse_messages_field(const RequestJson& messages, const MultimodalDefaults& defaults,
                          std::vector<ninfer::EmbeddingInput>& inputs,
                          std::vector<OpenAIEmbeddingMediaSource>& media_sources) {
    if (!messages.is_array() || messages.empty()) {
        embed_bad_request("messages must be a non-empty array", "messages");
    }

    ninfer::MultimodalEmbeddingInput mm;
    mm.max_soft_tokens  = defaults.max_soft_tokens;
    mm.video_fps        = defaults.video_fps;
    mm.video_max_frames = defaults.video_max_frames;
    const std::size_t input_index = inputs.size();

    // Follow chat_template.jinja: system messages' text first, then non-system messages in order.
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const RequestJson& msg = messages[i];
        const std::string p    = "messages[" + std::to_string(i) + "]";
        if (!msg.is_object()) { embed_bad_request("message must be an object", p); }
        const std::string role =
            (msg.contains("role") && msg.at("role").is_string()) ? msg.at("role").get<std::string>()
                                                                 : std::string("user");
        if (role != "system") { continue; }
        if (!msg.contains("content") || msg.at("content").is_null()) { continue; }
        const RequestJson& content = msg.at("content");
        if (content.is_string()) {
            ninfer::EmbeddingPart ep;
            ep.kind = ninfer::MessagePartKind::Text;
            ep.text = content.get<std::string>();
            mm.parts.push_back(std::move(ep));
        } else if (content.is_array()) {
            for (std::size_t j = 0; j < content.size(); ++j) {
                const RequestJson& part = content[j];
                const std::string pp    = p + ".content[" + std::to_string(j) + "]";
                if (!part.is_object()) {
                    embed_bad_request("system message content part must be an object", pp);
                }
                if (!part.contains("type") || !part.at("type").is_string()) {
                    embed_bad_request("system message content part must contain string 'type'", pp);
                }
                const std::string& type = part.at("type").get_ref<const std::string&>();
                if (type != "text") {
                    embed_bad_request("system message content parts only support type 'text'", pp);
                }
                if (!part.contains("text") || !part.at("text").is_string()) {
                    embed_bad_request("text content part must contain a string 'text'", pp);
                }
                ninfer::EmbeddingPart ep;
                ep.kind = ninfer::MessagePartKind::Text;
                ep.text = part.at("text").get<std::string>();
                mm.parts.push_back(std::move(ep));
            }
        } else {
            embed_bad_request("message content must be a string or content-parts array", p);
        }
    }

    for (std::size_t i = 0; i < messages.size(); ++i) {
        const RequestJson& msg = messages[i];
        const std::string p    = "messages[" + std::to_string(i) + "]";
        const std::string role =
            (msg.contains("role") && msg.at("role").is_string()) ? msg.at("role").get<std::string>()
                                                                 : std::string("user");
        if (role == "system") { continue; }
        if (!msg.contains("content") || msg.at("content").is_null()) {
            embed_bad_request("message must contain 'content'", p);
        }
        const RequestJson& content = msg.at("content");
        if (content.is_string()) {
            ninfer::EmbeddingPart ep;
            ep.kind = ninfer::MessagePartKind::Text;
            ep.text = content.get<std::string>();
            mm.parts.push_back(std::move(ep));
        } else if (content.is_array()) {
            append_content_parts_array(content, input_index, p + ".content", mm, media_sources);
        } else {
            embed_bad_request("message content must be a string or content-parts array", p);
        }
    }

    if (mm.parts.empty()) {
        embed_bad_request("messages produced no content", "messages");
    }
    inputs.emplace_back(std::move(mm));
}

bool is_content_part_object(const RequestJson& obj) {
    return obj.is_object() && obj.contains("type") && obj.at("type").is_string();
}

} // namespace

std::string encode_f32_le_base64(std::span<const float> values) {
    static_assert(sizeof(float) == 4, "IEEE-754 single precision float must be 4 bytes");
    static constexpr char kAlphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    const std::size_t byte_count = values.size() * 4U;
    if (byte_count == 0) { return {}; }

    std::vector<std::uint8_t> bytes(byte_count);
    for (std::size_t i = 0; i < values.size(); ++i) {
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(values[i]);
        bytes[i * 4U + 0U]       = static_cast<std::uint8_t>(bits & 0xFFU);
        bytes[i * 4U + 1U]       = static_cast<std::uint8_t>((bits >> 8U) & 0xFFU);
        bytes[i * 4U + 2U]       = static_cast<std::uint8_t>((bits >> 16U) & 0xFFU);
        bytes[i * 4U + 3U]       = static_cast<std::uint8_t>((bits >> 24U) & 0xFFU);
    }

    std::string out;
    out.reserve(((byte_count + 2U) / 3U) * 4U);
    std::size_t i = 0;
    while (i + 3U <= byte_count) {
        const std::uint32_t triple = (static_cast<std::uint32_t>(bytes[i]) << 16U) |
                                     (static_cast<std::uint32_t>(bytes[i + 1U]) << 8U) |
                                     static_cast<std::uint32_t>(bytes[i + 2U]);
        out.push_back(kAlphabet[(triple >> 18U) & 0x3FU]);
        out.push_back(kAlphabet[(triple >> 12U) & 0x3FU]);
        out.push_back(kAlphabet[(triple >> 6U) & 0x3FU]);
        out.push_back(kAlphabet[triple & 0x3FU]);
        i += 3U;
    }
    const std::size_t rem = byte_count - i;
    if (rem == 1U) {
        const std::uint32_t triple = static_cast<std::uint32_t>(bytes[i]) << 16U;
        out.push_back(kAlphabet[(triple >> 18U) & 0x3FU]);
        out.push_back(kAlphabet[(triple >> 12U) & 0x3FU]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2U) {
        const std::uint32_t triple = (static_cast<std::uint32_t>(bytes[i]) << 16U) |
                                     (static_cast<std::uint32_t>(bytes[i + 1U]) << 8U);
        out.push_back(kAlphabet[(triple >> 18U) & 0x3FU]);
        out.push_back(kAlphabet[(triple >> 12U) & 0x3FU]);
        out.push_back(kAlphabet[(triple >> 6U) & 0x3FU]);
        out.push_back('=');
    }
    return out;
}

OpenAIEmbeddingRequest parse_openai_embedding_request(const RequestJson& body,
                                                      const EmbeddingValidationLimits& limits) {
    if (!body.is_object()) { embed_bad_request("request body must be a JSON object"); }

    OpenAIEmbeddingRequest out;
    out.engine_request.truncate  = false;
    out.engine_request.normalize = true;

    if (body.contains("model") && !body.at("model").is_null()) {
        if (!body.at("model").is_string() ||
            body.at("model").get_ref<const std::string&>().empty()) {
            embed_bad_request("model must be a nonempty string", "model");
        }
        out.model = body.at("model").get<std::string>();
    }

    if (body.contains("user") && !body.at("user").is_null() && !body.at("user").is_string()) {
        embed_bad_request("user must be a string", "user");
    }

    if (body.contains("encoding_format") && !body.at("encoding_format").is_null()) {
        if (!body.at("encoding_format").is_string()) {
            embed_bad_request("encoding_format must be 'float' or 'base64'", "encoding_format");
        }
        const std::string& fmt = body.at("encoding_format").get_ref<const std::string&>();
        if (fmt == "float") {
            out.encoding_format = EmbeddingEncodingFormat::Float;
        } else if (fmt == "base64") {
            out.encoding_format = EmbeddingEncodingFormat::Base64;
        } else {
            embed_bad_request("encoding_format must be 'float' or 'base64'", "encoding_format");
        }
    }

    out.engine_request.dimensions = parse_dimensions(body, limits);

    MultimodalDefaults defaults;
    defaults.max_soft_tokens =
        parse_optional_u32_range(body, "max_soft_tokens", 70, 1120, "max_soft_tokens");
    defaults.video_fps        = parse_optional_positive_double(body, "fps", "fps");
    defaults.video_max_frames = parse_optional_u32_range(body, "max_frames", 1, 256, "max_frames");

    const bool has_input    = body.contains("input") && !body.at("input").is_null();
    const bool has_messages = body.contains("messages") && !body.at("messages").is_null();
    if (has_input && has_messages) {
        embed_bad_request("specify either 'input' or 'messages', not both", "input");
    }
    if (!has_input && !has_messages) {
        embed_bad_request("input is required", "input");
    }

    if (has_messages) {
        parse_messages_field(body.at("messages"), defaults, out.engine_request.inputs,
                             out.media_sources);
        return out;
    }

    const RequestJson& input = body.at("input");
    if (input.is_string()) {
        out.engine_request.inputs.emplace_back(input.get<std::string>());
    } else if (input.is_object()) {
        // Sentence-Transformers dict: {"text": ..., "image": ..., "video": ...}
        append_st_dict_input(input, 0, "input", defaults, out.engine_request.inputs,
                             out.media_sources);
    } else if (input.is_array()) {
        if (input.empty()) {
            embed_bad_request("input array must not be empty", "input");
        }
        const RequestJson& first = input.front();
        if (first.is_number_integer()) {
            out.engine_request.inputs.emplace_back(parse_token_array(input, "input"));
        } else if (first.is_object() && is_content_part_object(first)) {
            // Single vLLM/OpenAI multimodal content-parts array: [{"type":"text",...}, ...]
            ninfer::MultimodalEmbeddingInput mm;
            mm.max_soft_tokens  = defaults.max_soft_tokens;
            mm.video_fps        = defaults.video_fps;
            mm.video_max_frames = defaults.video_max_frames;
            append_content_parts_array(input, 0, "input", mm, out.media_sources);
            out.engine_request.inputs.emplace_back(std::move(mm));
        } else if (first.is_array() && !first.empty() && first.front().is_number_integer()) {
            // Batch of pre-tokenized token-ID arrays: [[1, 2], [3, 4]]
            out.engine_request.inputs.reserve(input.size());
            for (std::size_t idx = 0; idx < input.size(); ++idx) {
                const RequestJson& sub = input[idx];
                if (!sub.is_array()) {
                    embed_bad_request("input array of token arrays cannot mix element types",
                                      "input[" + std::to_string(idx) + "]");
                }
                out.engine_request.inputs.emplace_back(
                    parse_token_array(sub, "input[" + std::to_string(idx) + "]"));
            }
        } else if (first.is_string() || first.is_object() || first.is_array()) {
            // Batch of strings, Sentence-Transformers dicts, and/or content-parts arrays.
            out.engine_request.inputs.reserve(input.size());
            for (std::size_t idx = 0; idx < input.size(); ++idx) {
                const RequestJson& elem = input[idx];
                const std::string elem_param = "input[" + std::to_string(idx) + "]";
                if (elem.is_string()) {
                    out.engine_request.inputs.emplace_back(elem.get<std::string>());
                } else if (elem.is_object()) {
                    if (is_content_part_object(elem)) {
                        embed_bad_request(
                            "batch input cannot mix bare content parts with batch items", "input");
                    }
                    append_st_dict_input(elem, idx, elem_param, defaults, out.engine_request.inputs,
                                         out.media_sources);
                } else if (elem.is_array()) {
                    if (elem.empty() || !is_content_part_object(elem.front())) {
                        embed_bad_request(
                            "nested array in multimodal batch must be a non-empty content-parts array",
                            "input");
                    }
                    ninfer::MultimodalEmbeddingInput mm;
                    mm.max_soft_tokens  = defaults.max_soft_tokens;
                    mm.video_fps        = defaults.video_fps;
                    mm.video_max_frames = defaults.video_max_frames;
                    append_content_parts_array(elem, idx, elem_param, mm, out.media_sources);
                    out.engine_request.inputs.emplace_back(std::move(mm));
                } else {
                    embed_bad_request("input array contains unsupported element type", "input");
                }
            }
        } else {
            embed_bad_request(
                "input must be a string, array of strings, token ID array(s), multimodal content parts, or multimodal object(s)",
                "input");
        }
    } else {
        embed_bad_request(
            "input must be a string, array of strings, token ID array(s), multimodal content parts, or multimodal object(s)",
            "input");
    }

    return out;
}

std::string make_openai_embedding_response(const std::string& model,
                                           const ninfer::EmbeddingResult& result,
                                           EmbeddingEncodingFormat encoding_format) {
    if (result.dimensions == 0) {
        throw std::invalid_argument("embedding result dimensions must be positive");
    }
    if (result.embeddings.size() % result.dimensions != 0) {
        throw std::invalid_argument("embedding buffer size is not divisible by dimensions");
    }
    const std::size_t count = result.embeddings.size() / result.dimensions;
    Json data               = Json::array();
    for (std::size_t i = 0; i < count; ++i) {
        const std::span<const float> row(result.embeddings.data() + i * result.dimensions,
                                         result.dimensions);
        Json embedding_field;
        if (encoding_format == EmbeddingEncodingFormat::Base64) {
            embedding_field = encode_f32_le_base64(row);
        } else {
            embedding_field = Json::array();
            for (const float v : row) { embedding_field.push_back(v); }
        }
        data.push_back(Json{{"object", "embedding"},
                            {"index", i},
                            {"embedding", std::move(embedding_field)}});
    }
    const Json payload = {
        {"object", "list"},
        {"data", std::move(data)},
        {"model", model},
        {"usage",
         {{"prompt_tokens", result.total_tokens}, {"total_tokens", result.total_tokens}}},
    };
    return payload.dump();
}

} // namespace ninfer::serve
