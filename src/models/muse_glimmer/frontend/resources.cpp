#include "models/muse_glimmer/frontend/resources.h"

#include "artifact/binder.h"
#include "artifact/schema.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ninfer::models::muse_glimmer {

std::uint32_t FrontendResources::control_token_limit() const {
    return static_cast<std::uint32_t>(std::max({
        text.control_tokens ? text.control_tokens->size() : std::size_t{0},
        control_to_text ? control_to_text->size() : std::size_t{0},
        control_to_header ? control_to_header->size() : std::size_t{0},
    }));
}

namespace {

TokenId require_single_token(const text::Tokenizer& tokenizer, std::string_view piece) {
    const auto ids = tokenizer.encode(piece);
    if (ids.size() != 1 || tokenizer.decode(ids) != piece) {
        throw artifact::ArtifactError("MuseGlimmer tokenizer must expose single framing token: " +
                                      std::string(piece));
    }
    return ids.front();
}

void reject_stop_collision(const std::vector<TokenId>& stops,
                           const std::vector<TokenId>& control_tokens) {
    for (const TokenId id : control_tokens) {
        if (std::find(stops.begin(), stops.end(), id) != stops.end()) {
            throw artifact::ArtifactError("MuseGlimmer thinking control contains a terminal token");
        }
    }
}

} // namespace

void parse_resources(FrontendResources& resources, std::uint32_t embedding_rows) {
    models::frontend::parse_text_resources(resources.text, embedding_rows);
    const auto& tokenizer = *resources.text.tokenizer;

    resources.processor =
        resources.processor_config_json.empty()
            ? std::nullopt
            : std::optional(parse_processor_config(resources.processor_config_json));

    resources.framing = {
        require_single_token(tokenizer, kStart), require_single_token(tokenizer, kMessage),
        require_single_token(tokenizer, kEndMessage), require_single_token(tokenizer, kEndTurn)};
    if (std::ranges::find(resources.text.stop_token_ids, resources.framing.end_turn) ==
        resources.text.stop_token_ids.end())
        throw artifact::ArtifactError("Muse Glimmer requires end of turn in generation stops");
    const auto control = [&](std::string_view value) {
        return std::make_shared<const std::vector<TokenId>>(tokenizer.encode(value));
    };
    auto to_text   = control("<|eom|><|start|>assistant to=user<|message|>");
    auto to_header = control("<|eom|><|start|>assistant");
    reject_stop_collision(resources.text.stop_token_ids, *to_text);
    reject_stop_collision(resources.text.stop_token_ids, *to_header);
    resources.control_to_text     = to_text;
    resources.control_to_header   = to_header;
    resources.text.control_tokens = std::move(to_text);

    const auto generation =
        artifact::parse_json(resources.text.generation_config_json, "generation_config.json");
    SamplingPreset sampling;
    try {
        sampling.temperature = generation.value("temperature", 1.0F);
        sampling.top_p       = generation.value("top_p", sampling.top_p);
        if (const auto top_k = generation.find("top_k"); top_k != generation.end()) {
            if (!top_k->is_number_integer() || *top_k < std::numeric_limits<std::int32_t>::min() ||
                *top_k > std::numeric_limits<std::int32_t>::max())
                throw artifact::ArtifactError("generation_config.json top_k must fit int32");
            // Match the serving contract for wide top-k requests. Muse's official
            // preset asks for 64 candidates. The public sampler supports 20.
            sampling.top_k = std::min<std::int32_t>(20, top_k->get<std::int32_t>());
        }
        sampling.min_p            = generation.value("min_p", sampling.min_p);
        sampling.presence_penalty = generation.value("presence_penalty", sampling.presence_penalty);
        sampling.frequency_penalty =
            generation.value("frequency_penalty", sampling.frequency_penalty);
        if (!generation.value("do_sample", true)) sampling.temperature = 0.0F;
    } catch (const nlohmann::json::exception& error) {
        throw artifact::ArtifactError(std::string("invalid generation defaults: ") + error.what());
    }
    for (const float value : {sampling.temperature, sampling.top_p, sampling.min_p,
                              sampling.presence_penalty, sampling.frequency_penalty}) {
        if (!std::isfinite(value))
            throw artifact::ArtifactError("generation defaults must fit finite float values");
    }
    resources.sampling = sampling;
}

FrontendResources bind_resources(artifact::Binder& binder, std::uint32_t embedding_rows,
                                 bool vision) {
    const auto bytes = [&](std::string_view component, std::string_view role) {
        const auto data = binder.resource_bytes(binder.resource(component, role));
        return std::string_view(reinterpret_cast<const char*>(data.data()), data.size());
    };
    FrontendResources resources;
    resources.text.tokenizer_json         = bytes("text", "tokenizer.json");
    resources.text.tokenizer_config_json  = bytes("text", "tokenizer_config.json");
    resources.text.chat_template_jinja    = bytes("text", "chat_template.jinja");
    resources.text.generation_config_json = bytes("text", "generation_config.json");
    if (vision) resources.processor_config_json = bytes("vision", "processor_config.json");
    parse_resources(resources, embedding_rows);
    return resources;
}

} // namespace ninfer::models::muse_glimmer
