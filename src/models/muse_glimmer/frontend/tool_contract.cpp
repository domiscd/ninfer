#include "models/muse_glimmer/frontend/tool_contract.h"

#include "text/schema_composition.h"

#include <algorithm>
#include <limits>
#include <cctype>
#include <utility>

namespace ninfer::models::muse_glimmer {

bool valid_tool_name(std::string_view name, std::size_t maximum) {
    if (name.empty() || name.size() > maximum || name == "self" || name == "commentary" ||
        name == "user")
        return false;
    for (const unsigned char c : name) {
        if (c < 0x20U || c == 0x7fU || c == '<' || c == '>' || c == '|' || std::isspace(c) != 0) {
            return false;
        }
    }
    return true;
}

std::shared_ptr<const ToolCallOutputContract>
build_tool_call_output_contract(std::span<const std::string> tool_jsons) {
    if (tool_jsons.empty()) return nullptr;
    auto contract = std::make_shared<ToolCallOutputContract>();
    using Json    = nlohmann::ordered_json;
    using Type    = text::SchemaType;
    for (auto& declaration : models::frontend::parse_tool_declarations(tool_jsons)) {
        ToolCallOutputContract::Tool tool{std::move(declaration), {}};
        const auto path = "/" + std::to_string(tool.declaration_index);
        if (!valid_tool_name(tool.name, std::numeric_limits<std::size_t>::max()))
            throw RequestError(RequestErrorKind::InvalidToolConstraint,
                               "invalid or reserved Muse Glimmer recipient: " + tool.name,
                               path + "/name", RequestErrorSource::Tools);
        const auto fail = [&](std::string message) {
            throw RequestError(RequestErrorKind::InvalidToolConstraint,
                               "tool '" + tool.name + "': " + message, path + "/parameters",
                               RequestErrorSource::Tools);
        };
        try {
            const auto document = Json::parse(
                tool.strict ? text::prepare_json_schema(tool.schema_json) : tool.schema_json);
            const auto& root = tool.strict ? text::resolve_schema(document, document) : document;
            if (tool.strict &&
                (!root.is_object() || !root.contains("type") || root.at("type") != "object" ||
                 !root.contains("additionalProperties") ||
                 root.at("additionalProperties") != false || root.contains("anyOf") ||
                 root.contains("oneOf") || root.contains("const") || root.contains("enum")))
                fail("strict ATEM parameters require one closed object schema");
            if (root.contains("properties") && root.at("properties").is_object()) {
                for (const auto& [name, property] : root.at("properties").items()) {
                    if (name.empty() || name.find_first_of("\r\n") != name.npos ||
                        name.find("<|") != name.npos || name.find("<image>") != name.npos ||
                        name.find("<video>") != name.npos)
                        fail("parameter name cannot be represented in ATEM");
                    text::SchemaTypes types{};
                    if (tool.strict)
                        types.bits = text::schema_type_domain(property, document);
                    else if (!text::read_schema_types(property, document, types))
                        continue;
                    const bool raw = (types.bits & static_cast<std::uint8_t>(Type::String)) != 0;
                    if (tool.strict && raw && types.bits != static_cast<std::uint8_t>(Type::String))
                        fail("parameter '" + name + "' mixes raw string and JSON value types");
                    const bool nullable = (types.bits & static_cast<std::uint8_t>(Type::Null)) != 0;
                    tool.parameters.push_back({name, raw, nullable});
                }
            }
        } catch (const RequestError& e) {
            if (e.source() == RequestErrorSource::Tools) throw;
            throw RequestError(e.kind(), "tool '" + tool.name + "': " + e.what(),
                               path + "/parameters" + e.pointer(), RequestErrorSource::Tools);
        } catch (const Json::exception& e) { fail(e.what()); }
        contract->tools.push_back(std::move(tool));
    }
    return contract;
}

std::shared_ptr<const ToolCallOutputContract>
select_tool_call_contract(const std::shared_ptr<const ToolCallOutputContract>& declarations,
                          const ToolChoice& choice) {
    if (!declarations || declarations->tools.empty()) {
        if (choice.mode == ToolChoiceMode::Required || choice.allowed_names) {
            throw RequestError(RequestErrorKind::InvalidToolConstraint,
                               "tool choice requires declared tools", {},
                               RequestErrorSource::Tools);
        }
        return nullptr;
    }
    const auto selection =
        models::frontend::select_tools<ToolCallOutputContract::Tool>(declarations->tools, choice);
    auto result         = std::make_shared<ToolCallOutputContract>();
    result->required    = selection.required;
    result->parallel    = selection.parallel;
    result->constrained = selection.constrained;
    result->tools.reserve(selection.indices.size());
    for (const std::size_t index : selection.indices) {
        result->tools.push_back(declarations->tools[index]);
    }
    return result;
}

} // namespace ninfer::models::muse_glimmer
