#include "models/muse_glimmer/frontend/tool_grammar.h"

#include "grammar_builder.h"
#include "json_schema_converter.h"
#include "json_schema_converter_ext.h"
#include "json_string_grammar.h"
#include "grammar_functor.h"
#include "text/json_schema.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::muse_glimmer {
namespace {
using Json = nlohmann::ordered_json;

xgrammar::Grammar strict_arguments(const models::frontend::ToolDeclaration& tool) {
    try {
        const std::string source = text::prepare_json_schema(tool.schema_json);
        return xgrammar::JSONSchemaToGrammar(
            source, false, std::nullopt, std::pair<std::string, std::string>{", ", ": "}, false,
            std::nullopt, false, xgrammar::JSONFormat::kAtemXML, {});
    } catch (const RequestError& error) {
        throw RequestError(error.kind(), "tool '" + tool.name + "': " + error.what(),
                           "/" + std::to_string(tool.declaration_index) + "/parameters" +
                               error.pointer(),
                           RequestErrorSource::Tools);
    } catch (const xgrammar::JSONSchemaCompileError& error) {
        const auto kind = error.kind == xgrammar::SchemaErrorType::kUnsupportedSchema
                              ? RequestErrorKind::UnsupportedJsonSchema
                          : error.kind == xgrammar::SchemaErrorType::kUnsatisfiableSchema
                              ? RequestErrorKind::UnsatisfiableJsonSchema
                              : RequestErrorKind::InvalidJsonSchema;
        throw RequestError(kind, "tool '" + tool.name + "': " + error.what(),
                           "/" + std::to_string(tool.declaration_index) + "/parameters" +
                               error.pointer,
                           RequestErrorSource::Tools);
    } catch (const xgrammar::LogFatalError& error) {
        throw RequestError(RequestErrorKind::InvalidToolConstraint,
                           "tool '" + tool.name + "': " + error.what(),
                           "/" + std::to_string(tool.declaration_index) + "/parameters",
                           RequestErrorSource::Tools);
    }
}

xgrammar::Grammar build_grammar(const text::GrammarCompiler& compiler, const FramingTokens& framing,
                                InitialBlock initial_block,
                                const std::optional<OutputConstraint>& body,
                                const std::shared_ptr<const ToolCallOutputContract>& tools,
                                bool allow_thinking, bool thinking_budget_active) {
    xgrammar::GrammarBuilder builder;
    const auto token    = [&](TokenId id) { return builder.AddTokenSet({id}); };
    const auto literal  = [&](const std::string& s) { return builder.AddByteString(s); };
    const auto seq      = [&](std::vector<int32_t> e) { return builder.AddSequence(e); };
    const int free_text = builder.AddRuleWithHint(
        "free_text", builder.AddRepeatFromExpr(
                         "free_token",
                         builder.AddExcludeTokenSet({framing.start, framing.message,
                                                     framing.end_message, framing.end_turn}),
                         0, -1));
    const auto next = [&] {
        return seq({token(framing.end_message), token(framing.start), literal("assistant")});
    };
    const auto answer = [&]() -> int32_t {
        if (!body) return builder.AddRuleRef(free_text);
        const auto rule =
            xgrammar::SubGrammarAdder::Apply(&builder, compiler.build_constraint(*body));
        return builder.AddRuleRef(rule);
    };
    const bool direct = initial_block == InitialBlock::Text;
    std::vector<int32_t> choices;
    if (!tools || !tools->required || body) {
        choices.push_back(direct ? answer()
                                 : seq({literal(" to=user"), token(framing.message), answer()}));
    }
    if (tools && !tools->tools.empty() && !direct) {
        std::vector<int32_t> calls;
        for (const auto& tool : tools->tools) {
            int32_t parameters;
            if (tool.strict) {
                parameters = builder.AddRuleRef(
                    xgrammar::SubGrammarAdder::Apply(&builder, strict_arguments(tool)));
            } else {
                const auto raw = xgrammar::SubGrammarAdder::Apply(
                    &builder, xgrammar::StringConstraints({}, 0, -1, {"</atem:parameter>"}, false));
                const auto key = xgrammar::SubGrammarAdder::Apply(
                    &builder,
                    xgrammar::StringConstraints({}, 1, -1, {"\"", "<", ">", "\n", "\r"}, false));
                const auto arg =
                    seq({literal("<atem:parameter name=\""), builder.AddRuleRef(key),
                         literal("\">"), builder.AddRuleRef(raw), literal("</atem:parameter>\n")});
                parameters = builder.AddRepeatFromExpr("parameter", arg, 0, -1);
            }
            calls.push_back(
                seq({literal(" to=" + tool.name), token(framing.message),
                     literal("<atem:function_calls>\n<atem:invoke name=\"" +
                             xgrammar::converter_ext::EscapeAtemAttribute(tool.name) + "\">\n"),
                     parameters, literal("</atem:invoke>\n</atem:function_calls>")}));
        }
        const auto call = builder.AddRuleWithHint("tool", builder.AddChoices(calls));
        auto call_expr  = builder.AddRuleRef(call);
        if (tools->parallel)
            call_expr =
                seq({call_expr, builder.AddRepeatFromExpr(
                                    "parallel", seq({next(), builder.AddRuleRef(call)}), 0, -1)});
        choices.push_back(call_expr);
    }
    if (choices.empty())
        throw RequestError(RequestErrorKind::InvalidToolConstraint,
                           "tool choice requires a new Muse Glimmer assistant turn");
    auto root_expr = builder.AddChoices(choices);
    if (!direct && allow_thinking) {
        const auto think = seq(
            {literal(" to=self"), token(framing.message), builder.AddRuleRef(free_text), next()});
        root_expr =
            seq({builder.AddRepeatFromExpr("reasoning", think, 0, thinking_budget_active ? 1 : -1),
                 root_expr});
    }
    return xgrammar::GrammarNormalizer::Apply(
        builder.Get(builder.AddRuleWithHint("root", root_expr)));
}

} // namespace

std::unique_ptr<text::GrammarSession>
compile_muse_grammar(text::GrammarCompiler& compiler, const FramingTokens& framing,
                     InitialBlock initial_block, std::string_view continuation,
                     const std::optional<OutputConstraint>& body,
                     const std::shared_ptr<const ToolCallOutputContract>& tools,
                     bool allow_thinking, bool thinking_budget_active) {
    Json identity{
        {"muse_glimmer_grammar", 1},
        {"initial_block", static_cast<int>(initial_block)},
        {"framing", {framing.start, framing.message, framing.end_message, framing.end_turn}},
        {"allow_thinking", allow_thinking},
        {"budget", thinking_budget_active},
    };
    if (body) {
        if (body->kind == OutputConstraintKind::Choice) {
            auto choices = body->choices;
            std::sort(choices.begin(), choices.end());
            choices.erase(std::unique(choices.begin(), choices.end()), choices.end());
            identity["body"] = {{"kind", static_cast<int>(body->kind)},
                                {"choices", std::move(choices)}};
        } else {
            identity["body"] = {{"kind", static_cast<int>(body->kind)}, {"source", body->source}};
        }
    }
    if (tools) {
        Json tool_list = Json::array();
        for (const auto& tool : tools->tools) {
            Json entry{{"name", tool.name}, {"strict", tool.strict}};
            if (tool.strict) {
                entry["schema"]       = Json::parse(tool.schema_json);
                entry["source_index"] = tool.declaration_index;
            }
            tool_list.push_back(std::move(entry));
        }
        identity["tools"] = {{"list", std::move(tool_list)},
                             {"required", tools->required},
                             {"parallel", tools->parallel}};
    }

    // Only text continuation against an active body constraint needs AcceptString prefixing.
    const std::string_view grammar_continuation =
        (initial_block == InitialBlock::Text && body) ? continuation : std::string_view{};

    try {
        return compiler.compile_model(
            identity.dump(),
            [&] {
                return build_grammar(compiler, framing, initial_block, body, tools, allow_thinking,
                                     thinking_budget_active);
            },
            /*reasoning_close=*/{}, grammar_continuation);
    } catch (const RequestError&) { throw; } catch (const xgrammar::LogFatalError& error) {
        const auto kind = body ? text::constraint_error_kind(body->kind)
                               : RequestErrorKind::InvalidToolConstraint;
        throw RequestError(kind, error.what());
    } catch (const std::invalid_argument& error) {
        const auto kind = body ? text::constraint_error_kind(body->kind)
                               : RequestErrorKind::InvalidToolConstraint;
        throw RequestError(kind, error.what());
    }
}

} // namespace ninfer::models::muse_glimmer
