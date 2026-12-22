#include "models/muse_glimmer/frontend/block_decoder.h"
#include "models/muse_glimmer/frontend/chat_template.h"
#include "models/muse_glimmer/frontend/processor.h"
#include "models/muse_glimmer/vision/control.h"
#include "models/muse_glimmer/frontend/tool_contract.h"

#include <nlohmann/json.hpp>

#include <array>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace ninfer;
using namespace ninfer::models::muse_glimmer;
namespace common = ninfer::models::frontend;

constexpr FramingTokens framing{200022, 200023, 200007, 200008};

void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

auto tools() {
    const std::array<std::string, 1> json{
        R"({"type":"function","function":{"name":"lookup","parameters":{"type":"object","$defs":{"label":{"type":"string"}},"properties":{"str":{"type":"string"},"id&code":{"$ref":"#/$defs/label"},"n":{"type":"number"},"data":{"type":"array"}}}}})"};
    return build_tool_call_output_contract(json);
}

void recipient_preview() {
    MessageDecoder decoder(framing, InitialBlock::MessageHeader, tools(), 64, false, true);
    decoder.begin_preview();
    (void)decoder.preview_token(5, " to=self", false, false);
    check(decoder.preview_token(framing.message, kMessage, true, false).in_reasoning_after,
          "self header did not enter reasoning");
    auto think = decoder.preview_token(10, "thinking", false, false);
    check(think.count_reasoning_token && think.events.size() == 1 &&
              std::get<OutputDelta>(think.events[0]).channel == OutputChannel::Reasoning,
          "reasoning delta was exposed as text");
    decoder.commit_preview();

    decoder.begin_preview();
    (void)decoder.preview_token(framing.end_message, kEndMessage, true, false);
    (void)decoder.preview_token(framing.start, kStart, true, false);
    (void)decoder.preview_token(12, "assistant to=lookup", false, false);
    auto tool = decoder.preview_token(framing.message, kMessage, true, false);
    check(std::get<ToolCallStart>(tool.events.at(0)).name == "lookup", "wrong tool start");
    decoder.discard_preview();
    check(decoder.in_reasoning() && !decoder.diagnostics().marker_seen, "preview leaked state");

    decoder.begin_preview();
    (void)decoder.preview_token(framing.end_message, kEndMessage, true, true);
    (void)decoder.preview_token(framing.start, kStart, true, true);
    (void)decoder.preview_token(13, "assistant to=user", false, true);
    (void)decoder.preview_token(framing.message, kMessage, true, true);
    check(decoder.preview_token(14, "\xe2", false, false).events.empty(), "split UTF-8 leaked");
    decoder.commit_preview();
    decoder.begin_preview();
    auto result      = decoder.preview_token(15, "\x82\xac", false, false);
    const auto& text = std::get<OutputDelta>(result.events.at(0));
    check(text.channel == OutputChannel::Content && text.text == "\xe2\x82\xac",
          "UTF-8 across previews did not reassemble");
    (void)decoder.preview_token(framing.end_turn, kEndTurn, true, false);
    (void)decoder.preview_finish(FinishReason::StopToken);
    decoder.commit_preview();
    check(!decoder.in_reasoning() && decoder.take_tool_calls().empty() && !decoder.error(),
          "rejected tool call was published");
}

void tool_call(bool malformed) {
    MessageDecoder decoder(framing, InitialBlock::MessageHeader, tools(), 64, false, true);
    decoder.begin_preview();
    (void)decoder.preview_token(1, " to=lookup", false, false);
    (void)decoder.preview_token(framing.message, kMessage, true, false);
    std::string body = R"(<atem:function_calls>
<atem:invoke name="lookup">
<atem:parameter name="str"> 123
  </atem:parameter>
<atem:parameter name="id&amp;code">123</atem:parameter>
<atem:parameter name="n">123</atem:parameter>
<atem:parameter name="data">[true,null,3]</atem:parameter>
</atem:invoke>
</atem:function_calls>)";
    if (malformed) body.replace(body.find("lookup"), 6, "other");
    for (char c : body)
        check(decoder.preview_token(10, {&c, 1}, false, false).events.empty(),
              "tool markup leaked into text stream");
    auto end = decoder.preview_token(framing.end_turn, kEndTurn, true, false);
    decoder.commit_preview();
    auto calls = decoder.take_tool_calls();
    check(calls.size() == 1 && decoder.error().has_value() == malformed,
          "invalid invoke name was accepted or valid name rejected");
    if (malformed) {
        check(calls[0].status == ToolCallStatus::Incomplete, "malformed call was completed");
        return;
    }
    const auto args = nlohmann::json::parse(calls[0].arguments_json);
    check(args == nlohmann::json::parse(
                      R"({"str":" 123\n  ","id&code":"123","n":123,"data":[true,null,3]})"),
          "typed ATEM parameters were not preserved");
    check(end.events.size() == 2 &&
              std::get<ToolCallEnd>(end.events.back()).status == ToolCallStatus::Complete &&
              decoder.diagnostics().structured_call_count == 1,
          "call did not close once");
}

void vision_window() {
    constexpr int width = 34, height = 4, patches = width * height;
    vision::ExecutionInput input{};
    auto& cfg               = input.config;
    cfg.native_patch_size   = 14;
    cfg.merge_size          = 2;
    cfg.temporal_patch_size = 2;
    cfg.posemb_grid_size    = 32;
    auto& item              = input.items.emplace_back();
    item.modality           = common::Modality::Video;
    item.grid               = {2, height, width};
    item.patch_count        = 2 * patches;
    item.token_spans        = {{5, patches / 4}, {55, patches / 4}};
    auto payload            = std::make_shared<common::PreparedMediaPayload>();
    payload->patch_elements = item.patch_count * cfg.patch_width();
    payload->patches        = std::make_unique<std::uint16_t[]>(payload->patch_elements);
    for (int i = 0; i < 2 * patches; ++i)
        payload->patches[i * cfg.patch_width()] = static_cast<std::uint16_t>(i);
    input.payloads.push_back(payload);
    models::vision::WindowPlan plan;
    plan.units       = vision::units(input.items, cfg);
    plan.placements  = {{0, 0, 0}, {1, 0, patches / 4}};
    plan.features    = patches / 2;
    const auto batch = vision::prepare_batch(input, plan);
    check(batch.cu_seqlens == std::vector<int>{0, patches, 2 * patches} &&
              batch.window_seqlens == std::vector<int>{0, 128, patches, patches + 128, 2 * patches},
          "mixed-size windows crossed a temporal boundary");
    std::vector<int> packed;
    for (const auto row : batch.patches)
        for (std::size_t offset = 0; offset < row.size(); offset += cfg.patch_width())
            packed.push_back(row[offset]);
    for (int frame = 0; frame < 2; ++frame)
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                const int cell  = (frame * height / 2 + y / 2) * width / 2 + x / 2;
                const int index = batch.pool_rows.at(cell * 4 + 2 * (y % 2) + x % 2);
                check(packed.at(index) == frame * patches + y * width + x &&
                          batch.positions.at(2 * index) == x + 1 &&
                          batch.positions.at(2 * index + 1) == y + 1,
                      "window layout failed to reconstruct raster coordinates");
            }
}

void media_expansion() {
    RenderedChat chat;
    chat.output.text = "x<|patch|>y<|video|>z";
    chat.media       = {{0, 0, MediaKind::Image, {1, 10}}, {0, 1, MediaKind::Video, {11, 20}}};
    PromptBoundaries boundaries;
    boundaries.semantic = {1, 10, 11, 20, 21};
    std::array<common::VisionItem, 2> items{};
    items[0].grid       = {1, 2, 4};
    items[1].modality   = common::Modality::Video;
    items[1].grid       = {2, 2, 2};
    items[1].timestamps = {0.25, 2.0};
    auto pads           = expand_media(chat, boundaries, items, 2, kDefaultImagePadToken);
    const auto& text    = chat.output.text;
    check(text == "x<|image_start|><|patch|><|patch|><|image_end|>y<|vid_start|>Time: 0.2s"
                  "<|video|><|vid_frame_separator|>Time: 2.0s<|video|><|vid_end|>z",
          "incorrect image or temporal-pair framing");
    check(pads.at(0).size() == 1 && pads.at(1).size() == 2, "wrong number of feature spans");
    for (const auto& span : pads.at(1))
        check(text.substr(span.begin, span.end - span.begin) == kVideoToken,
              "video feature span includes framing");
    check(boundaries.semantic.at(1) == text.find('y') && boundaries.semantic.back() == text.size(),
          "media expansion disturbed boundaries");
}

void thinking_disabled_and_boundaries() {
    constexpr std::string_view kSnippet = R"({%- set tools = tools | default(none) -%}
{%- set add_generation_prompt = add_generation_prompt | default(false) -%}
{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}
{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}
{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}
    {{- raise_exception('Unsupported reasoning_effort: ' ~ reasoning_effort) -}}
{%- endif -%}
{%- macro render_valid_recipients(tools) -%}
    {%- set rns = namespace(recipients=[]) -%}
    {{- 'Use the appropriate recipient for each message:\n\n' -}}
    {%- set rns.recipients = rns.recipients + ['"self"'] -%}
    {{- '- "self": private reasoning and tool planning.\n' -}}
    {%- if tools -%}
        {%- set rt = namespace(first=none, names=[]) -%}
        {%- for tool in tools -%}
            {%- set rt.first = (tool.function if tool.function is defined else tool).name -%}
            {%- set rt.names = rt.names + ['[func_name] (e.g., ' ~ rt.first ~ ')'] -%}
        {%- endfor -%}
        {%- for name in rt.names | unique(case_sensitive=true) | sort(case_sensitive=true) -%}
            {%- set rns.recipients = rns.recipients + ['"' ~ name ~ '"'] -%}
        {%- endfor -%}
    {%- endif -%}
    {%- set rns.recipients = rns.recipients + ['"user"'] -%}
    {{- '\n# Valid recipients: ' ~ rns.recipients | join(', ') ~ '.' -}}
{%- endmacro -%}
{{- bos_token -}}
{%- set ns = namespace(instructions=none, rest=messages) -%}
{%- if messages and messages[0]['role'] in ['system', 'developer'] -%}
    {%- set ns.instructions = messages[0]['content'] -%}
    {%- set ns.rest = messages[1:] -%}
{%- endif -%}
{%- set sys = namespace(parts=['Base header']) -%}
{%- if ns.instructions -%}{%- set sys.parts = sys.parts + [ns.instructions] -%}{%- endif -%}
{%- set sys.parts = sys.parts + ['Reasoning strength: ' ~ reasoning_effort_map[reasoning_effort] ~ '.'] -%}
{%- set sys.parts = sys.parts + [render_valid_recipients(tools) | trim] -%}
{{- '<|start|>system<|message|>' ~ sys.parts | join('\n\n') ~ '<|eot|>' -}}
{%- for message in ns.rest -%}
    {{- '<|start|>' ~ message['role'] ~ '<|message|>' ~ message['content'] ~ '<|eot|>' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|start|>assistant' -}}
{%- endif -%})";

    common::TextResources resources;
    resources.tokenizer_config_json = R"({"bos_token":"<|bos|>"})";
    resources.chat_template_jinja   = kSnippet;
    CompiledChatTemplate chat(load_template(resources, {}), std::string(kDefaultImagePadToken));

    const std::array<ChatMessage, 1> user_msg{
        {{.role = ChatRole::User, .parts = {{.text = "Hello"}}}}};
    const std::array<ChatMessage, 2> sys_user_msg{
        {{.role = ChatRole::System, .parts = {{.text = "Be concise."}}},
        {.role = ChatRole::User, .parts = {{.text = "Hello"}}}}};

    // 1. Default (thinking enabled): Reasoning strength: 512., "self" listed, MessageHeader.
    {
        PromptOptions opts;
        PromptBoundaries bounds;
        const auto rendered = chat.render(user_msg, opts, {}, bounds);
        check(rendered.thinking_enabled && rendered.initial_block == InitialBlock::MessageHeader,
              "default render changed thinking mode");
        check(rendered.output.text.find("Reasoning strength: 512.") != std::string::npos &&
                  rendered.output.text.find("\"self\"") != std::string::npos,
              "default render lost Reasoning strength: 512 or self recipient");
        check(rendered.output.text.ends_with("<|start|>assistant"),
              "default render did not end at assistant header");
        check(bounds.structural.empty() && !bounds.rewrite.has_value(),
              "bare user prompt emitted unnecessary structural or rewrite boundary");
    }

    // 2. enable_thinking = false without tools: strength 0, no "self", direct to=user<|message|>.
    {
        PromptOptions opts;
        opts.enable_thinking = false;
        PromptBoundaries bounds;
        const auto rendered = chat.render(user_msg, opts, {}, bounds);
        check(!rendered.thinking_enabled && rendered.initial_block == InitialBlock::Text,
              "enable_thinking=false did not select direct text block");
        check(rendered.output.text.find("Reasoning strength: 0.") != std::string::npos &&
                  rendered.output.text.find("\"self\"") == std::string::npos,
              "enable_thinking=false leaked strength 512 or self recipient");
        check(rendered.output.text.ends_with(" to=user<|message|>"),
              "enable_thinking=false missing direct user header");
        check(bounds.structural.empty() && !bounds.rewrite.has_value(),
              "bare non-thinking prompt emitted unnecessary structural or rewrite boundary");
    }

    // A completed empty private block leaves tool selection open with thinking off.
    {
        PromptOptions opts;
        opts.reasoning_effort = ReasoningEffort::None;
        opts.tool_jsons.emplace_back(
            R"({"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}})");
        PromptBoundaries bounds;
        const auto rendered = chat.render(user_msg, opts, {}, bounds);
        check(!rendered.thinking_enabled && rendered.initial_block == InitialBlock::MessageHeader,
              "tools + reasoning_effort=none did not keep MessageHeader");
        check(rendered.output.text.find("Reasoning strength: 32.") != std::string::npos &&
                  rendered.output.text.find("\"self\"") != std::string::npos &&
                  rendered.output.text.ends_with(
                      "<|start|>assistant to=self<|message|><|eom|><|start|>assistant"),
              "disabled tool prompt lost the empty private block or trained recipients");
        opts.reasoning_effort.reset();
        opts.enable_thinking = false;
        PromptBoundaries alternate;
        const auto disabled = chat.render(user_msg, opts, {}, alternate);
        check(!disabled.thinking_enabled && disabled.output.text == rendered.output.text,
              "disabled tool prompt depends on the spelling of the thinking option");
        check(!bounds.structural.empty(),
              "tool prompt dropped leading structural boundary");
    }

    // 4. Explicit system message keeps structural boundary.
    {
        PromptOptions opts;
        PromptBoundaries bounds;
        const auto rendered = chat.render(sys_user_msg, opts, {}, bounds);
        check(rendered.thinking_enabled && !bounds.structural.empty(),
              "system-prompt request dropped leading structural boundary");
    }
}

} // namespace

int main() {
    try {
        recipient_preview();
        check(!valid_tool_name("self", 64) && !valid_tool_name("user", 64) &&
                  !valid_tool_name("commentary", 64) && valid_tool_name("orders.lookup", 64),
              "recipient and tool names collided");
        tool_call(false);
        tool_call(true);
        media_expansion();
        vision_window();
        thinking_disabled_and_boundaries();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
