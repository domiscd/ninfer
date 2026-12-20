#include "models/muse_glimmer/frontend/block_decoder.h"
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
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
