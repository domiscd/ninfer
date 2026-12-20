#include "models/muse_glimmer/frontend/block_decoder.h"

#include <algorithm>
#include <cctype>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>

namespace ninfer::models::muse_glimmer {
namespace {
using Events = models::frontend::PublishedOutput;
using Json   = nlohmann::ordered_json;

constexpr std::string_view kUtf8Replacement = "\xef\xbf\xbd";

std::string consume_utf8(std::string& pending) {
    std::string decoded;
    decoded.reserve(pending.size());
    std::size_t offset = 0;
    while (offset < pending.size()) {
        const auto lead    = static_cast<unsigned char>(pending[offset]);
        std::size_t length = 0;
        if (lead <= 0x7fU) {
            decoded.push_back(pending[offset]);
            ++offset;
            continue;
        } else if (lead >= 0xc2U && lead <= 0xdfU) {
            length = 2;
        } else if (lead >= 0xe0U && lead <= 0xefU) {
            length = 3;
        } else if (lead >= 0xf0U && lead <= 0xf4U) {
            length = 4;
        } else {
            decoded.append(kUtf8Replacement);
            ++offset;
            continue;
        }

        bool malformed = false;
        for (std::size_t index = 1; index < length; ++index) {
            if (offset + index >= pending.size()) {
                pending.erase(0, offset);
                return decoded;
            }
            const auto byte      = static_cast<unsigned char>(pending[offset + index]);
            unsigned int minimum = 0x80U;
            unsigned int maximum = 0xbfU;
            if (index == 1) {
                if (lead == 0xe0U)
                    minimum = 0xa0U;
                else if (lead == 0xedU)
                    maximum = 0x9fU;
                else if (lead == 0xf0U)
                    minimum = 0x90U;
                else if (lead == 0xf4U)
                    maximum = 0x8fU;
            }
            if (byte < minimum || byte > maximum) {
                decoded.append(kUtf8Replacement);
                offset += index;
                malformed = true;
                break;
            }
        }
        if (malformed) continue;
        decoded.append(pending, offset, length);
        offset += length;
    }
    pending.clear();
    return decoded;
}

void append_text_event(Events& events, OutputChannel channel, std::string text) {
    if (text.empty()) return;
    if (!events.empty()) {
        if (auto* prev = std::get_if<OutputDelta>(&events.back());
            prev && prev->channel == channel) {
            prev->text += text;
            return;
        }
    }
    events.emplace_back(OutputDelta{channel, std::move(text)});
}

std::string unescape(std::string_view text) {
    std::string result;
    while (!text.empty()) {
        if (text.starts_with("&quot;")) {
            result += '"';
            text.remove_prefix(6);
        } else if (text.starts_with("&#39;")) {
            result += '\'';
            text.remove_prefix(5);
        } else if (text.starts_with("&amp;")) {
            result += '&';
            text.remove_prefix(5);
        } else if (text.starts_with("&lt;")) {
            result += '<';
            text.remove_prefix(4);
        } else if (text.starts_with("&gt;")) {
            result += '>';
            text.remove_prefix(4);
        } else {
            result += text.front();
            text.remove_prefix(1);
        }
    }
    return result;
}

std::string parse_call(std::string_view body, const ToolCallOutputContract::Tool& tool) {
    const auto expect = [&](std::string_view s) {
        while (!body.empty() && std::isspace(static_cast<unsigned char>(body.front())))
            body.remove_prefix(1);
        if (!body.starts_with(s)) throw std::invalid_argument("expected " + std::string(s));
        body.remove_prefix(s.size());
    };
    const auto take = [&](std::string_view suffix) {
        const auto end = body.find(suffix);
        if (end == body.npos) throw std::invalid_argument("missing " + std::string(suffix));
        const auto result = body.substr(0, end);
        body.remove_prefix(end + suffix.size());
        return result;
    };
    expect("<atem:function_calls>");
    expect("<atem:invoke name=\"");
    if (unescape(take("\">")) != tool.name)
        throw std::invalid_argument("tool recipient and invoke name differ");
    Json args = Json::object();
    while (true) {
        expect("");
        if (body.starts_with("</atem:invoke>")) break;
        expect("<atem:parameter name=\"");
        const auto key = unescape(take("\">"));
        if (key.empty() || args.contains(key))
            throw std::invalid_argument("invalid parameter name");
        const auto raw = take("</atem:parameter>");
        const auto it =
            std::ranges::find(tool.parameters, key, &ToolCallOutputContract::Parameter::name);
        if (it != tool.parameters.end() && it->raw && (!it->nullable || raw != "null")) {
            args[key] = raw;
        } else {
            auto parsed = Json::parse(raw, nullptr, false);
            if (parsed.is_discarded() && tool.strict)
                throw std::invalid_argument("invalid JSON in a strict ATEM parameter");
            if (parsed.is_discarded())
                args[key] = raw;
            else
                args[key] = std::move(parsed);
        }
    }
    expect("</atem:invoke>");
    expect("</atem:function_calls>");
    expect("");
    if (!body.empty()) throw std::invalid_argument("unexpected suffix after tool call");
    return args.dump();
}
} // namespace

class MessageDecoder::Impl {
public:
    enum class Block { Between, Header, Text, Thinking, Commentary, Tool, Failed };

    struct State {
        Block block = Block::Between;
        std::string header, pending, body;
        const ToolCallOutputContract::Tool* tool = nullptr;
        std::vector<GeneratedToolCall> calls;
        ToolCallParseDiagnostics diagnostics;
        std::optional<models::frontend::ToolOutputError> failure;
        ConstraintOutputBranch branch = ConstraintOutputBranch::Undecided;
    };

    Impl(FramingTokens framing, InitialBlock initial,
         std::shared_ptr<const ToolCallOutputContract> tools, std::size_t limit, bool preserve,
         bool thinking)
        : framing(framing), tools(std::move(tools)), limit(limit), preserve(preserve),
          thinking_possible(thinking) {
        if (initial == InitialBlock::Text) {
            committed.block  = Block::Text;
            committed.branch = ConstraintOutputBranch::Content;
        } else if (initial == InitialBlock::MessageHeader) {
            committed.block  = Block::Header;
            committed.header = "assistant";
        } else if (initial == InitialBlock::Thinking) {
            committed.block = Block::Thinking;
        }
    }

    static bool is_reasoning(const State& s) { return s.block == Block::Thinking; }

    void close(State& s, Events& events, bool incomplete) {
        if (s.block == Block::Failed) return;
        if (!s.pending.empty()) {
            append_text_event(events,
                              is_reasoning(s) ? OutputChannel::Reasoning : OutputChannel::Content,
                              std::string(kUtf8Replacement));
            s.pending.clear();
        }
        if (s.tool) {
            auto& call       = s.calls.back();
            const auto index = static_cast<std::uint32_t>(s.calls.size() - 1);
            try {
                call.arguments_json = parse_call(s.body, *s.tool);
                events.emplace_back(ToolArgumentsDelta{index, call.arguments_json, true});
                call.status = ToolCallStatus::Complete;
                ++s.diagnostics.structured_call_count;
            } catch (const std::exception& e) {
                call.status = ToolCallStatus::Incomplete;
                if (!incomplete) {
                    s.failure = models::frontend::ToolOutputError{
                        models::frontend::ToolOutputErrorKind::InvalidModelOutput,
                        std::string("invalid Muse Glimmer tool call: ") + e.what()};
                }
            }
            events.emplace_back(ToolCallEnd{index, call.status});
            s.body.clear();
            s.tool = nullptr;
        }
        s.header.clear();
        s.block = s.failure ? Block::Failed : Block::Between;
    }

    void open(State& s, Events& events) {
        const auto header                 = std::string_view(s.header);
        constexpr std::string_view prefix = "assistant to=";
        const auto recipient =
            header.starts_with(prefix) ? header.substr(prefix.size()) : std::string_view{};
        if (recipient == "self")
            s.block = Block::Thinking;
        else if (recipient == "commentary")
            s.block = Block::Commentary;
        else if (recipient == "user" || recipient.empty()) {
            s.block  = Block::Text;
            s.branch = ConstraintOutputBranch::Content;
        } else {
            s.diagnostics.marker_seen = true;
            if (tools && valid_tool_name(recipient, limit)) {
                for (const auto& tool : tools->tools)
                    if (tool.name == recipient) {
                        s.tool = &tool;
                        break;
                    }
            }
            if (s.tool) {
                const auto index = static_cast<std::uint32_t>(s.calls.size());
                s.calls.push_back({s.tool->name, {}, ToolCallStatus::InProgress});
                events.emplace_back(ToolCallStart{index, s.tool->name});
                s.block  = Block::Tool;
                s.branch = ConstraintOutputBranch::Tools;
            } else {
                s.block                       = Block::Text;
                s.diagnostics.fallback_reason = ToolCallParseFallbackReason::UndeclaredTool;
                s.branch                      = ConstraintOutputBranch::Content;
            }
        }
        s.header.clear();
    }

    PreviewStep step(State& s, TokenId token, std::string_view bytes, bool special, bool control) {
        PreviewStep out;
        if (s.block == Block::Failed) return out;
        if (token == framing.start) {
            close(s, out.events, false);
            if (!s.failure) s.block = Block::Header;
        } else if (token == framing.message && s.block == Block::Header) {
            open(s, out.events);
        } else if (token == framing.end_message || token == framing.end_turn) {
            close(s, out.events, false);
        } else if (!special || preserve) {
            if (s.block == Block::Header) {
                s.header.append(bytes);
                if (s.header.size() > limit + 32) {
                    s.failure = models::frontend::ToolOutputError{
                        models::frontend::ToolOutputErrorKind::InvalidModelOutput,
                        "Muse Glimmer recipient header is too long"};
                    s.block = Block::Failed;
                }
            } else if (s.block == Block::Tool) {
                s.body.append(bytes);
            } else {
                out.count_reasoning_token = is_reasoning(s) && !control;
                const auto channel =
                    is_reasoning(s) ? OutputChannel::Reasoning : OutputChannel::Content;
                s.pending.append(bytes);
                append_text_event(out.events, channel, consume_utf8(s.pending));
            }
        }
        out.in_reasoning_after = is_reasoning(s);
        return out;
    }

    Events finish(State& s, FinishReason reason) {
        Events events;
        close(s, events, reason != FinishReason::StopToken);
        return events;
    }

    FramingTokens framing;
    std::shared_ptr<const ToolCallOutputContract> tools;
    std::size_t limit;
    bool preserve;
    bool thinking_possible;
    State committed, preview;
    bool preview_active = false;
};

MessageDecoder::MessageDecoder(FramingTokens framing, InitialBlock initial_block,
                               std::shared_ptr<const ToolCallOutputContract> tools,
                               std::size_t max_tool_name_length, bool preserve_special_tokens,
                               bool thinking_possible)
    : impl_(std::make_unique<Impl>(framing, initial_block, std::move(tools), max_tool_name_length,
                                   preserve_special_tokens, thinking_possible)) {}

MessageDecoder::~MessageDecoder() = default;

bool MessageDecoder::in_reasoning() const noexcept { return Impl::is_reasoning(impl_->committed); }

bool MessageDecoder::may_enter_reasoning() const noexcept {
    return impl_->thinking_possible && impl_->committed.block != Impl::Block::Text;
}

void MessageDecoder::begin_preview() {
    impl_->preview        = impl_->committed;
    impl_->preview_active = true;
}

MessageDecoder::PreviewStep MessageDecoder::preview_token(TokenId token, std::string_view bytes,
                                                          bool is_special, bool is_control) {
    return impl_->step(impl_->preview, token, bytes, is_special, is_control);
}

Events MessageDecoder::preview_finish(FinishReason reason) {
    return impl_->finish(impl_->preview, reason);
}

void MessageDecoder::commit_preview() noexcept {
    if (!impl_->preview_active) return;
    impl_->committed      = std::move(impl_->preview);
    impl_->preview_active = false;
}

void MessageDecoder::discard_preview() noexcept { impl_->preview_active = false; }

std::vector<GeneratedToolCall> MessageDecoder::take_tool_calls() noexcept {
    return std::move(impl_->committed.calls);
}

ToolCallParseDiagnostics MessageDecoder::diagnostics() const noexcept {
    return impl_->committed.diagnostics;
}

std::optional<models::frontend::ToolOutputError> MessageDecoder::error() const {
    return impl_->committed.failure;
}

ConstraintOutputBranch MessageDecoder::branch() const noexcept { return impl_->committed.branch; }

} // namespace ninfer::models::muse_glimmer
