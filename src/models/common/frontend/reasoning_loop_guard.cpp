#include "models/common/frontend/reasoning_loop_guard.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::frontend {
namespace {

struct Hash128 {
    std::uint64_t lo = 0;
    std::uint64_t hi = 0;

    [[nodiscard]] bool operator==(const Hash128&) const noexcept = default;
};

struct AnchorEntry {
    Hash128 hash{};
    std::uint64_t pos = 0;
};

constexpr std::uint64_t kRollBase1 = 0x9e3779b185ebca87ULL;
constexpr std::uint64_t kRollBase2 = 0xc2b2ae3d27d4eb4fULL;

constexpr std::uint64_t pow_u64(std::uint64_t base, std::size_t exp) noexcept {
    std::uint64_t result = 1;
    std::uint64_t factor = base;
    while (exp > 0) {
        if ((exp & 1U) != 0U) { result *= factor; }
        factor *= factor;
        exp >>= 1U;
    }
    return result;
}

constexpr std::uint64_t kRollPow1 = pow_u64(kRollBase1, ReasoningLoopGuard::kWindowTokens);
constexpr std::uint64_t kRollPow2 = pow_u64(kRollBase2, ReasoningLoopGuard::kWindowTokens);

constexpr std::uint64_t mix_token_1(TokenId token) noexcept {
    std::uint64_t x = static_cast<std::uint64_t>(token) + 0x9e3779b97f4a7c15ULL;
    x               = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x               = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

constexpr std::uint64_t mix_token_2(TokenId token) noexcept {
    std::uint64_t x = static_cast<std::uint64_t>(token) + 0x517cc1b727220a95ULL;
    x               = (x ^ (x >> 29U)) * 0xd6e8feb86659fd93ULL;
    x               = (x ^ (x >> 32U)) * 0xa0761d6478bd642fULL;
    return x ^ (x >> 32U);
}

constexpr bool is_ascii_space(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

// Hashes a frame with leading/trailing ASCII whitespace trimmed and internal ASCII whitespace
// runs collapsed to a single space. Digits, punctuation, and non-ASCII UTF-8 bytes are preserved.
bool hash_normalized_frame(std::string_view raw, Hash128& out) noexcept {
    std::uint64_t h1   = 14695981039346656037ULL;
    std::uint64_t h2   = 0x243f6a8885a308d3ULL;
    std::size_t length = 0;
    bool pending_space = false;

    auto feed = [&](unsigned char byte) noexcept {
        h1 ^= byte;
        h1 *= 1099511628211ULL;
        h2 ^= static_cast<std::uint64_t>(byte) + 0x9e3779b97f4a7c15ULL + (h2 << 6U) + (h2 >> 2U);
        ++length;
    };

    for (unsigned char c : raw) {
        if (is_ascii_space(c)) {
            if (length > 0) { pending_space = true; }
            continue;
        }
        if (pending_space) {
            feed(static_cast<unsigned char>(' '));
            pending_space = false;
        }
        feed(c);
    }

    if (length < ReasoningLoopGuard::kMinFrameBytes) { return false; }
    out = Hash128{.lo = h1, .hi = h2};
    return true;
}

template <class T, std::size_t Capacity>
struct CircularRing {
    std::array<T, Capacity> entries{};
    std::size_t head = 0;
    std::size_t size = 0;

    void push(const T& value) noexcept {
        if (size < Capacity) {
            entries[(head + size) % Capacity] = value;
            ++size;
        } else {
            entries[head] = value;
            head          = (head + 1U) % Capacity;
        }
    }

    [[nodiscard]] const T& at(std::size_t logical_index) const noexcept {
        return entries[(head + logical_index) % Capacity];
    }
};

struct RollingWindow {
    std::array<TokenId, ReasoningLoopGuard::kWindowTokens> tokens{};
    std::size_t write_index     = 0;
    std::uint64_t total_tokens  = 0;
    std::uint64_t hash1         = 0;
    std::uint64_t hash2         = 0;

    [[nodiscard]] bool push(TokenId token, Hash128& out_hash, std::uint64_t& out_start) noexcept {
        const std::uint64_t m1 = mix_token_1(token);
        const std::uint64_t m2 = mix_token_2(token);
        if (total_tokens < ReasoningLoopGuard::kWindowTokens) {
            tokens[write_index] = token;
            write_index         = (write_index + 1U) % ReasoningLoopGuard::kWindowTokens;
            hash1               = hash1 * kRollBase1 + m1;
            hash2               = hash2 * kRollBase2 + m2;
            ++total_tokens;
            if (total_tokens < ReasoningLoopGuard::kWindowTokens) { return false; }
            out_hash  = Hash128{.lo = hash1, .hi = hash2};
            out_start = 0;
            return true;
        }

        const TokenId evicted = tokens[write_index];
        tokens[write_index]   = token;
        write_index           = (write_index + 1U) % ReasoningLoopGuard::kWindowTokens;
        hash1                 = hash1 * kRollBase1 + m1 - mix_token_1(evicted) * kRollPow1;
        hash2                 = hash2 * kRollBase2 + m2 - mix_token_2(evicted) * kRollPow2;
        ++total_tokens;
        out_hash  = Hash128{.lo = hash1, .hi = hash2};
        out_start = total_tokens - ReasoningLoopGuard::kWindowTokens;
        return true;
    }
};

} // namespace

struct ReasoningLoopGuard::State {
    std::string open_frame;
    CircularRing<Hash128, kFrameRingCapacity> frames;
    RollingWindow window;
    CircularRing<AnchorEntry, kAnchorRingCapacity> anchors;
};

struct ReasoningLoopGuard::Preview {
    bool active = false;
    std::string open_frame;
    std::vector<Hash128> new_frames;
    RollingWindow window;
    std::vector<AnchorEntry> new_anchors;
};

ReasoningLoopGuard::ReasoningLoopGuard(bool enabled) {
    if (enabled) {
        state_   = std::make_unique<State>();
        preview_ = std::make_unique<Preview>();
        state_->open_frame.reserve(512);
        preview_->open_frame.reserve(512);
    }
}

ReasoningLoopGuard::ReasoningLoopGuard() noexcept                              = default;
ReasoningLoopGuard::~ReasoningLoopGuard()                                      = default;
ReasoningLoopGuard::ReasoningLoopGuard(ReasoningLoopGuard&&) noexcept          = default;
ReasoningLoopGuard& ReasoningLoopGuard::operator=(ReasoningLoopGuard&&) noexcept = default;

void ReasoningLoopGuard::begin_preview() {
    if (!state_) { return; }
    preview_->active     = true;
    preview_->open_frame = state_->open_frame;
    preview_->new_frames.clear();
    preview_->window = state_->window;
    preview_->new_anchors.clear();
}

bool ReasoningLoopGuard::preview_token(TokenId token, std::string_view bytes) {
    if (!state_ || !preview_ || !preview_->active) { return false; }

    bool triggered = false;

    // Signal 1: Complete delimited frames ("\n\n" or "</tool_call>").
    if (!bytes.empty()) {
        preview_->open_frame.append(bytes);
        constexpr std::string_view kToolClose = "</tool_call>";
        while (true) {
            const std::size_t p_blank = preview_->open_frame.find("\n\n");
            const std::size_t p_tool  = preview_->open_frame.find(kToolClose);
            std::size_t frame_end     = std::string::npos;
            std::size_t consume_end   = std::string::npos;
            if (p_blank != std::string::npos && (p_tool == std::string::npos || p_blank < p_tool)) {
                frame_end   = p_blank;
                consume_end = p_blank + 2U;
            } else if (p_tool != std::string::npos) {
                frame_end   = p_tool + kToolClose.size();
                consume_end = frame_end;
            }
            if (frame_end == std::string::npos) { break; }

            Hash128 frame_hash{};
            const std::string_view frame(preview_->open_frame.data(), frame_end);
            if (hash_normalized_frame(frame, frame_hash)) {
                preview_->new_frames.push_back(frame_hash);
                const std::size_t total   = state_->frames.size + preview_->new_frames.size();
                const std::size_t evicted = total > kFrameRingCapacity ? (total - kFrameRingCapacity) : 0;
                std::uint32_t count       = 0;
                for (std::size_t i = evicted; i < state_->frames.size; ++i) {
                    if (state_->frames.at(i) == frame_hash) { ++count; }
                }
                const std::size_t preview_begin =
                    evicted > state_->frames.size ? (evicted - state_->frames.size) : 0;
                for (std::size_t i = preview_begin; i < preview_->new_frames.size(); ++i) {
                    if (preview_->new_frames[i] == frame_hash) { ++count; }
                }
                if (count >= kRepeatThreshold) { triggered = true; }
            }
            preview_->open_frame.erase(0, consume_end);
        }
        if (preview_->open_frame.size() > kMaxOpenFrameBytes) {
            preview_->open_frame.erase(0, preview_->open_frame.size() - (kMaxOpenFrameBytes / 2U));
        }
    }

    // Signal 2: Content-defined rolling 64-token window anchors.
    Hash128 win_hash{};
    std::uint64_t win_start = 0;
    if (preview_->window.push(token, win_hash, win_start) && (win_hash.lo & kAnchorMask) == 0ULL) {
        const std::size_t total = state_->anchors.size + preview_->new_anchors.size();
        const std::size_t evicted =
            total > kAnchorRingCapacity ? (total - kAnchorRingCapacity) : 0;
        bool has_prev          = false;
        std::uint64_t last_pos = 0;
        for (std::size_t i = evicted; i < state_->anchors.size; ++i) {
            const AnchorEntry& entry = state_->anchors.at(i);
            if (entry.hash == win_hash) {
                has_prev = true;
                last_pos = entry.pos;
            }
        }
        const std::size_t preview_begin =
            evicted > state_->anchors.size ? (evicted - state_->anchors.size) : 0;
        for (std::size_t i = preview_begin; i < preview_->new_anchors.size(); ++i) {
            const AnchorEntry& entry = preview_->new_anchors[i];
            if (entry.hash == win_hash) {
                has_prev = true;
                last_pos = entry.pos;
            }
        }
        if (!has_prev || (win_start - last_pos >= kMinAnchorGap)) {
            preview_->new_anchors.push_back(AnchorEntry{.hash = win_hash, .pos = win_start});
            // Re-evaluate eviction including this newly added anchor.
            const std::size_t new_total = state_->anchors.size + preview_->new_anchors.size();
            const std::size_t new_evicted =
                new_total > kAnchorRingCapacity ? (new_total - kAnchorRingCapacity) : 0;
            std::uint32_t count = 0;
            for (std::size_t i = new_evicted; i < state_->anchors.size; ++i) {
                if (state_->anchors.at(i).hash == win_hash) { ++count; }
            }
            const std::size_t new_preview_begin =
                new_evicted > state_->anchors.size ? (new_evicted - state_->anchors.size) : 0;
            for (std::size_t i = new_preview_begin; i < preview_->new_anchors.size(); ++i) {
                if (preview_->new_anchors[i].hash == win_hash) { ++count; }
            }
            if (count >= kRepeatThreshold) { triggered = true; }
        }
    }

    return triggered;
}

void ReasoningLoopGuard::commit_preview() noexcept {
    if (!state_ || !preview_ || !preview_->active) { return; }
    state_->open_frame = std::move(preview_->open_frame);
    for (const Hash128& h : preview_->new_frames) { state_->frames.push(h); }
    state_->window = preview_->window;
    for (const AnchorEntry& a : preview_->new_anchors) { state_->anchors.push(a); }
    preview_->new_frames.clear();
    preview_->new_anchors.clear();
    preview_->active = false;
}

void ReasoningLoopGuard::discard_preview() noexcept {
    if (!preview_) { return; }
    preview_->open_frame.clear();
    preview_->new_frames.clear();
    preview_->new_anchors.clear();
    preview_->active = false;
}

void ReasoningLoopGuard::reset() noexcept {
    state_.reset();
    preview_.reset();
}

} // namespace ninfer::models::frontend
