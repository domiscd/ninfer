#pragma once

#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::frontend {

// Bounded per-request reasoning loop detector owned by OutputSession.
// Active only while thinking remains open; transactional across preview/commit/discard so
// speculative rollbacks never pollute committed state.
//
// Combines two complementary bounded detectors (both preserving digits/arguments verbatim so
// distinct cases or tool parameters do not collide):
//   1. Complete-frame detector: hashes whitespace-normalized frames delimited by "\n\n" or
//      "</tool_call>" (>= 80 normalized bytes) in a 128-entry circular ring (~3-5 KiB).
//   2. Content-defined rolling token-window detector: hashes 64-token windows with a 128-bit
//      O(1) polynomial rolling hash, sampling shift-invariant anchors ((h1 & 0xF) == 0,
//      min gap >= 64) in a 512-entry circular ring (~12 KiB, ~8K-token horizon).
// Either signal reaching 3 occurrences triggers early reasoning closure via ApplyTargetControl.
class ReasoningLoopGuard {
public:
    static constexpr std::size_t kMaxOpenFrameBytes  = 4096;
    static constexpr std::size_t kMinFrameBytes      = 80;
    static constexpr std::size_t kFrameRingCapacity  = 128;
    static constexpr std::size_t kWindowTokens       = 64;
    static constexpr std::uint64_t kAnchorMask       = 0xFULL;
    static constexpr std::uint64_t kMinAnchorGap     = 64;
    static constexpr std::size_t kAnchorRingCapacity = 512;
    static constexpr std::uint32_t kRepeatThreshold  = 3;

    ReasoningLoopGuard() noexcept;
    explicit ReasoningLoopGuard(bool enabled);
    ~ReasoningLoopGuard();

    ReasoningLoopGuard(ReasoningLoopGuard&&) noexcept;
    ReasoningLoopGuard& operator=(ReasoningLoopGuard&&) noexcept;
    ReasoningLoopGuard(const ReasoningLoopGuard&)            = delete;
    ReasoningLoopGuard& operator=(const ReasoningLoopGuard&) = delete;

    [[nodiscard]] bool enabled() const noexcept { return state_ != nullptr; }

    void begin_preview();
    // Feeds one accepted model-origin reasoning token into the active preview overlay.
    // Returns true as soon as either detector observes a repeated loop reaching kRepeatThreshold.
    [[nodiscard]] bool preview_token(TokenId token, std::string_view bytes);
    void commit_preview() noexcept;
    void discard_preview() noexcept;
    // Releases all bounded buffers once reasoning has closed.
    void reset() noexcept;

private:
    struct State;
    struct Preview;

    std::unique_ptr<State> state_;
    std::unique_ptr<Preview> preview_;
};

} // namespace ninfer::models::frontend
