#pragma once

#include "models/muse_glimmer/frontend/frontend.h"
#include "models/muse_glimmer/frontend/output.h"
#include "models/muse_glimmer/prefix_identity.h"

#include <memory>
#include <optional>
#include <vector>

namespace ninfer::models::muse_glimmer {

struct PromptIdentity {
    bool reusable = true;
    std::optional<models::frontend::RewriteCheckpointSpec> rewrite_checkpoint;
    std::vector<MediaInputIdentity> media;
};

struct PreparedPromptData : models::frontend::PromptData {
    PromptIdentity identity;
    PreparedOutput output;
    SamplingPreset sampling;
    std::vector<std::shared_ptr<const models::frontend::PreparedMediaPayload>> media_payloads;
    // First token of the supplied final assistant content in a continued turn; absent otherwise
    // or when that byte boundary splits a token.
    std::optional<std::uint32_t> reasoning_frontier;
    std::optional<std::uint32_t> continuation_frontier;

    [[nodiscard]] InputPrefixView prefix_view() const noexcept {
        return {token_ids, identity.media};
    }
};

class PreparedPromptAccess {
public:
    static const PreparedPromptData& view(const PreparedPrompt& prompt);
    static PreparedPromptData take(PreparedPrompt&& prompt);
};

} // namespace ninfer::models::muse_glimmer
