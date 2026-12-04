#pragma once

#include "models/common/frontend/resources.h"

#include <mutex>

namespace ninfer::text {
class GrammarCompiler;
}

namespace ninfer::models::frontend {

// Immutable token resources with a shared, bounded compilation cache. Matchers belong to requests.
class OutputResources {
public:
    // Optional token_level_specials registers special framing tokens with non-UTF-8 sentinels so
    // model grammars can match them via XGrammar AddTokenSet without leaking into UTF-8 rules.
    // Optional text_level_specials retains literal UTF-8 bytes for protocol framing specials
    // (such as Qwen4's </think>, <tool_call>, </tool_call>) matched by text grammar rules.
    OutputResources(const TextResources& resources, std::size_t grammar_cache_bytes,
                    std::vector<TokenId> token_level_specials = {},
                    std::vector<TokenId> text_level_specials  = {});
    ~OutputResources();
    text::GrammarCompiler& grammars() const;
    StopPolicy stop_policy(const StopPolicy& caller) const;
    const std::shared_ptr<const text::Tokenizer> tokenizer;
    const StopPolicy defaults;
private:
    const std::size_t cache_bytes_;
    const std::vector<TokenId> token_level_specials_;
    const std::vector<TokenId> text_level_specials_;
    mutable std::once_flag grammar_once_;
    mutable std::unique_ptr<text::GrammarCompiler> grammar_;
};

} // namespace ninfer::models::frontend
