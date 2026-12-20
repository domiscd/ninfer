#pragma once

#include "models/muse_glimmer/frontend/prompt_layout.h"
#include "models/muse_glimmer/frontend/resources.h"
#include "models/muse_glimmer/frontend/tool_contract.h"
#include "ninfer/types.h"
#include "text/grammar.h"

#include <memory>
#include <optional>
#include <string_view>

namespace ninfer::models::muse_glimmer {

[[nodiscard]] std::unique_ptr<text::GrammarSession>
compile_muse_grammar(text::GrammarCompiler& compiler, const FramingTokens& framing,
                     InitialBlock initial_block, std::string_view continuation,
                     const std::optional<OutputConstraint>& body,
                     const std::shared_ptr<const ToolCallOutputContract>& tools,
                     bool allow_thinking, bool thinking_budget_active);

} // namespace ninfer::models::muse_glimmer
