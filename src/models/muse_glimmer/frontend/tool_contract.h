#pragma once

#include "models/common/frontend/tools.h"
#include "ninfer/types.h"

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::muse_glimmer {

bool valid_tool_name(std::string_view name, std::size_t maximum);

struct ToolCallOutputContract {
    // Raw ATEM strings have no quotes. Classify their encoding up front so
    // "123", "null" and other JSON-like text keep their declared type.
    struct Parameter {
        std::string name;
        bool raw;
        bool nullable;
    };

    struct Tool : models::frontend::ToolDeclaration {
        std::vector<Parameter> parameters;
    };

    std::vector<Tool> tools;
    bool constrained = false;
    bool required    = false;
    bool parallel    = true;
};

[[nodiscard]] std::shared_ptr<const ToolCallOutputContract>
build_tool_call_output_contract(std::span<const std::string> tool_jsons);

[[nodiscard]] std::shared_ptr<const ToolCallOutputContract>
select_tool_call_contract(const std::shared_ptr<const ToolCallOutputContract>& declarations,
                          const ToolChoice& choice);

} // namespace ninfer::models::muse_glimmer
