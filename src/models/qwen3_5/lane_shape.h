#pragma once

#include <cstdint>

namespace ninfer::models::qwen3_5 {

// Both the supervisor's v3 metadata reader and model startup need the same
// decoder dimensions. Startup also validates the execution options and weights.
struct DenseLaneShape {
    std::uint32_t hidden, intermediate;
    std::uint32_t query_heads, kv_heads, head_dim;
    std::uint32_t key_heads, key_dim, value_heads, value_dim, conv_width;

    [[nodiscard]] constexpr bool supports_extended_batch() const noexcept {
        return hidden == 1024 && intermediate == 3584 &&
               query_heads == 8 && kv_heads == 2 && head_dim == 256 &&
               key_heads == 16 && key_dim == 128 && value_heads == 16 && value_dim == 128 &&
               conv_width == 4;
    }
};

} // namespace ninfer::models::qwen3_5
