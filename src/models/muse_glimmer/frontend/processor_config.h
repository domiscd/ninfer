#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace ninfer::models::muse_glimmer {

struct ProcessorConfig {
    std::uint32_t cell_height             = 28;
    std::uint32_t cell_width              = 28;
    std::uint32_t native_patch_size       = 14;
    std::uint32_t merge_size              = 2;
    std::uint32_t max_image_tokens        = 4096;
    std::uint32_t max_video_frame_tokens  = 256;
    std::uint32_t temporal_patch_size     = 2;
    std::uint32_t num_frames              = 600;
    std::uint32_t video_compression_ratio = 4;
    double fps                            = 2;
    double rescale_factor                 = 1.0 / 255.0;
    std::array<float, 3> mean{0.5F, 0.5F, 0.5F};
    std::array<float, 3> std{0.5F, 0.5F, 0.5F};
    std::string image_token = "<|patch|>";

    [[nodiscard]] std::uint32_t features_per_patch() const noexcept {
        return 6U * native_patch_size * native_patch_size;
    }
};

ProcessorConfig parse_processor_config(std::string_view json);

} // namespace ninfer::models::muse_glimmer
