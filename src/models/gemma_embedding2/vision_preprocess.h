#pragma once

#include "media/decode/decode.h"
#include "models/gemma_embedding2/config.h"
#include "ninfer/types.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::gemma_embedding2 {

struct VisionProcessorConfig {
    std::uint32_t patch_size          = 16;
    std::uint32_t pooling_kernel_size = 3;
    std::uint32_t image_max_soft_tokens = 280;
    std::uint32_t video_max_soft_tokens = 140;
    double video_fps                    = 1.0;
    std::uint32_t video_max_frames      = 32;
    std::string video_overflow_strategy = "uniform";
    bool video_add_timestamps           = false;
};

struct VisionGridSize {
    std::int32_t target_height = 0;
    std::int32_t target_width  = 0;
    std::int32_t patch_height  = 0;
    std::int32_t patch_width   = 0;
    std::int32_t patch_count   = 0;
    std::int32_t soft_tokens   = 0;
};

// One preprocessed image or video frame ready for the gemma4_vision encoder.
//   patches_bf16: column-major BF16 [patch_features=768, patch_count], rescaled to [-1, 1]
//                 via BF16(2.0 * (u8 / 255.0 - 0.5)) in HWC order inside each 16x16 patch.
//   positions_xy: interleaved I32 [2, patch_count] where [2*p] = px (x) and [2*p+1] = py (y).
struct PreparedVisionFrame {
    std::int32_t patch_width  = 0;
    std::int32_t patch_height = 0;
    std::int32_t patch_count  = 0;
    std::int32_t soft_tokens  = 0;
    std::vector<std::uint16_t> patches_bf16;
    std::vector<std::int32_t> positions_xy;
};

// All preprocessed vision frames and their exact token splice positions for one sequence.
struct PreparedSequenceVision {
    std::vector<PreparedVisionFrame> frames;
    // Token indices within this sequence's TokenId vector where soft vision embeddings replace
    // the placeholder tokens (<|image|> / <|video|>). Length equals sum(frame.soft_tokens).
    std::vector<std::int32_t> splice_token_positions;

    [[nodiscard]] bool empty() const noexcept { return frames.empty(); }
};

[[nodiscard]] VisionProcessorConfig parse_vision_processor_config(
    std::string_view processor_config_json, const VisionConfig& vision_config);

[[nodiscard]] VisionGridSize compute_vision_resize_size(std::int32_t height, std::int32_t width,
                                                        std::uint32_t max_soft_tokens,
                                                        std::uint32_t patch_size = 16,
                                                        std::uint32_t pooling_kernel_size = 3);

[[nodiscard]] std::vector<int> sample_video_frame_indices(int total_num_frames, double src_fps,
                                                          double duration, double target_fps,
                                                          std::uint32_t max_frames,
                                                          std::string_view overflow_strategy);

// Convert an upright RGB8 decoded image into a PreparedVisionFrame using Gemma4ImageProcessor rules.
[[nodiscard]] PreparedVisionFrame preprocess_rgb_frame(media::decode::Image image,
                                                       std::uint32_t max_soft_tokens,
                                                       const VisionProcessorConfig& config,
                                                       const PreparationControl& control = {});

// Decode and preprocess an encoded image payload (PNG/JPEG/WebP).
[[nodiscard]] PreparedVisionFrame preprocess_image_bytes(
    std::span<const std::uint8_t> bytes, const VisionProcessorConfig& config,
    std::optional<std::uint32_t> max_soft_tokens_override = std::nullopt,
    const PreparationControl& control                     = {});

// Decode, sample, and preprocess an encoded video payload (MP4/WebM/MKV/etc.).
[[nodiscard]] std::vector<PreparedVisionFrame> preprocess_video_bytes(
    std::span<const std::uint8_t> bytes, const VisionProcessorConfig& config,
    std::optional<std::uint32_t> max_soft_tokens_override = std::nullopt,
    std::optional<double> fps_override                    = std::nullopt,
    std::optional<std::uint32_t> max_frames_override      = std::nullopt,
    const PreparationControl& control                     = {});

} // namespace ninfer::models::gemma_embedding2
