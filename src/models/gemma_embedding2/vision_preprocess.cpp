#include "models/gemma_embedding2/vision_preprocess.h"

#include "models/common/frontend/image_transform.h"
#include "models/gemma_embedding2/spec.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace ninfer::models::gemma_embedding2 {
namespace {

std::uint16_t float_to_bf16_rn(float v) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
        // NaN -> quiet NaN
        return static_cast<std::uint16_t>((bits >> 16U) | 0x0040U);
    }
    const std::uint32_t lsb   = (bits >> 16U) & 1U;
    const std::uint32_t round = bits + (0x7FFFU + lsb);
    return static_cast<std::uint16_t>(round >> 16U);
}

const std::array<std::uint16_t, 256>& pixel_u8_to_norm_bf16_lut() noexcept {
    static const std::array<std::uint16_t, 256> kLut = [] {
        std::array<std::uint16_t, 256> lut{};
        constexpr float kInv255 = 1.0F / 255.0F;
        for (int i = 0; i < 256; ++i) {
            const float f01    = static_cast<float>(i) * kInv255;
            const float scaled = 2.0F * (f01 - 0.5F);
            lut[static_cast<std::size_t>(i)] = float_to_bf16_rn(scaled);
        }
        return lut;
    }();
    return kLut;
}

void validate_max_soft_tokens(std::uint32_t max_soft_tokens) {
    if (max_soft_tokens < spec::vision::kMinSoftTokens ||
        max_soft_tokens > spec::vision::kMaxSoftTokens) {
        throw RequestError(
            RequestErrorKind::InvalidMedia,
            "vision max_soft_tokens (" + std::to_string(max_soft_tokens) + ") must be in [" +
                std::to_string(spec::vision::kMinSoftTokens) + ", " +
                std::to_string(spec::vision::kMaxSoftTokens) + "]");
    }
}

media::decode::Policy make_decode_policy(const PreparationControl& control) {
    media::decode::Policy policy;
    policy.max_bytes = kMaximumPromptMediaBytes;
    if (control.cancellation.requested()) {
        throw RequestError(RequestErrorKind::Cancelled, "embedding request cancelled");
    }
    policy.checkpoint = [control] {
        if (control.cancellation.requested()) {
            throw RequestError(RequestErrorKind::Cancelled, "embedding request cancelled");
        }
        if (control.deadline != std::chrono::steady_clock::time_point{} &&
            std::chrono::steady_clock::now() >= control.deadline) {
            throw RequestError(RequestErrorKind::QueueTimeout,
                               "embedding media preparation exceeded deadline");
        }
    };
    return policy;
}

[[noreturn]] void rethrow_decode_error(const media::decode::Error& error) {
    const auto kind = error.kind() == media::decode::ErrorKind::BudgetExceeded
                          ? RequestErrorKind::MediaBudgetExceeded
                          : RequestErrorKind::InvalidMedia;
    throw RequestError(kind, error.what());
}

} // namespace

VisionProcessorConfig parse_vision_processor_config(std::string_view processor_config_json,
                                                    const VisionConfig& vision_config) {
    VisionProcessorConfig out{};
    out.patch_size            = vision_config.patch_size;
    out.pooling_kernel_size   = vision_config.pooling_kernel_size;
    out.image_max_soft_tokens = vision_config.default_output_length;
    out.video_max_soft_tokens = vision_config.video_default_output_length;

    if (processor_config_json.empty()) { return out; }

    const auto root = nlohmann::json::parse(processor_config_json);
    if (!root.is_object()) {
        throw std::invalid_argument("GemmaEmbedding2 processor_config.json must be a JSON object");
    }

    if (root.contains("image_processor") && root.at("image_processor").is_object()) {
        const auto& ip = root.at("image_processor");
        if (ip.contains("patch_size") && ip.at("patch_size").is_number_unsigned()) {
            out.patch_size = ip.at("patch_size").get<std::uint32_t>();
        }
        if (ip.contains("pooling_kernel_size") &&
            ip.at("pooling_kernel_size").is_number_unsigned()) {
            out.pooling_kernel_size = ip.at("pooling_kernel_size").get<std::uint32_t>();
        }
        if (ip.contains("max_soft_tokens") && ip.at("max_soft_tokens").is_number_unsigned()) {
            out.image_max_soft_tokens = ip.at("max_soft_tokens").get<std::uint32_t>();
        }
    }

    if (root.contains("video_processor") && root.at("video_processor").is_object()) {
        const auto& vp = root.at("video_processor");
        if (vp.contains("max_soft_tokens") && vp.at("max_soft_tokens").is_number_unsigned()) {
            out.video_max_soft_tokens = vp.at("max_soft_tokens").get<std::uint32_t>();
        }
        if (vp.contains("fps") && vp.at("fps").is_number()) {
            out.video_fps = vp.at("fps").get<double>();
        }
        if (vp.contains("max_frames") && vp.at("max_frames").is_number_unsigned()) {
            out.video_max_frames = vp.at("max_frames").get<std::uint32_t>();
        }
        if (vp.contains("overflow_strategy") && vp.at("overflow_strategy").is_string()) {
            out.video_overflow_strategy = vp.at("overflow_strategy").get<std::string>();
        }
        if (vp.contains("add_timestamps") && vp.at("add_timestamps").is_boolean()) {
            out.video_add_timestamps = vp.at("add_timestamps").get<bool>();
        }
    }

    if (out.patch_size != vision_config.patch_size ||
        out.pooling_kernel_size != vision_config.pooling_kernel_size) {
        throw std::invalid_argument(
            "GemmaEmbedding2 processor_config.json patch/pooling geometry disagrees with vision_config");
    }
    return out;
}

VisionGridSize compute_vision_resize_size(std::int32_t height, std::int32_t width,
                                          std::uint32_t max_soft_tokens,
                                          std::uint32_t patch_size,
                                          std::uint32_t pooling_kernel_size) {
    if (height <= 0 || width <= 0) {
        throw RequestError(RequestErrorKind::InvalidMedia,
                           "image dimensions must be positive");
    }
    validate_max_soft_tokens(max_soft_tokens);

    const std::int64_t k          = static_cast<std::int64_t>(pooling_kernel_size);
    const std::int64_t p          = static_cast<std::int64_t>(patch_size);
    const std::int64_t side_mult  = k * p; // 48
    const std::int64_t max_patches = static_cast<std::int64_t>(max_soft_tokens) * k * k;
    const double target_px =
        static_cast<double>(max_patches) * static_cast<double>(p) * static_cast<double>(p);
    const double factor =
        std::sqrt(target_px / (static_cast<double>(height) * static_cast<double>(width)));

    std::int64_t target_h =
        static_cast<std::int64_t>(std::floor(factor * static_cast<double>(height) /
                                             static_cast<double>(side_mult))) *
        side_mult;
    std::int64_t target_w =
        static_cast<std::int64_t>(std::floor(factor * static_cast<double>(width) /
                                             static_cast<double>(side_mult))) *
        side_mult;

    const std::int64_t max_side = static_cast<std::int64_t>(max_soft_tokens) * side_mult;
    if (target_h == 0 && target_w == 0) {
        throw RequestError(RequestErrorKind::InvalidMedia,
                           "image aspect ratio produces 0x0 resize");
    } else if (target_h == 0) {
        target_h = side_mult;
        target_w = std::min<std::int64_t>(
            std::max<std::int64_t>(
                1, static_cast<std::int64_t>(std::floor(static_cast<double>(width) /
                                                        static_cast<double>(height)))) *
                side_mult,
            max_side);
    } else if (target_w == 0) {
        target_w = side_mult;
        target_h = std::min<std::int64_t>(
            std::max<std::int64_t>(
                1, static_cast<std::int64_t>(std::floor(static_cast<double>(height) /
                                                        static_cast<double>(width)))) *
                side_mult,
            max_side);
    }

    const auto ph = static_cast<std::int32_t>(target_h / p);
    const auto pw = static_cast<std::int32_t>(target_w / p);
    const auto pc = ph * pw;
    const auto st = pc / static_cast<std::int32_t>(k * k);
    return VisionGridSize{
        .target_height = static_cast<std::int32_t>(target_h),
        .target_width  = static_cast<std::int32_t>(target_w),
        .patch_height  = ph,
        .patch_width   = pw,
        .patch_count   = pc,
        .soft_tokens   = st,
    };
}

std::vector<int> sample_video_frame_indices(int total_num_frames, double src_fps, double duration,
                                            double target_fps, std::uint32_t max_frames,
                                            std::string_view overflow_strategy) {
    if (total_num_frames <= 0) {
        throw RequestError(RequestErrorKind::InvalidMedia, "video has zero frames");
    }
    if (max_frames == 0) {
        throw RequestError(RequestErrorKind::InvalidMedia, "video max_frames must be positive");
    }

    const bool use_fps_sampling = target_fps > 0.0 && std::isfinite(target_fps) &&
                                  src_fps > 0.0 && std::isfinite(src_fps) &&
                                  duration > 0.0 && std::isfinite(duration);

    std::int64_t num_sampled = total_num_frames;
    double step              = 1.0;
    if (use_fps_sampling) {
        step                    = src_fps / target_fps;
        const double raw_count  = std::floor(duration * target_fps);
        constexpr double kCap64 = 4.6116860184273879e18; // ~INT64_MAX / 2
        if (!std::isfinite(raw_count) || raw_count >= kCap64) {
            num_sampled = std::numeric_limits<std::int64_t>::max() / 2;
        } else {
            num_sampled = std::max<std::int64_t>(1, static_cast<std::int64_t>(raw_count));
        }
    }

    const auto sampled_at = [&](std::int64_t i) -> int {
        if (!use_fps_sampling) {
            return static_cast<int>(
                std::clamp<std::int64_t>(i, 0, static_cast<std::int64_t>(total_num_frames - 1)));
        }
        const double pos = static_cast<double>(i) * step;
        if (!std::isfinite(pos) || pos >= static_cast<double>(total_num_frames - 1)) {
            return total_num_frames - 1;
        }
        return std::clamp(static_cast<int>(pos), 0, total_num_frames - 1);
    };

    const auto cap = static_cast<std::int64_t>(max_frames);
    std::vector<int> indices;
    if (num_sampled <= cap) {
        indices.reserve(static_cast<std::size_t>(num_sampled));
        for (std::int64_t i = 0; i < num_sampled; ++i) {
            indices.push_back(sampled_at(i));
        }
        return indices;
    }

    indices.reserve(static_cast<std::size_t>(max_frames));
    if (overflow_strategy == "truncate") {
        for (std::int64_t i = 0; i < cap; ++i) {
            indices.push_back(sampled_at(i));
        }
    } else if (max_frames == 1U) {
        indices.push_back(sampled_at(0));
    } else {
        // Default "uniform": floor(linspace(0, num_sampled - 1, max_frames)) in O(max_frames).
        const double span  = static_cast<double>(num_sampled - 1);
        const double denom = static_cast<double>(max_frames - 1U);
        for (std::uint32_t k = 0; k < max_frames; ++k) {
            const double raw_pos = std::floor(span * static_cast<double>(k) / denom);
            const auto pos =
                std::clamp<std::int64_t>(static_cast<std::int64_t>(raw_pos), 0, num_sampled - 1);
            indices.push_back(sampled_at(pos));
        }
    }
    return indices;
}

PreparedVisionFrame preprocess_rgb_frame(media::decode::Image image, std::uint32_t max_soft_tokens,
                                         const VisionProcessorConfig& config,
                                         const PreparationControl& control) {
    const VisionGridSize grid = compute_vision_resize_size(
        image.height, image.width, max_soft_tokens, config.patch_size, config.pooling_kernel_size);

    if (image.height != grid.target_height || image.width != grid.target_width) {
        models::frontend::resize_bicubic(image, grid.target_height, grid.target_width, control);
    }

    const int p       = static_cast<int>(config.patch_size);
    const int p_feat  = p * p * 3;
    const auto& lut   = pixel_u8_to_norm_bf16_lut();

    PreparedVisionFrame out{};
    out.patch_width  = grid.patch_width;
    out.patch_height = grid.patch_height;
    out.patch_count  = grid.patch_count;
    out.soft_tokens  = grid.soft_tokens;
    out.patches_bf16.resize(static_cast<std::size_t>(grid.patch_count) *
                            static_cast<std::size_t>(p_feat));
    out.positions_xy.resize(static_cast<std::size_t>(grid.patch_count) * 2U);

    const std::uint8_t* rgb = image.rgb.data();
    const int stride_w      = grid.target_width;
    for (int py = 0; py < grid.patch_height; ++py) {
        for (int px = 0; px < grid.patch_width; ++px) {
            const int patch_idx = py * grid.patch_width + px;
            out.positions_xy[static_cast<std::size_t>(patch_idx) * 2U + 0U] = px;
            out.positions_xy[static_cast<std::size_t>(patch_idx) * 2U + 1U] = py;

            std::uint16_t* dst = out.patches_bf16.data() +
                                 static_cast<std::size_t>(patch_idx) *
                                     static_cast<std::size_t>(p_feat);
            int dst_cursor = 0;
            for (int dy = 0; dy < p; ++dy) {
                const int y = py * p + dy;
                const std::uint8_t* row =
                    rgb + (static_cast<std::size_t>(y) * static_cast<std::size_t>(stride_w) +
                           static_cast<std::size_t>(px * p)) *
                              3U;
                for (int dx = 0; dx < p * 3; ++dx) {
                    dst[dst_cursor++] = lut[row[dx]];
                }
            }
        }
    }

    return out;
}

PreparedVisionFrame preprocess_image_bytes(std::span<const std::uint8_t> bytes,
                                           const VisionProcessorConfig& config,
                                           std::optional<std::uint32_t> max_soft_tokens_override,
                                           const PreparationControl& control) {
    const std::uint32_t budget = max_soft_tokens_override.value_or(config.image_max_soft_tokens);
    validate_max_soft_tokens(budget);

    const auto policy = make_decode_policy(control);
    media::decode::Image img;
    try {
        img = media::decode::decode_image(bytes, policy);
    } catch (const media::decode::Error& error) {
        rethrow_decode_error(error);
    }
    return preprocess_rgb_frame(std::move(img), budget, config, control);
}

std::vector<PreparedVisionFrame> preprocess_video_bytes(
    std::span<const std::uint8_t> bytes, const VisionProcessorConfig& config,
    std::optional<std::uint32_t> max_soft_tokens_override, std::optional<double> fps_override,
    std::optional<std::uint32_t> max_frames_override, const PreparationControl& control) {
    const std::uint32_t budget = max_soft_tokens_override.value_or(config.video_max_soft_tokens);
    validate_max_soft_tokens(budget);

    const double target_fps = fps_override.value_or(config.video_fps);
    if (!(target_fps > 0.0) || !std::isfinite(target_fps) ||
        target_fps > spec::vision::kMaxVideoFps) {
        throw RequestError(RequestErrorKind::InvalidMedia,
                           "video fps must be finite and in (0, 120]");
    }
    const std::uint32_t max_frames = max_frames_override.value_or(config.video_max_frames);
    if (max_frames == 0 || max_frames > spec::vision::kMaxVideoFrames) {
        throw RequestError(RequestErrorKind::InvalidMedia,
                           "video max_frames must be in [1, 256]");
    }

    const auto policy = make_decode_policy(control);
    media::decode::VideoSource src;
    try {
        src = media::decode::probe_video(bytes, policy);
    } catch (const media::decode::Error& error) {
        rethrow_decode_error(error);
    }

    const double duration =
        (src.duration > 0.0)
            ? src.duration
            : ((src.fps > 0.0 && src.total_frames > 0)
                   ? static_cast<double>(src.total_frames) / src.fps
                   : 0.0);
    const std::vector<int> sampled = sample_video_frame_indices(
        src.total_frames, src.fps, duration, target_fps, max_frames,
        config.video_overflow_strategy);

    // media::decode::decode_video requires strictly increasing unique indices.
    std::vector<int> unique_indices = sampled;
    std::sort(unique_indices.begin(), unique_indices.end());
    unique_indices.erase(std::unique(unique_indices.begin(), unique_indices.end()),
                         unique_indices.end());

    media::decode::VideoSelection selection;
    selection.source         = src;
    selection.indices        = unique_indices;
    selection.minimum_frames = 1;

    media::decode::Video decoded;
    try {
        decoded = media::decode::decode_video(bytes, policy, selection);
    } catch (const media::decode::Error& error) {
        rethrow_decode_error(error);
    }
    if (decoded.frames.empty()) {
        throw RequestError(RequestErrorKind::InvalidMedia, "video decode produced zero frames");
    }

    // Preprocess each unique decoded frame once, then assemble in sampled order.
    std::unordered_map<int, PreparedVisionFrame> by_index;
    by_index.reserve(decoded.frames.size());
    for (std::size_t i = 0; i < decoded.frames.size(); ++i) {
        const int idx = decoded.indices[i];
        by_index.emplace(idx, preprocess_rgb_frame(std::move(decoded.frames[i]), budget, config,
                                                   control));
    }

    std::vector<PreparedVisionFrame> frames;
    frames.reserve(sampled.size());
    for (const int idx : sampled) {
        auto it = by_index.find(idx);
        if (it == by_index.end()) {
            // If video stream truncated early, clamp to last decoded frame.
            it = by_index.find(decoded.indices.back());
        }
        frames.push_back(it->second);
    }
    return frames;
}

} // namespace ninfer::models::gemma_embedding2
