#pragma once

#include "media/decode/decode.h"
#include "models/gemma_embedding2/config.h"
#include "ninfer/types.h"

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::models::gemma_embedding2 {

struct AudioProcessorConfig {
    std::int32_t sampling_rate   = 16000;
    std::int32_t feature_size    = 128;
    std::int32_t frame_length    = 320;
    std::int32_t hop_length      = 160;
    std::int32_t fft_length      = 512;
    double min_frequency         = 0.0;
    double max_frequency         = 8000.0;
    double mel_floor             = 0.001;
    double preemphasis           = 0.0;
    double input_scale_factor    = 1.0;

    // Precomputed periodic Hann window [frame_length] and HTK mel filterbank [fft_bins, feature_size].
    std::vector<float> hann_window;
    std::vector<float> mel_filterbank; // row-major [feature_size, fft_bins] for contiguous dot product
    std::vector<std::int32_t> mel_bin_start;
    std::vector<std::int32_t> mel_bin_end;
};

// One preprocessed audio clip ready for the gemma4_audio Conformer encoder.
//   mel_bf16: column-major BF16 [feature_size=128, mel_frames] (natural log(mel + 0.001)).
struct PreparedAudioClip {
    std::int32_t feature_size = 0;
    std::int32_t mel_frames   = 0;
    std::int32_t soft_tokens  = 0;
    std::vector<std::uint16_t> mel_bf16;
};

// All preprocessed audio clips and their exact token splice positions for one sequence.
struct PreparedSequenceAudio {
    std::vector<PreparedAudioClip> clips;
    // Token indices within this sequence's TokenId vector where soft audio embeddings replace
    // the <|audio|> placeholder tokens. Length equals sum(clip.soft_tokens).
    std::vector<std::int32_t> splice_token_positions;

    [[nodiscard]] bool empty() const noexcept { return clips.empty(); }
};

[[nodiscard]] AudioProcessorConfig
parse_audio_processor_config(std::string_view preprocessor_config_json,
                             const AudioConfig& audio_config);

// Compute exact Gemma4AudioFeatureExtractor log-mel spectrogram from a 16 kHz mono FP32 waveform.
[[nodiscard]] PreparedAudioClip
extract_log_mel_spectrogram(std::span<const float> pcm_mono, const AudioProcessorConfig& config,
                            const PreparationControl& control = {});

// Decode and preprocess an encoded audio payload (WAV/MP3/OGG/FLAC/M4A/Opus/WebM).
[[nodiscard]] PreparedAudioClip
preprocess_audio_bytes(std::span<const std::uint8_t> bytes, const AudioProcessorConfig& config,
                       const PreparationControl& control = {});

} // namespace ninfer::models::gemma_embedding2
