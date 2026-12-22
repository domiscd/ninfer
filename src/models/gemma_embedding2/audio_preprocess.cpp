#include "models/gemma_embedding2/audio_preprocess.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::gemma_embedding2 {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

std::uint16_t fp32_to_bf16_rn(float v) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
    if ((bits & 0x7F800000U) == 0x7F800000U && (bits & 0x007FFFFFU) != 0U) {
        return static_cast<std::uint16_t>((bits >> 16U) | 0x0040U);
    }
    const std::uint32_t rounding = 0x00007FFFU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>((bits + rounding) >> 16U);
}

void check_cancelled(const PreparationControl& control) {
    if (control.cancellation.requested()) {
        throw RequestError(RequestErrorKind::Cancelled, "audio preprocessing cancelled");
    }
}

double hz_to_mel_htk(double freq_hz) noexcept {
    return 2595.0 * std::log10(1.0 + freq_hz / 700.0);
}

double mel_to_hz_htk(double mel) noexcept {
    return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
}

void build_tables(AudioProcessorConfig& cfg) {
    if (cfg.sampling_rate <= 0 || cfg.feature_size <= 0 || cfg.frame_length <= 0 ||
        cfg.hop_length <= 0 || cfg.fft_length < cfg.frame_length ||
        (cfg.fft_length & (cfg.fft_length - 1)) != 0) {
        throw std::invalid_argument("invalid Gemma4AudioFeatureExtractor configuration");
    }

    // Periodic Hann window: w[n] = 0.5 - 0.5 * cos(2*pi*n / frame_length) for n=0..frame_length-1.
    // Matches numpy np.hanning(frame_length + 1)[:-1].astype(np.float32).
    cfg.hann_window.resize(static_cast<std::size_t>(cfg.frame_length));
    const double denom = static_cast<double>(cfg.frame_length);
    for (std::int32_t n = 0; n < cfg.frame_length; ++n) {
        const double w = 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(n) / denom);
        cfg.hann_window[static_cast<std::size_t>(n)] = static_cast<float>(w);
    }

    // HTK triangular mel filterbank (norm=None, triangularize_in_mel_space=False).
    const std::int32_t fft_bins = cfg.fft_length / 2 + 1;
    const std::int32_t num_mels = cfg.feature_size;
    const double mel_min        = hz_to_mel_htk(cfg.min_frequency);
    const double mel_max        = hz_to_mel_htk(cfg.max_frequency);
    const std::int32_t n_pts    = num_mels + 2;

    std::vector<double> filter_freqs(static_cast<std::size_t>(n_pts));
    for (std::int32_t i = 0; i < n_pts; ++i) {
        const double mel =
            mel_min + (mel_max - mel_min) * (static_cast<double>(i) / static_cast<double>(n_pts - 1));
        filter_freqs[static_cast<std::size_t>(i)] = mel_to_hz_htk(mel);
    }

    std::vector<double> fft_freqs(static_cast<std::size_t>(fft_bins));
    const double nyquist = 0.5 * static_cast<double>(cfg.sampling_rate);
    for (std::int32_t b = 0; b < fft_bins; ++b) {
        fft_freqs[static_cast<std::size_t>(b)] =
            static_cast<double>(b) * nyquist / static_cast<double>(fft_bins - 1);
    }

    cfg.mel_filterbank.assign(
        static_cast<std::size_t>(num_mels) * static_cast<std::size_t>(fft_bins), 0.0f);
    cfg.mel_bin_start.assign(static_cast<std::size_t>(num_mels), fft_bins);
    cfg.mel_bin_end.assign(static_cast<std::size_t>(num_mels), 0);

    for (std::int32_t m = 0; m < num_mels; ++m) {
        const double f_left   = filter_freqs[static_cast<std::size_t>(m)];
        const double f_center = filter_freqs[static_cast<std::size_t>(m + 1)];
        const double f_right  = filter_freqs[static_cast<std::size_t>(m + 2)];
        const double up_den   = f_center - f_left;
        const double down_den = f_right - f_center;
        for (std::int32_t b = 0; b < fft_bins; ++b) {
            const double f     = fft_freqs[static_cast<std::size_t>(b)];
            const double up    = (up_den > 0.0) ? ((f - f_left) / up_den) : 0.0;
            const double down  = (down_den > 0.0) ? ((f_right - f) / down_den) : 0.0;
            const double weight = std::max(0.0, std::min(up, down));
            if (weight > 0.0) {
                const float wf = static_cast<float>(weight);
                cfg.mel_filterbank[static_cast<std::size_t>(m) * fft_bins + b] = wf;
                if (b < cfg.mel_bin_start[static_cast<std::size_t>(m)]) {
                    cfg.mel_bin_start[static_cast<std::size_t>(m)] = b;
                }
                if (b + 1 > cfg.mel_bin_end[static_cast<std::size_t>(m)]) {
                    cfg.mel_bin_end[static_cast<std::size_t>(m)] = b + 1;
                }
            }
        }
    }
}

// In-place radix-2 Cooley-Tukey forward FFT in FP64 (size N must be power of 2).
void fft_radix2_inplace(std::vector<double>& re, std::vector<double>& im) {
    const std::size_t n = re.size();
    // Bit-reversal permutation.
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1U;
        for (; (j & bit) != 0U; bit >>= 1U) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (std::size_t len = 2; len <= n; len <<= 1U) {
        const double angle = -2.0 * kPi / static_cast<double>(len);
        const double wlen_re = std::cos(angle);
        const double wlen_im = std::sin(angle);
        const std::size_t half = len >> 1U;
        for (std::size_t i = 0; i < n; i += len) {
            double w_re = 1.0;
            double w_im = 0.0;
            for (std::size_t j = 0; j < half; ++j) {
                const std::size_t u = i + j;
                const std::size_t v = u + half;
                const double t_re   = re[v] * w_re - im[v] * w_im;
                const double t_im   = re[v] * w_im + im[v] * w_re;
                re[v]               = re[u] - t_re;
                im[v]               = im[u] - t_im;
                re[u] += t_re;
                im[u] += t_im;
                const double next_re = w_re * wlen_re - w_im * wlen_im;
                w_im                 = w_re * wlen_im + w_im * wlen_re;
                w_re                 = next_re;
            }
        }
    }
}

} // namespace

AudioProcessorConfig parse_audio_processor_config(std::string_view preprocessor_config_json,
                                                  const AudioConfig& audio_config) {
    AudioProcessorConfig cfg{};
    cfg.feature_size = static_cast<std::int32_t>(audio_config.feature_size);

    if (!preprocessor_config_json.empty()) {
        const auto parsed = nlohmann::json::parse(preprocessor_config_json, nullptr, false);
        if (parsed.is_object()) {
            const auto& fe = parsed.contains("feature_extractor") &&
                                     parsed.at("feature_extractor").is_object()
                                 ? parsed.at("feature_extractor")
                                 : parsed;
            if (fe.contains("sampling_rate") && fe.at("sampling_rate").is_number_integer()) {
                cfg.sampling_rate = fe.at("sampling_rate").get<std::int32_t>();
            }
            if (fe.contains("feature_size") && fe.at("feature_size").is_number_integer()) {
                cfg.feature_size = fe.at("feature_size").get<std::int32_t>();
            }
            if (fe.contains("frame_length") && fe.at("frame_length").is_number_integer()) {
                cfg.frame_length = fe.at("frame_length").get<std::int32_t>();
            }
            if (fe.contains("hop_length") && fe.at("hop_length").is_number_integer()) {
                cfg.hop_length = fe.at("hop_length").get<std::int32_t>();
            }
            if (fe.contains("fft_length") && fe.at("fft_length").is_number_integer()) {
                cfg.fft_length = fe.at("fft_length").get<std::int32_t>();
            }
            if (fe.contains("min_frequency") && fe.at("min_frequency").is_number()) {
                cfg.min_frequency = fe.at("min_frequency").get<double>();
            }
            if (fe.contains("max_frequency") && fe.at("max_frequency").is_number()) {
                cfg.max_frequency = fe.at("max_frequency").get<double>();
            }
            if (fe.contains("mel_floor") && fe.at("mel_floor").is_number()) {
                cfg.mel_floor = fe.at("mel_floor").get<double>();
            }
            if (fe.contains("preemphasis") && fe.at("preemphasis").is_number()) {
                cfg.preemphasis = fe.at("preemphasis").get<double>();
            }
            if (fe.contains("input_scale_factor") && fe.at("input_scale_factor").is_number()) {
                cfg.input_scale_factor = fe.at("input_scale_factor").get<double>();
            }
        }
    }

    build_tables(cfg);
    return cfg;
}

PreparedAudioClip extract_log_mel_spectrogram(std::span<const float> pcm_mono,
                                              const AudioProcessorConfig& config,
                                              const PreparationControl& control) {
    check_cancelled(control);
    if (config.hann_window.size() != static_cast<std::size_t>(config.frame_length)) {
        throw std::invalid_argument("AudioProcessorConfig tables are not initialized");
    }

    // Semicausal left zero-pad: pad_left = frame_length / 2 (= 160).
    // CRITICAL HF unfold formula: frame_size_for_unfold = frame_length + 1 (= 321)!
    const std::size_t pad_left              = static_cast<std::size_t>(config.frame_length / 2);
    const std::size_t frame_size_for_unfold = static_cast<std::size_t>(config.frame_length + 1);
    const std::size_t hop                   = static_cast<std::size_t>(config.hop_length);
    const std::size_t padded_len            = pcm_mono.size() + pad_left;

    if (padded_len < frame_size_for_unfold) {
        throw RequestError(RequestErrorKind::InvalidMedia,
                           "audio clip is too short to produce any mel frames");
    }

    const std::size_t t_mel_sz = (padded_len - frame_size_for_unfold) / hop + 1U;
    if (t_mel_sz == 0 ||
        t_mel_sz > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                           "audio clip mel frame count exceeds supported range");
    }
    const auto t_mel  = static_cast<std::int32_t>(t_mel_sz);
    const auto t_1    = (t_mel + 1) / 2;
    const auto t_2    = (t_1 + 1) / 2;
    const auto n_mels = config.feature_size;
    const auto n_fft  = static_cast<std::size_t>(config.fft_length);
    const auto n_bins = static_cast<std::int32_t>(n_fft / 2U + 1U);

    PreparedAudioClip out;
    out.feature_size = n_mels;
    out.mel_frames   = t_mel;
    out.soft_tokens  = t_2;
    out.mel_bf16.resize(static_cast<std::size_t>(t_mel) * static_cast<std::size_t>(n_mels));

    std::vector<double> re(n_fft, 0.0);
    std::vector<double> im(n_fft, 0.0);
    std::vector<float> mag(static_cast<std::size_t>(n_bins), 0.0f);

    const auto read_padded = [&](std::size_t idx) -> double {
        if (idx < pad_left) { return 0.0; }
        return static_cast<double>(pcm_mono[idx - pad_left]) * config.input_scale_factor;
    };

    const bool use_preemphasis = (config.preemphasis != 0.0);
    for (std::int32_t t = 0; t < t_mel; ++t) {
        if ((t & 255) == 0) { check_cancelled(control); }
        const std::size_t base = static_cast<std::size_t>(t) * hop;
        for (std::int32_t n = 0; n < config.frame_length; ++n) {
            const double sample =
                use_preemphasis
                    ? (read_padded(base + static_cast<std::size_t>(n) + 1U) -
                       config.preemphasis * read_padded(base + static_cast<std::size_t>(n)))
                    : read_padded(base + static_cast<std::size_t>(n));
            re[static_cast<std::size_t>(n)] =
                sample * static_cast<double>(config.hann_window[static_cast<std::size_t>(n)]);
            im[static_cast<std::size_t>(n)] = 0.0;
        }
        for (std::size_t n = static_cast<std::size_t>(config.frame_length); n < n_fft; ++n) {
            re[n] = 0.0;
            im[n] = 0.0;
        }

        fft_radix2_inplace(re, im);

        // Magnitude spectrum |rfft| (NOT power!).
        for (std::int32_t b = 0; b < n_bins; ++b) {
            const double r = re[static_cast<std::size_t>(b)];
            const double i = im[static_cast<std::size_t>(b)];
            mag[static_cast<std::size_t>(b)] = static_cast<float>(std::sqrt(r * r + i * i));
        }

        std::uint16_t* dst_col = out.mel_bf16.data() + static_cast<std::size_t>(t) * n_mels;
        for (std::int32_t m = 0; m < n_mels; ++m) {
            const std::int32_t b0 = config.mel_bin_start[static_cast<std::size_t>(m)];
            const std::int32_t b1 = config.mel_bin_end[static_cast<std::size_t>(m)];
            const float* frow =
                config.mel_filterbank.data() + static_cast<std::size_t>(m) * n_bins;
            double energy = 0.0;
            for (std::int32_t b = b0; b < b1; ++b) {
                energy += static_cast<double>(mag[static_cast<std::size_t>(b)]) *
                          static_cast<double>(frow[b]);
            }
            const float log_mel = static_cast<float>(std::log(energy + config.mel_floor));
            dst_col[m]          = fp32_to_bf16_rn(log_mel);
        }
    }

    return out;
}

PreparedAudioClip preprocess_audio_bytes(std::span<const std::uint8_t> bytes,
                                         const AudioProcessorConfig& config,
                                         const PreparationControl& control) {
    check_cancelled(control);
    media::decode::Policy policy{};
    policy.max_bytes = ninfer::kMaximumPromptMediaBytes;
    policy.checkpoint = [&] { check_cancelled(control); };

    media::decode::Audio decoded;
    try {
        decoded = media::decode::decode_audio_mono_16k(bytes, policy, config.sampling_rate);
    } catch (const media::decode::Error& err) {
        const auto kind = (err.kind() == media::decode::ErrorKind::BudgetExceeded)
                              ? RequestErrorKind::MediaBudgetExceeded
                              : RequestErrorKind::InvalidMedia;
        throw RequestError(kind, err.what());
    }
    return extract_log_mel_spectrogram(decoded.pcm, config, control);
}

} // namespace ninfer::models::gemma_embedding2
