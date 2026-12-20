#include "models/muse_glimmer/frontend/processor.h"

#include "media/decode/decode.h"
#include "models/common/frontend/digest.h"
#include "models/muse_glimmer/frontend/resources.h"
#include "runtime/contract/request.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <limits>
#include <format>
#include <numbers>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace ninfer::models::muse_glimmer {
namespace {
namespace common = models::frontend;
using Clock      = std::chrono::steady_clock;

[[noreturn]] void budget(std::string message) {
    throw RequestError(RequestErrorKind::MediaBudgetExceeded, std::move(message));
}

std::size_t mul(std::size_t a, std::size_t b) {
    if (a && b > std::numeric_limits<std::size_t>::max() / a)
        budget("MuseGlimmer media geometry exceeds addressable capacity");
    return a * b;
}

std::uint16_t float_to_bf16(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}

media::decode::Policy decode_policy(const PreparationControl& control) {
    return {.checkpoint = [control] { common::check_preparation_control(control); }};
}

media::decode::VideoSelection sample_video(const OwnedMedia& source, const ProcessorConfig& c,
                                           const media::decode::Policy& policy) {
    media::decode::VideoSelection out;
    out.source       = media::decode::probe_video(source.bytes, policy);
    const auto total = out.source.total_frames;
    const double fps = out.source.fps > 0 ? out.source.fps : 24.;
    if (total < 1) throw RequestError(RequestErrorKind::InvalidMedia, "Video has no frames");
    int count =
        static_cast<int>(std::min({total * c.fps / fps, double(c.num_frames), double(total)}));
    count              = std::min(total, std::max(2, count / 2 * 2));
    out.minimum_frames = count;
    // torch.linspace uses the nearer endpoint for each half, then truncates to integer.
    const float step = count > 1 ? float(total - 1) / (count - 1) : 0.f;
    for (int i = 0; i < count; ++i)
        out.indices.push_back(
            int(i < count / 2 ? i * step : float(total - 1) - (count - i - 1) * step));
    return out;
}

// The official processor forms a Python set of four candidate grids. Equal aspect errors
// (especially square images) are resolved by the iteration order of that small set.
std::pair<int, int> smart_grid(int height, int width, int size, int cap) {
    double rows = double(height) / size, cols = double(width) / size;
    const double ratio = cols / rows;
    if (rows * cols > cap) {
        rows = std::sqrt(cap / ratio);
        cols = rows * ratio;
    }
    std::array<std::pair<int, int>, 8> slots{};
    for (const int r : {int(std::floor(rows)), int(std::ceil(rows))}) {
        for (const int c : {int(std::floor(cols)), int(std::ceil(cols))}) {
            std::uint64_t order = 2870177450012600261ULL;
            for (int axis : {r, c})
                order =
                    std::rotl(order + axis * 14029467366897019727ULL, 31) * 11400714785074694791ULL;
            order += 2ULL ^ (2870177450012600261ULL ^ 3527539ULL);
            auto perturb = order;
            auto i       = order & 7;
            const std::pair shape{r + 1, c + 1};
            while (slots[i].first && slots[i] != shape) {
                perturb >>= 5;
                i = (5 * i + perturb + 1) & 7;
            }
            slots[i] = shape;
        }
    }
    std::pair best{std::max(1, int(std::nearbyint(rows))), std::max(1, int(std::nearbyint(cols)))};
    auto error = std::numeric_limits<double>::infinity();
    for (const auto& [y, x] : slots) {
        const int r = y - 1, c = x - 1;
        if (r <= 0 || c <= 0 || std::int64_t(r) * c > cap) continue;
        const double cost = std::abs(double(r) / c - double(height) / width);
        if (cost < error) {
            error = cost;
            best  = {r, c};
        }
    }
    if (std::int64_t(best.first) * best.second > cap)
        budget("Muse Glimmer image aspect ratio exceeds the processor token budget");
    return best;
}

common::VisionItem inspect_one(const OwnedMedia& source, const ProcessorConfig& config,
                               const PreparationControl& control) {
    const auto policy = decode_policy(control);
    int height, width, frames = 1;
    int cap = config.max_image_tokens;
    common::VisionItem item;
    if (source.kind == MediaKind::Image) {
        const auto image = media::decode::inspect_image(source.bytes, policy);
        height           = image.height;
        width            = image.width;
        item.modality    = common::Modality::Image;
    } else {
        const auto selected = sample_video(source, config, policy);
        const auto video    = media::decode::inspect_video(source.bytes, policy, selected);
        height              = video.height;
        width               = video.width;
        cap                 = config.max_video_frame_tokens;
        frames              = (video.sampled_frames + 1) / 2;
        item.modality       = common::Modality::Video;
        const double fps    = video.fps > 0 ? video.fps : 24.;
        for (int i = 0; i < frames; ++i) item.timestamps.push_back(video.indices.at(2 * i) / fps);
    }
    const auto [rows, cols] = smart_grid(height, width, config.cell_height, cap);
    item.grid               = {frames, 2 * rows, 2 * cols};
    item.patch_count        = mul(frames, mul(item.grid.height, item.grid.width));
    return item;
}

// Separable antialiased Lanczos-3 with 22-bit coefficients and rounded uint8 passes.
struct Filter {
    int begin;
    std::vector<std::int32_t> weights;
};

std::vector<Filter> filters(int input, int output) {
    const double scale = double(input) / output;
    const double width = std::max(1., scale);
    const auto sinc    = [](double x) {
        if (x == 0.) return 1.;
        x *= std::numbers::pi;
        return std::sin(x) / x;
    };
    std::vector<Filter> result;
    result.reserve(output);
    for (int i = 0; i < output; ++i) {
        const double center = (i + .5) * scale;
        const int first     = std::max(0, int(center - 3 * width + .5));
        const int last      = std::min(input, int(center + 3 * width + .5));
        Filter f{first, {}};
        std::vector<double> coeff;
        double sum = 0.;
        for (int j = first; j < last; ++j) {
            const auto x = (j + .5 - center) / width;
            const auto w = std::abs(x) < 3. ? sinc(x) * sinc(x / 3.) : 0.;
            coeff.push_back(w);
            sum += w;
        }
        for (auto x : coeff) f.weights.push_back(std::int32_t(std::round(x / sum * (1 << 22))));
        result.push_back(std::move(f));
    }
    return result;
}

media::decode::Image resize(const media::decode::Image& image, int h, int w,
                            const PreparationControl& control) {
    const auto horizontal = filters(image.width, w);
    const auto vertical   = filters(image.height, h);
    media::decode::Image out{w, h, std::vector<std::uint8_t>(mul(h, w) * 3)};
    std::vector<std::uint8_t> row(3 * w);
    std::vector<std::int64_t> sums(3 * w);
    const auto pixel = [](std::int64_t v) {
        return static_cast<std::uint8_t>(std::clamp<std::int64_t>((v + (1 << 21)) >> 22, 0, 255));
    };
    int cached = -1;
    for (int y = 0; y < h; ++y) {
        common::check_preparation_control(control);
        std::fill(sums.begin(), sums.end(), 0);
        int sy = vertical[y].begin;
        for (const auto wy : vertical[y].weights) {
            if (cached != sy) {
                const auto* src = image.rgb.data() + std::size_t(sy) * image.width * 3;
                for (int x = 0; x < w; ++x) {
                    const auto& f = horizontal[x];
                    for (int c = 0; c < 3; ++c) {
                        std::int64_t v = 0;
                        int offset     = 3 * f.begin + c;
                        for (const auto wx : f.weights) {
                            v += std::int64_t(wx) * src[offset];
                            offset += 3;
                        }
                        row[3 * x + c] = pixel(v);
                    }
                }
                cached = sy;
            }
            for (int x = 0; x < 3 * w; ++x) sums[x] += std::int64_t(wy) * row[x];
            ++sy;
        }
        for (int x = 0; x < 3 * w; ++x) out.rgb[std::size_t(y) * w * 3 + x] = pixel(sums[x]);
    }
    return out;
}

common::PreparedMedia materialize(const OwnedMedia& source, const common::VisionItem& item,
                                  const ProcessorConfig& config,
                                  common::MediaPreprocessCache& cache,
                                  const PreparationControl& control) {
    const auto policy = decode_policy(control);
    auto payload = cache.allocate_payload(item.patch_count, config.features_per_patch(), control);
    std::vector<media::decode::Image> frames;
    if (source.kind == MediaKind::Image)
        frames.push_back(media::decode::decode_image(source.bytes, policy));
    else
        frames =
            media::decode::decode_video(source.bytes, policy, sample_video(source, config, policy))
                .frames;
    if (frames.empty() || (frames.size() + 1) / 2 != std::size_t(item.grid.temporal))
        throw RequestError(RequestErrorKind::InvalidMedia, "Muse Glimmer frame count changed");
    std::array<std::uint16_t, 256> lut;
    for (int v = 0; v < 256; ++v)
        lut[v] = float_to_bf16((v * float(config.rescale_factor) - .5F) * 2.F);
    const int p = config.native_patch_size;
    const int h = item.grid.height * p, w = item.grid.width * p;
    for (int t = 0; t < item.grid.temporal * 2; ++t) {
        const auto& src   = frames[std::min(std::size_t(t), frames.size() - 1)];
        const bool native = src.width == w && src.height == h;
        const auto scaled = native ? media::decode::Image{} : resize(src, h, w, control);
        const auto* rgb   = native ? src.rgb.data() : scaled.rgb.data();
        for (int by = 0; by < item.grid.height; ++by) {
            common::check_preparation_control(control);
            for (int bx = 0; bx < item.grid.width; ++bx) {
                const auto patch =
                    (std::size_t(t / 2) * item.grid.height + by) * item.grid.width + bx;
                auto* dst = payload->patches.get() + (patch * 2 + t % 2) * 3 * p * p;
                for (int channel = 0; channel < 3; ++channel)
                    for (int y = 0; y < p; ++y)
                        for (int x = 0; x < p; ++x)
                            *dst++ = lut[rgb[((by * p + y) * w + bx * p + x) * 3 + channel]];
            }
        }
    }
    return {item, std::move(payload)};
}

void validate_sources(std::span<const OwnedMedia* const> sources) {
    std::size_t bytes = 0;
    for (const auto* source : sources) {
        if (source->kind != MediaKind::Image && source->kind != MediaKind::Video)
            throw RequestError(RequestErrorKind::InvalidMedia,
                               "Muse Glimmer requires image or video media");
        if (source->bytes.size() > kMaximumPromptMediaBytes - bytes)
            budget("encoded MuseGlimmer prompt media exceeds the request byte budget");
        bytes += source->bytes.size();
    }
}

[[noreturn]] void decode_error(const media::decode::Error& error) {
    if (error.kind() == media::decode::ErrorKind::BudgetExceeded) budget(error.what());
    throw RequestError(RequestErrorKind::InvalidMedia, error.what());
}

} // namespace

Processor::Processor(ProcessorConfig config, const common::FrontendOptions& options)
    : config_(std::move(config)), max_context_(options.max_context),
      live_bytes_(options.media_live_bytes),
      cache_(std::make_shared<common::MediaPreprocessCache>(
          options.media_cache_bytes, options.media_live_bytes, options.media_preprocess_threads)) {
    digest_ = common::sha256(
        nlohmann::ordered_json::array({"muse_glimmer_1_5", config_.cell_height, config_.cell_width,
                                       config_.native_patch_size, config_.merge_size, config_.mean,
                                       config_.std, config_.image_token, config_.max_image_tokens,
                                       config_.max_video_frame_tokens, config_.temporal_patch_size,
                                       config_.fps, config_.num_frames})
            .dump());
}

std::vector<common::VisionItem> Processor::inspect(std::span<const OwnedMedia* const> sources,
                                                   const PreparationControl& control) const {
    validate_sources(sources);
    std::vector<common::VisionItem> result;
    std::size_t cursor = 0;
    try {
        for (const auto* source : sources) {
            auto item        = inspect_one(*source, config_, control);
            item.patch_begin = cursor;
            cursor += item.patch_count;
            result.push_back(std::move(item));
        }
    } catch (const media::decode::Error& error) { decode_error(error); }
    return result;
}

MediaCacheSummary Processor::media_cache_summary() const { return cache_->stats().public_stats(); }

ProcessedMedia Processor::prepare(std::span<const OwnedMedia* const> sources,
                                  common::PrepareStats& stats,
                                  const PreparationControl& control) const {
    validate_sources(sources);
    auto permit      = cache_->acquire_request(control);
    const auto start = Clock::now();
    std::vector<common::VisionItem> items(sources.size());
    std::vector<common::PendingMedia> pending;
    pending.reserve(sources.size());
    std::vector<std::optional<common::PendingMedia>> ready(sources.size());
    std::vector<common::MediaCacheKey> keys(sources.size());
    std::atomic<bool> stopped{false};
    const PreparationControl worker{.deadline     = control.deadline,
                                    .cancellation = CancellationView([&] {
                                        return stopped.load(std::memory_order_relaxed) ||
                                               control.cancellation.requested();
                                    })};
    ProcessedMedia output;
    common::MediaCacheRequestStats cache_stats;
    std::exception_ptr error;
    try {
        for (std::size_t i = 0; i < sources.size(); ++i) {
            const auto& source = *sources[i];
            keys[i]            = {
                common::sha256(source.bytes, [&] { common::check_preparation_control(control); }),
                source.kind == MediaKind::Image ? common::Modality::Image
                                                           : common::Modality::Video};
            ready[i] = cache_->find_ready(keys[i]);
            if (ready[i])
                items[i] = ready[i]->ready.item;
            else
                items[i] = inspect_one(source, config_, control);
            items[i].content_digest = keys[i].digest;
            stats.raw_patches += items[i].patch_count;
            stats.media_bytes += source.bytes.size();
            stats.vision_tokens =
                stats.raw_patches / (std::size_t(config_.merge_size) * config_.merge_size);
            stats.patch_bytes =
                mul(stats.raw_patches, mul(config_.features_per_patch(), sizeof(std::uint16_t)));
            if (stats.patch_bytes > live_bytes_)
                budget("MuseGlimmer request patches exceed media live-byte capacity");
            if (stats.vision_tokens > max_context_) {
                throw RequestError(
                    RequestErrorKind::ContextLengthExceeded,
                    runtime::context_length_error_message(stats.vision_tokens, max_context_, true));
            }
            const auto& g      = items[i].grid;
            const auto seq_len = mul(g.height, g.width);
            stats.attention_pairs += mul(g.temporal, mul(seq_len, seq_len));
        }
        for (std::size_t i = 0; i < sources.size(); ++i) {
            if (ready[i]) {
                pending.push_back(std::move(*ready[i]));
            } else {
                pending.push_back(cache_->begin_prepare(keys[i], worker, [&, i] {
                    return materialize(*sources[i], items[i], config_, *cache_, worker);
                }));
            }
        }
        std::size_t cursor = 0;
        for (const auto& entry : pending) {
            auto media             = cache_->await(entry, control, cache_stats);
            media.item.patch_begin = cursor;
            cursor += media.item.patch_count;
            output.items.push_back(std::move(media.item));
            output.payloads.push_back(std::move(media.payload));
        }
    } catch (...) { error = std::current_exception(); }
    if (error) {
        stopped.store(true, std::memory_order_relaxed);
        for (const auto& entry : pending) {
            try {
                common::MediaCacheRequestStats discarded;
                (void)cache_->await(entry, {}, discarded);
            } catch (...) {}
        }
        try {
            std::rethrow_exception(error);
        } catch (const media::decode::Error& caught) { decode_error(caught); }
    }
    stats.media_items              = sources.size();
    stats.media_preprocess_seconds = std::chrono::duration<double>(Clock::now() - start).count();
    stats.media_preprocess_work_seconds = cache_stats.build_seconds;
    stats.media_cache_hits              = cache_stats.hits;
    stats.media_cache_misses            = cache_stats.misses;
    stats.media_singleflight_waits      = cache_stats.singleflight_waits;
    stats.built_patch_bytes             = cache_stats.built_patch_bytes;
    stats.reused_patch_bytes            = cache_stats.reused_patch_bytes;
    return output;
}

std::vector<std::vector<text::ByteSpan>> expand_media(RenderedChat& chat,
                                                      PromptBoundaries& boundaries,
                                                      std::span<const common::VisionItem> items,
                                                      std::uint32_t merge_size,
                                                      std::string_view image_token) {
    if (items.size() != chat.media.size())
        throw std::logic_error("MuseGlimmer media placeholder count mismatch");
    std::vector<std::vector<text::ByteSpan>> spans(items.size());
    std::string expanded;

    struct Edit {
        text::ByteSpan before;
        text::ByteSpan after;
    };

    std::vector<Edit> edits;
    std::size_t cursor = 0;

    for (std::size_t i = 0; i < items.size(); ++i) {
        const auto old = chat.media[i].bytes;
        expanded.append(chat.output.text, cursor, old.begin - cursor);
        const auto after_begin = expanded.size();
        const auto& item       = items[i];
        const bool video       = item.modality == common::Modality::Video;
        expanded.append(video ? "<|vid_start|>" : "<|image_start|>");
        const auto tokens = std::size_t(item.grid.height) * item.grid.width /
                            (std::size_t(merge_size) * merge_size);
        for (int frame = 0; frame < item.grid.temporal; ++frame) {
            if (video) {
                if (frame) expanded.append("<|vid_frame_separator|>");
                expanded.append(std::format("Time: {:.1f}s", item.timestamps.at(frame)));
            }
            const auto pad_begin = expanded.size();
            for (std::size_t t = 0; t < tokens; ++t)
                expanded.append(video ? kVideoToken : image_token);
            spans[i].push_back({pad_begin, expanded.size()});
        }
        expanded.append(video ? "<|vid_end|>" : "<|image_end|>");
        edits.push_back({old, {after_begin, expanded.size()}});
        cursor = old.end;
    }
    expanded.append(chat.output.text, cursor, std::string::npos);

    const auto map = [&](std::size_t position) {
        std::size_t old_end = 0, new_end = 0;
        for (const auto& edit : edits) {
            if (position <= edit.before.begin) break;
            if (position < edit.before.end)
                throw std::logic_error("MuseGlimmer boundary lies inside a media placeholder");
            old_end = edit.before.end;
            new_end = edit.after.end;
        }
        return new_end + (position - old_end);
    };
    for (auto& span : chat.output.literal_spans) span = {map(span.begin), map(span.end)};
    for (auto& region : chat.output.regions) {
        region.begin = map(region.begin);
        region.end   = map(region.end);
    }
    for (auto& bm : chat.output.boundary_mappings) bm.offset = map(bm.offset);
    for (auto& v : boundaries.semantic) v = map(v);
    for (auto& v : boundaries.structural) v = map(v);
    for (auto& v : boundaries.markers)
        if (v) *v = map(*v);
    if (boundaries.rewrite) boundaries.rewrite->frontier = map(boundaries.rewrite->frontier);
    for (std::size_t i = 0; i < edits.size(); ++i) chat.media[i].bytes = edits[i].after;
    chat.output.text = std::move(expanded);
    return spans;
}

} // namespace ninfer::models::muse_glimmer
