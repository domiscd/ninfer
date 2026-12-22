#include "models/muse_glimmer/vision/control.h"

#include "models/muse_glimmer/frontend/prepared_prompt.h"

#include <algorithm>
#include <cmath>

namespace ninfer::models::muse_glimmer::vision {
namespace {

struct Axis {
    std::int32_t first, second;
    float left, right;
};

Axis source_coords(int index, int extent, int grid) {
    const float x        = (float(index) + .5F) * (float(grid) / extent) - .5F;
    const int first      = int(std::floor(x));
    const float fraction = x - first;
    // Half-pixel interpolation uses zero outside the learned table.
    return {std::max(0, first), std::min(first + 1, grid - 1), first < 0 ? 0.f : 1.f - fraction,
            first + 1 >= grid ? 0.f : fraction};
}

} // namespace

std::uint64_t patches_per_feature(const VisionConfig& c) noexcept {
    return std::uint64_t(c.merge_size) * c.merge_size;
}

std::vector<models::vision::Unit> units(std::span<const models::frontend::VisionItem> items,
                                        const VisionConfig& c) {
    std::vector<models::vision::Unit> out;
    for (std::size_t i = 0; i < items.size(); ++i) {
        const auto& item = items[i];
        const auto& g    = item.grid;
        if (g.temporal <= 0 ||
            (item.modality == models::frontend::Modality::Image && g.temporal != 1) ||
            g.height <= 0 || g.width <= 0 || c.merge_size != 2 || g.height % 2 || g.width % 2 ||
            item.token_spans.size() != std::size_t(g.temporal))
            throw std::invalid_argument(
                "Muse Glimmer requires one merge-aligned grid per temporal pair");
        const auto patches = dimension(std::uint64_t(g.height) * g.width);
        if (item.patch_count != std::uint64_t(patches) * g.temporal)
            throw std::invalid_argument("Muse Glimmer patch count differs from grid");
        for (std::uint32_t t = 0; t < item.token_spans.size(); ++t) {
            const auto& span = item.token_spans[t];
            if (span.count != patches / patches_per_feature(c) || span.begin > INT32_MAX)
                throw std::invalid_argument("Muse Glimmer token span differs from grid");
            out.push_back(
                {static_cast<std::uint32_t>(i), t, std::uint64_t(t) * patches,
                 static_cast<std::uint32_t>(patches), static_cast<std::uint32_t>(span.begin),
                 static_cast<std::uint32_t>(span.count), std::uint64_t(patches) * patches});
        }
    }
    return out;
}

EncoderBatch prepare_batch(const ExecutionInput& input, const models::vision::WindowPlan& plan) {
    EncoderBatch out;
    out.features = plan.features;
    const auto patches =
        dimension(std::uint64_t(plan.features) * patches_per_feature(input.config));
    out.cu_seqlens.push_back(0);
    out.window_seqlens.push_back(0);
    out.positions.reserve(2ULL * patches);
    out.pool_rows.reserve(patches);
    out.position_indices.reserve(patches);
    out.position_weights.reserve(patches);
    const int grid   = dimension(input.config.posemb_grid_size);
    const auto width = input.config.patch_width();

    // Stage rows in window order once. Full attention still sees one contiguous
    // segment per frame. The final channel shuffle restores raster order.
    for (const auto& placement : plan.placements) {
        const auto& unit = plan.units.at(placement.unit);
        const auto& g    = input.items.at(unit.item).grid;
        const auto data  = input.payloads.at(unit.item)->span().subspan(unit.patch_begin * width,
                                                                        unit.patches * width);
        std::vector<int> row(unit.patches);
        for (int y0 = 0; y0 < g.height; y0 += grid)
            for (int x0 = 0; x0 < g.width; x0 += grid) {
                const int end = std::min(x0 + grid, g.width);
                for (int y = y0; y < std::min(y0 + grid, g.height); ++y) {
                    const auto a = source_coords(y, g.height, grid);
                    out.patches.push_back(
                        data.subspan((y * g.width + x0) * width, (end - x0) * width));
                    for (int x = x0; x < end; ++x) {
                        const auto b         = source_coords(x, g.width, grid);
                        row[y * g.width + x] = extent(out.position_indices.size());
                        out.positions.push_back(x + 1);
                        out.positions.push_back(y + 1);
                        out.position_indices.push_back(
                            {a.first * grid + b.first, a.first * grid + b.second,
                             a.second * grid + b.first, a.second * grid + b.second});
                        out.position_weights.push_back({a.left * b.left, a.left * b.right,
                                                        a.right * b.left, a.right * b.right});
                    }
                }
                out.window_seqlens.push_back(dimension(out.position_indices.size()));
            }
        for (int y = 0; y < g.height; y += 2)
            for (int x = 0; x < g.width; x += 2)
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx)
                        out.pool_rows.push_back(row[(y + dy) * g.width + x + dx]);
        out.cu_seqlens.push_back(dimension(out.position_indices.size()));
    }
    return out;
}

std::shared_ptr<const ExecutionInput> prepare_input(const PreparedPromptData& prompt,
                                                    const VisionConfig& config,
                                                    std::uint32_t capacity) {
    if (prompt.media_payloads.size() != prompt.identity.media.size())
        throw std::invalid_argument("MuseGlimmer Vision input has incomplete media payloads");
    auto out      = std::make_shared<ExecutionInput>();
    out->config   = config;
    out->payloads = prompt.media_payloads;
    out->items.reserve(prompt.identity.media.size());
    for (const auto& media : prompt.identity.media) out->items.push_back(media.item);
    out->units = units(out->items, config);
    models::vision::validate_units(out->units, capacity, dimension(prompt.token_ids.size()));

    std::size_t patches = 0, features = 0;
    const auto width = config.patch_width();
    for (std::size_t i = 0; i < out->items.size(); ++i) {
        const auto& item    = out->items[i];
        const auto& payload = out->payloads[i];
        if (!payload || item.patch_begin != patches || payload->features_per_patch != width ||
            payload->span().size() != item.patch_count * width)
            throw std::invalid_argument("Muse Glimmer patch payload differs from its media grid");
        patches += item.patch_count;
        features += item.patch_count / patches_per_feature(config);
    }
    if (patches != prompt.prepare.raw_patches || features != prompt.prepare.vision_tokens)
        throw std::invalid_argument(
            "MuseGlimmer Vision metadata does not cover its prepared prompt");
    return out;
}

Work prepare_work(models::vision::WindowUse use, std::shared_ptr<const ExecutionInput> source) {
    Work out{std::move(use), {}};
    if (!out.window.produce) return out;
    if (!source) throw std::logic_error("MuseGlimmer Vision production has no prepared input");
    auto batch = prepare_batch(*source, *out.window.plan);
    out.input  = std::make_shared<WindowInput>(WindowInput{std::move(batch), std::move(source)});
    return out;
}

} // namespace ninfer::models::muse_glimmer::vision
