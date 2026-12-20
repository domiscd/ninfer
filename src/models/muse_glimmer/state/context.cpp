#include "models/muse_glimmer/state/context.h"

#include "models/muse_glimmer/execution/profile.h"

#include <stdexcept>

namespace ninfer::models::muse_glimmer {

StateLayout plan_state(const execution::ModelProfile& profile, KvCacheStorage swa_storage) {
    const auto& c = profile.config.text;
    StateImageBuilder b;
    StateLayout out;
    out.hidden = b.add(DType::BF16, {dimension(c.hidden)}, 1, "Main final hidden");
    if (c.swa_layers) {
        out.swa             = plan_cyclic_kv_cache(b, c.swa_layers, c.sliding_window,
                                                   dimension(c.full_attention.kv_heads),
                                                   dimension(c.full_attention.head_dim), swa_storage);
        out.persistent_copy = out.swa->group;
    }
    if (profile.config.dflash2) {
        const auto& d       = *profile.config.dflash2;
        out.dflash2_swa     = plan_cyclic_kv_cache(b, d.num_hidden_layers, *d.sliding_window,
                                                   dimension(d.attention.num_key_value_heads),
                                                   dimension(d.attention.head_dim));
        out.persistent_copy = b.group(out.swa->k, out.dflash2_swa->v);
    }
    out.image = b.finish();
    return out;
}

StatePlacement describe_state(const StateLayout& s) {
    return {{s.image.image_bytes, s.image.alignment}, s.persistent_copy};
}

CacheLayout plan_cache(LayoutBuilder& builder, const AttentionGeometry& attn, std::uint32_t layers,
                       std::uint32_t max_context, std::uint32_t rows, KvCacheStorage storage) {
    if (!layers)
        throw std::invalid_argument("MuseGlimmer PagedKV cache requires at least one layer");
    const auto head_dim = dimension(attn.head_dim);
    const auto kv_heads = dimension(attn.kv_heads);
    const auto schema   = paged_kv_storage_layout(storage, head_dim);
    KVPageGeometry geometry;
    for (std::uint32_t i = 0; i < layers; ++i) {
        geometry.planes.push_back(
            {schema.key.data_dtype, schema.key.data_leading_extent, kv_heads, 256, 1});
        geometry.planes.push_back(
            {schema.value.data_dtype, schema.value.data_leading_extent, kv_heads, 256, 1});
        if (schema.key.has_scale()) {
            geometry.planes.push_back(
                {schema.key.scale_dtype, schema.key.scale_leading_extent, kv_heads, 256, 1});
        }
        if (schema.value.has_scale()) {
            geometry.planes.push_back(
                {schema.value.scale_dtype, schema.value.scale_leading_extent, kv_heads, 256, 1});
        }
    }
    const auto page   = plan_kv_page_layout(geometry);
    const auto tokens = page.geometry.page_tokens;
    return {page,
            plan_kv_execution_tables(builder, {(max_context - 1U) / tokens + 1U, dimension(rows)}),
            schema,
            layers,
            head_dim,
            kv_heads};
}

StateViews::StateViews(MemorySpan backing, const StateLayout& layout)
    : layout_(layout), image_(backing, layout.image) {
    if (layout_.swa) swa_.emplace(image_, *layout_.swa);
    if (layout_.dflash2_swa) dflash2_swa_.emplace(image_, *layout_.dflash2_swa);
}

StateFieldView StateViews::hidden(const Tensor& offsets) const {
    return image_.field(layout_.hidden, offsets);
}

Tensor StateViews::hidden(std::int64_t offset) const {
    return image_.tensor(layout_.hidden, offset);
}

CyclicKVCacheLayerView StateViews::swa_layer(std::uint32_t slot, const Tensor& offsets) const {
    return swa_.value().layer_view(slot, offsets);
}

CyclicKVCacheLayerView StateViews::dflash2_swa_layer(std::uint32_t slot,
                                                     const Tensor& offsets) const {
    return dflash2_swa_.value().layer_view(slot, offsets);
}

CacheViews::CacheViews(MemorySpan context, MemorySpan fixed, const CacheLayout& layout)
    : layout_(layout), context_(context),
      tables_(fixed, layout.tables, context, layout.page.page_bytes) {}

PagedKVBatchLayerView CacheViews::layer(std::uint32_t layer) const {
    if (layer >= layout_.layers) throw std::out_of_range("MuseGlimmer PagedKV cache layer");
    const auto& s   = layout_.storage;
    const auto base = layer * s.planes_per_layer();
    const PagedRecordView records{context_, tables_.matrix(), layout_.page.geometry.page_tokens};
    const auto plane = [&](std::uint32_t index) {
        return PagedPlaneView{records, layout_.page.planes.at(index)};
    };
    return {plane(base),
            plane(base + 1U),
            s.key.has_scale() ? plane(base + 2U) : PagedPlaneView{},
            s.value.has_scale() ? plane(base + 2U + std::uint32_t(s.key.has_scale()))
                                : PagedPlaneView{},
            layout_.head_dim,
            layout_.kv_heads,
            s.storage};
}

std::vector<context::RecordRangeCopy> state_conversion(std::span<const StatePlacement> states,
                                                       std::uint32_t from, std::uint32_t to) {
    if (from >= states.size() || to >= states.size())
        throw std::out_of_range("MuseGlimmer State conversion owner is outside its rank group");
    return {{from, to, 0, 0, states[from].image.bytes}};
}

context::HistoryCopyLayout history_conversion(const KVPageLayout& cache, std::uint32_t from,
                                              std::uint32_t to, std::uint32_t tail) {
    context::HistoryCopyLayout out;
    out.full_page.push_back({from, to, 0, 0, cache.page_bytes});
    out.partial_columns = tail;
    for (const auto& plane : cache.planes) {
        const auto bytes = (tail / plane.geometry.tokens_per_row) * plane.row_stride_bytes();
        if (!bytes) continue;
        for (std::int32_t head = 0; head < plane.geometry.head_extent; ++head) {
            const auto offset = plane.tensor.region.offset + head * plane.head_stride_bytes;
            out.partial_page.push_back({from, to, offset, offset, bytes});
        }
    }
    return out;
}

} // namespace ninfer::models::muse_glimmer
