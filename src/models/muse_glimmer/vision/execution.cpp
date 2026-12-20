#include "models/muse_glimmer/vision/execution.h"

#include "core/layout.h"
#include "core/transfer.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gelu.h"
#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/add_bias.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/vision_patch.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/softmax_attention.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ninfer::models::muse_glimmer::vision {
namespace {

struct MetadataLayout {
    TensorRegion positions, segments, windows, pool_rows, position_indices, position_weights;
};

struct Layout {
    MetadataLayout device_metadata, host_metadata;
    LayoutRegion x, y, transient, scratch;
    TensorRegion host_patches;
    std::size_t device_bytes, host_bytes;
};

MetadataLayout metadata_layout(LayoutBuilder& b, int patches, int segments, int windows) {
    return {b.add_tensor(DType::I32, {2, patches}, 256, "Vision RoPE coordinates"),
            b.add_tensor(DType::I32, {segments + 1}, 256, "Vision segment offsets"),
            b.add_tensor(DType::I32, {windows + 1}, 256, "Vision window offsets"),
            b.add_tensor(DType::I32, {4, patches / 4}, 256, "Vision spatial merge rows"),
            b.add_tensor(DType::I32, {4, patches}, 256, "Vision interpolation indices"),
            b.add_tensor(DType::FP32, {4, patches}, 256, "Vision interpolation weights")};
}

ops::AttentionHeadGeometry attention_geometry(const VisionConfig& c) {
    return {dimension(c.head_dim), dimension(c.heads), dimension(c.heads)};
}

template <class Projections>
Layout layout(const VisionConfig& c, const Projections& p, int features, int segments,
              int windows) {
    const auto patches = dimension(std::uint64_t(features) * patches_per_feature(c));
    const auto h       = dimension(c.hidden);
    const auto width   = dimension(c.patch_width());
    const auto bf16    = [](std::uint64_t rows, int columns) {
        return Tensor::metadata(DType::BF16, {dimension(rows), columns}).bytes();
    };
    const auto projection = [](const auto& weight, int columns) {
        const auto w = ops::linear_profile(weight);
        return ops::linear_workspace_capacity_bytes(w.qtype, w.n, w.k, w.policy, 1, columns);
    };
    auto scratch =
        std::max({projection(p.patch, patches), projection(p.adapter_in, features),
                  projection(p.adapter_out, features), projection(p.projection, features),
                  ops::packed_softmax_attention_workspace_capacity_bytes(attention_geometry(c), 1,
                                                                         patches, 1, windows)});
    for (const auto& layer : p.layers)
        for (const auto* w : {&layer.qkv, &layer.output, &layer.fc1, &layer.fc2})
            scratch = std::max(scratch, projection(*w, patches));
    Layout out{};
    LayoutBuilder device, host;
    out.device_metadata = metadata_layout(device, patches, segments, windows);
    out.host_metadata   = metadata_layout(host, patches, segments, windows);
    out.host_patches = host.add_tensor(DType::BF16, {width, patches}, 256, "Vision input patches");
    out.x            = device.add(bf16(h, patches), 256, "Vision normalized inputs");
    out.y            = device.add(bf16(h, patches), 256, "Vision residual");
    out.transient    = device.add(
        std::max({bf16(width, patches), bf16(6ULL * h, patches),
                     bf16(std::uint64_t(c.intermediate) + h, patches), bf16(c.text_hidden, features)}),
        256, "Vision input, projections or spatial merge");
    out.scratch      = device.add(std::max<std::size_t>(1, scratch), 256, "Vision op scratch");
    out.device_bytes = device.finish(256);
    out.host_bytes   = host.finish(256);
    return out;
}

MemorySpan bytes(const Tensor& t) { return {t.data, t.bytes(), t.device}; }

void upload(const void* source, const TensorRegion& device, const TensorRegion& host,
            MemorySpan backing, MemorySpan staging, CudaExecutionView cuda) {
    const auto pinned = host.region.bind(staging);
    std::memcpy(pinned.data, source, pinned.bytes);
    copy_bytes_async(device.region.bind(backing), pinned, cuda);
}

} // namespace

models::vision::Capacity plan_resources(const VisionConfig& c, const execution::VisionProfile& p,
                                        std::uint32_t maximum, std::size_t budget) {
    return models::vision::plan_capacity(
        budget, maximum, dimension(c.text_hidden), [&](std::uint32_t features) {
            // Every temporal pair and every 32x32 window has at least one merged feature.
            const auto l =
                layout(c, p, dimension(features), dimension(features), dimension(features));
            return models::vision::EncoderMemory{l.device_bytes, l.host_bytes};
        });
}

std::size_t encode(const VisionConfig& c, const execution::VisionParameters& p,
                   const EncoderBatch& input, Tensor& output, MemorySpan backing,
                   MemorySpan staging, CudaExecutionView cuda) {
    const auto f        = dimension(input.features);
    const int n         = dimension(std::uint64_t(f) * patches_per_feature(c));
    const int h         = dimension(c.hidden);
    const auto segments = [n, f](const auto& offsets) {
        if (offsets.size() < 2 || offsets.size() > std::size_t(f) + 1 || offsets.front() != 0 ||
            offsets.back() != n ||
            std::adjacent_find(offsets.begin(), offsets.end(), std::greater_equal<int>{}) !=
                offsets.end())
            throw std::invalid_argument("Muse Glimmer Vision offsets differ from patch count");
        return dimension(offsets.size() - 1);
    };
    const auto s = segments(input.cu_seqlens), w = segments(input.window_seqlens);
    if (s > w || input.positions.size() != 2ULL * n ||
        input.position_indices.size() != std::size_t(n) ||
        input.position_weights.size() != std::size_t(n) || input.pool_rows.size() != std::size_t(n))
        throw std::invalid_argument(
            "Muse Glimmer Vision metadata does not cover its packed tokens");
    if (output.dtype != DType::BF16 || output.ne[0] != dimension(c.text_hidden) ||
        output.ne[1] != f || output.ne[2] != 1 || output.ne[3] != 1 || !output.is_contiguous() ||
        output.device != cuda.device() || backing.device != cuda.device() ||
        staging.device != Device::cpu() || !staging.host_pinned || p.layers.size() != c.depth ||
        p.layers.empty())
        throw std::invalid_argument(
            "MuseGlimmer Vision operands differ from the prepared geometry");
    const auto base = reinterpret_cast<std::uintptr_t>(backing.data);
    const auto dst  = reinterpret_cast<std::uintptr_t>(output.data);
    if (dst < base + backing.bytes && base < dst + output.bytes())
        throw std::invalid_argument("MuseGlimmer Vision output overlaps encoder workspace");

    const auto l = layout(c, p, f, s, w);
    if (backing.bytes < l.device_bytes || staging.bytes < l.host_bytes)
        throw std::invalid_argument("MuseGlimmer Vision workspace or staging is too small");

    const auto transient = l.transient.bind(backing);
    const auto matrix    = [&](int rows, int columns, std::size_t begin = 0) {
        return Tensor(transient.subspan(begin, transient.bytes - begin), DType::BF16,
                         {rows, columns});
    };
    auto patches              = matrix(dimension(c.patch_width()), n);
    const auto pinned_patches = l.host_patches.region.bind(staging);
    auto* patch_dst           = static_cast<std::byte*>(pinned_patches.data);
    auto remaining            = pinned_patches.bytes;
    for (const auto part : input.patches) {
        if (part.size_bytes() > remaining)
            throw std::invalid_argument("Muse Glimmer Vision input exceeds its grid");
        remaining -= part.size_bytes();
        std::memcpy(patch_dst, part.data(), part.size_bytes());
        patch_dst += part.size_bytes();
    }
    if (remaining) throw std::invalid_argument("Muse Glimmer Vision input is incomplete");
    copy_bytes_async(bytes(patches), pinned_patches, cuda);
    const auto& d = l.device_metadata;
    const auto& a = l.host_metadata;
    upload(input.positions.data(), d.positions, a.positions, backing, staging, cuda);
    upload(input.pool_rows.data(), d.pool_rows, a.pool_rows, backing, staging, cuda);
    upload(input.position_indices.data(), d.position_indices, a.position_indices, backing, staging,
           cuda);
    upload(input.position_weights.data(), d.position_weights, a.position_weights, backing, staging,
           cuda);
    upload(input.cu_seqlens.data(), d.segments, a.segments, backing, staging, cuda);
    upload(input.window_seqlens.data(), d.windows, a.windows, backing, staging, cuda);
    auto x        = Tensor(l.x.bind(backing), DType::BF16, {h, n});
    auto residual = Tensor(l.y.bind(backing), DType::BF16, {h, n});
    MemoryArena scratch(l.scratch.bind(backing));
    const auto project = [&](const Tensor& in, const execution::LinearParameters& weight,
                             Tensor target, const Tensor& bias = {}) {
        ops::linear(in, weight.weight, target, weight.policy, scratch, cuda);
        if (bias.data) ops::add_bias(bias, target, cuda);
    };
    project(patches, p.patch, x);
    ops::embedding_interpolate_add(p.position_embedding, d.position_indices.bind(backing),
                                   d.position_weights.bind(backing), x, cuda);
    ops::layer_norm(x, p.pre_norm_weight, p.pre_norm_bias, c.norm_epsilon, residual, cuda);
    const auto plane    = x.bytes();
    const auto shape    = {dimension(c.head_dim), dimension(c.heads), n};
    auto q              = matrix(h, n, 3 * plane).view(shape);
    auto k              = matrix(h, n, 4 * plane).view(shape);
    auto v              = matrix(h, n, 5 * plane).view(shape);
    auto qkv            = matrix(3 * h, n);
    auto attended       = matrix(h, n);
    auto attended_heads = attended.view(shape);
    auto update         = matrix(h, n, plane);
    auto mid            = matrix(dimension(c.intermediate), n);
    auto down           = matrix(h, n, mid.bytes());
    const float scale   = float(1.0 / std::sqrt(double(c.head_dim)));
    for (std::size_t i = 0; i < p.layers.size(); ++i) {
        const auto& layer = p.layers[i];
        ops::layer_norm(residual, layer.ln_1_weight, layer.ln_1_bias, c.norm_epsilon, x, cuda);
        project(x, layer.qkv, qkv);
        ops::vision_qkv_bias_rope(qkv, layer.query_bias, layer.key_bias, layer.value_bias,
                                  d.positions.bind(backing), q, k, v, cuda);
        const auto offsets = (c.global[i] ? d.segments : d.windows).bind(backing);
        ops::packed_softmax_attention(q, k, v, attention_geometry(c), scale, offsets, scratch,
                                      attended_heads, cuda);
        project(attended, layer.output, update, layer.output_bias);
        ops::residual_add(update, residual, cuda);
        ops::layer_norm(residual, layer.ln_2_weight, layer.ln_2_bias, c.norm_epsilon, x, cuda);
        project(x, layer.fc1, mid, layer.fc1_bias);
        ops::gelu(mid, ops::GeluMode::Exact, cuda);
        project(mid, layer.fc2, down, layer.fc2_bias);
        ops::residual_add(down, residual, cuda);
    }
    ops::layer_norm(residual, p.post_norm_weight, p.post_norm_bias, c.norm_epsilon, x, cuda);
    auto shuffled = matrix(dimension(c.merge_width()), f);
    ops::vision_pixel_shuffle(x, d.pool_rows.bind(backing), shuffled, cuda);
    auto a1 = Tensor(l.x.bind(backing), DType::BF16, {dimension(c.projection_hidden_dim), f});
    auto a2 = Tensor(l.y.bind(backing), DType::BF16, {dimension(c.projection_hidden_dim), f});
    project(shuffled, p.adapter_in, a1);
    ops::gelu(a1, ops::GeluMode::Exact, cuda);
    project(a1, p.adapter_out, a2);
    ops::gelu(a2, ops::GeluMode::Exact, cuda);
    auto projected = matrix(dimension(c.text_hidden), f);
    project(a2, p.projection, projected);
    ops::unweighted_rmsnorm(projected, c.perception_epsilon, output, cuda);
    return l.device_bytes;
}

} // namespace ninfer::models::muse_glimmer::vision
