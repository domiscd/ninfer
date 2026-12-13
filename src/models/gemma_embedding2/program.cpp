#include "models/gemma_embedding2/program.h"

#include "core/arena.h"
#include "core/startup.h"
#include "core/transfer.h"
#include "models/gemma_embedding2/spec.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gelu.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_geglu.h"
#include "ninfer/ops/pooling.h"
#include "ninfer/ops/residual_add_rmsnorm.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rmsnorm_rope.h"
#include "ninfer/ops/vision_gemma4.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::gemma_embedding2 {
namespace {

constexpr std::size_t kAlign = 256;

std::size_t align_up_bytes(std::size_t value, std::size_t alignment = kAlign) {
    const std::size_t rem = value % alignment;
    if (rem == 0) { return value; }
    if (value > std::numeric_limits<std::size_t>::max() - (alignment - rem)) {
        throw std::overflow_error("GemmaEmbedding2 workspace size overflow");
    }
    return value + (alignment - rem);
}

std::size_t checked_mul_size(std::size_t a, std::size_t b) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error("GemmaEmbedding2 buffer byte size overflow");
    }
    return a * b;
}

std::size_t checked_add_size(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        throw std::overflow_error("GemmaEmbedding2 buffer byte size overflow");
    }
    return a + b;
}

ops::AttentionHeadGeometry swa_geometry(const Config& c) noexcept {
    return ops::AttentionHeadGeometry{
        .head_dim    = static_cast<std::int32_t>(c.swa_head_dim),
        .query_heads = static_cast<std::int32_t>(c.num_attention_heads),
        .kv_heads    = static_cast<std::int32_t>(c.swa_num_key_value_heads),
    };
}

ops::AttentionHeadGeometry full_geometry(const Config& c) noexcept {
    return ops::AttentionHeadGeometry{
        .head_dim    = static_cast<std::int32_t>(c.full_head_dim),
        .query_heads = static_cast<std::int32_t>(c.num_attention_heads),
        .kv_heads    = static_cast<std::int32_t>(c.full_num_key_value_heads),
    };
}

ops::AttentionHeadGeometry vision_geometry(const VisionConfig& vc) noexcept {
    return ops::AttentionHeadGeometry{
        .head_dim    = static_cast<std::int32_t>(vc.head_dim),
        .query_heads = static_cast<std::int32_t>(vc.num_attention_heads),
        .kv_heads    = static_cast<std::int32_t>(vc.num_key_value_heads),
    };
}

std::size_t max_vision_op_workspace(const VisionParameters& vp, std::int32_t p_max,
                                    std::int32_t s_max) {
    std::size_t ws = 0;
    const auto include_linear = [&](const ops::SingleProjectionWeight& p, std::int32_t max_cols) {
        ws = std::max(ws, ops::linear_workspace_capacity_bytes(
                              p.weight.qtype, p.weight.n, p.weight.k, p.policy, 1, max_cols));
    };
    include_linear(vp.patch_input_proj, p_max);
    include_linear(vp.embed_vision_proj, s_max);
    for (const auto& layer : vp.layers) {
        include_linear(layer.attn_qkv, p_max);
        include_linear(layer.attn_output, p_max);
        ws = std::max(ws, ops::linear_geglu_workspace_capacity_bytes(
                              layer.ffn_gate_up.weight.qtype, layer.ffn_gate_up.weight.n,
                              layer.ffn_gate_up.weight.k, layer.ffn_gate_up.policy, 1, p_max));
        include_linear(layer.ffn_down, p_max);
    }
    return ws;
}

std::size_t max_linear_op_workspace(const Parameters& params, std::int32_t t_max,
                                    std::int32_t s_max) {
    std::size_t ws = 0;
    const auto include_linear = [&](const ops::SingleProjectionWeight& p, std::int32_t max_cols) {
        ws = std::max(ws, ops::linear_workspace_capacity_bytes(
                              p.weight.qtype, p.weight.n, p.weight.k, p.policy, 1, max_cols));
    };
    include_linear(params.per_layer_model_proj, t_max);
    include_linear(params.output_proj, s_max);
    for (const auto& layer : params.layers) {
        include_linear(layer.attn_qkv, t_max);
        include_linear(layer.attn_output, t_max);
        ws = std::max(ws, ops::linear_geglu_workspace_capacity_bytes(
                              layer.ffn_gate_up.weight.qtype, layer.ffn_gate_up.weight.n,
                              layer.ffn_gate_up.weight.k, layer.ffn_gate_up.policy, 1, t_max));
        include_linear(layer.ffn_down, t_max);
        include_linear(layer.ple_input_gate, t_max);
        include_linear(layer.ple_proj, t_max);
    }
    return ws;
}

std::size_t metadata_bytes_for(std::int32_t t_max, std::int32_t s_max) {
    std::size_t total = 0;
    const auto add = [&](std::size_t bytes) {
        total = checked_add_size(total, align_up_bytes(bytes));
    };
    add(checked_mul_size(static_cast<std::size_t>(t_max), sizeof(std::int32_t)));      // d_ids
    add(checked_mul_size(static_cast<std::size_t>(t_max), sizeof(std::int32_t)));      // d_positions
    add(checked_mul_size(static_cast<std::size_t>(s_max) + 1U, sizeof(std::int32_t))); // d_cu_seqlens
    add(sizeof(std::int32_t));                                                          // d_num_seqs
    add(sizeof(std::int32_t));                                                          // d_total_tokens
    return total;
}

std::size_t activation_bytes_for(const Config& c, std::int32_t t_cap, std::int32_t s_cap,
                                 std::size_t swa_plan_bytes, std::size_t full_plan_bytes,
                                 std::size_t op_workspace_bytes) {
    const auto t         = static_cast<std::size_t>(t_cap);
    const auto s         = static_cast<std::size_t>(s_cap);
    const auto h         = static_cast<std::size_t>(c.hidden_size);
    const auto l         = static_cast<std::size_t>(c.num_hidden_layers);
    const auto h_ple     = static_cast<std::size_t>(c.hidden_size_per_layer_input);
    const auto inter     = static_cast<std::size_t>(c.intermediate_size);
    const auto out_dim   = static_cast<std::size_t>(c.output_dim);
    const auto swa_q     = static_cast<std::size_t>(c.num_attention_heads) * c.swa_head_dim;
    const auto full_q    = static_cast<std::size_t>(c.num_attention_heads) * c.full_head_dim;
    const auto swa_kv    = static_cast<std::size_t>(c.swa_num_key_value_heads) * c.swa_head_dim;
    const auto full_kv   = static_cast<std::size_t>(c.full_num_key_value_heads) * c.full_head_dim;
    const auto swa_qkv   = swa_q + 2U * swa_kv;
    const auto full_qkv  = full_q + 2U * full_kv;
    const auto max_q     = std::max(swa_q, full_q);
    const auto max_kv    = std::max(swa_kv, full_kv);
    const auto max_scr   = std::max({swa_qkv, full_qkv, max_q, inter});

    std::size_t total = 0;
    const auto add = [&](std::size_t bytes) {
        total = checked_add_size(total, align_up_bytes(bytes));
    };

    add(swa_plan_bytes);
    add(full_plan_bytes);
    add(checked_mul_size(checked_mul_size(h, t), 2U));                // x
    add(checked_mul_size(checked_mul_size(l * h_ple, t), 2U));        // ple_flat
    add(checked_mul_size(checked_mul_size(h, t), 2U));                // norm_buf
    add(checked_mul_size(checked_mul_size(h, t), 2U));                // branch_buf
    add(checked_mul_size(checked_mul_size(max_scr, t), 2U));          // scratch_main
    add(checked_mul_size(checked_mul_size(max_q, t), 2U));            // q_span
    add(checked_mul_size(checked_mul_size(max_kv, t), 2U));           // k_span
    add(checked_mul_size(checked_mul_size(max_kv, t), 2U));           // v_span
    add(checked_mul_size(checked_mul_size(h, s), 2U));                // pooled_buf
    add(checked_mul_size(checked_mul_size(out_dim, s), 2U));          // proj_buf
    add(checked_mul_size(checked_mul_size(out_dim, s), 4U));          // out_fp32
    if (op_workspace_bytes > 0) {
        add(op_workspace_bytes);
    }
    return total;
}

float bf16_to_fp32(std::uint16_t word) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(word) << 16U);
}

void run_linear(const Tensor& x, const ops::SingleProjectionWeight& p, Tensor& out,
                MemoryArena* workspace, CudaExecutionView exec) {
    if (workspace != nullptr && p.policy != ops::LinearPolicy::A16Only) {
        auto scope = workspace->scope();
        ops::linear(x, p.weight, out, p.policy, *workspace, exec);
    } else if (workspace != nullptr && workspace->capacity() > 0) {
        auto scope = workspace->scope();
        ops::linear(x, p.weight, out, p.policy, *workspace, exec);
    } else {
        ops::linear(x, p.weight, out, exec);
    }
}

void run_linear_geglu(const Tensor& x, const ops::SingleProjectionWeight& p, Tensor& out,
                      MemoryArena* workspace, CudaExecutionView exec) {
    if (workspace != nullptr && workspace->capacity() > 0) {
        auto scope = workspace->scope();
        ops::linear_geglu(x, p.weight, out, p.policy, *workspace, exec);
    } else {
        ops::linear_geglu(x, p.weight, out, exec);
    }
}

} // namespace

std::size_t estimate_workspace_bytes(const Parameters& params, const ProgramOptions& options) {
    if (options.max_batch_tokens == 0 || options.max_batch_seqs == 0) {
        throw std::invalid_argument(
            "GemmaEmbedding2 ProgramOptions requires positive batch token and sequence caps");
    }
    const auto t_max = static_cast<std::int32_t>(options.max_batch_tokens);
    const auto s_max = static_cast<std::int32_t>(
        std::min(options.max_batch_tokens, options.max_batch_seqs));
    const std::size_t swa_plan_bytes =
        ops::bidirectional_attention_plan_bytes(swa_geometry(params.config), t_max, s_max);
    const std::size_t full_plan_bytes =
        ops::bidirectional_attention_plan_bytes(full_geometry(params.config), t_max, s_max);
    const std::size_t op_ws = max_linear_op_workspace(params, t_max, s_max);
    return checked_add_size(
        metadata_bytes_for(t_max, s_max),
        activation_bytes_for(params.config, t_max, s_max, swa_plan_bytes, full_plan_bytes, op_ws));
}

Program::Program(std::unique_ptr<DeviceContext> device, std::unique_ptr<ModelShard> model,
                 ProgramOptions options, const StartupObserver* observer)
    : device_(std::move(device)), model_(std::move(model)), options_(options) {
    if (!device_ || !model_) {
        throw std::invalid_argument("GemmaEmbedding2 Program requires DeviceContext and ModelShard");
    }
    if (options_.max_batch_tokens == 0 || options_.max_batch_seqs == 0) {
        throw std::invalid_argument(
            "GemmaEmbedding2 Program requires positive max_batch_tokens and max_batch_seqs");
    }
    device_->bind_to_current_thread();
    params_ = std::make_unique<Parameters>(*model_);

    const auto t_max = static_cast<std::int32_t>(options_.max_batch_tokens);
    const auto s_max = static_cast<std::int32_t>(
        std::min(options_.max_batch_tokens, options_.max_batch_seqs));
    op_workspace_bytes_    = max_linear_op_workspace(*params_, t_max, s_max);
    metadata_region_bytes_ = metadata_bytes_for(t_max, s_max);

    const std::size_t total_workspace_bytes = estimate_workspace_bytes(*params_, options_);
    workspace_buffer_ = DeviceBuffer(device_->device(), total_workspace_bytes);
    // Zero-initialize once so inert tail tokens/positions and activation tails never hold garbage.
    workspace_buffer_.fill(0);
    peak_workspace_bytes_ = workspace_buffer_.size();

    MemoryArena meta_arena(workspace_buffer_.span().subspan(0, metadata_region_bytes_));
    d_ids_base_          = meta_arena.alloc(DType::I32, {t_max}, kAlign);
    d_positions_base_    = meta_arena.alloc(DType::I32, {t_max}, kAlign);
    d_cu_seqlens_base_   = meta_arena.alloc(DType::I32, {s_max + 1}, kAlign);
    d_num_seqs_base_     = meta_arena.alloc(DType::I32, {1}, kAlign);
    d_total_tokens_base_ = meta_arena.alloc(DType::I32, {1}, kAlign);

    const auto out_dim = static_cast<std::size_t>(params_->config.output_dim);
    pinned_ids_ =
        PinnedHostBuffer(checked_mul_size(static_cast<std::size_t>(t_max), sizeof(std::int32_t)));
    pinned_positions_ =
        PinnedHostBuffer(checked_mul_size(static_cast<std::size_t>(t_max), sizeof(std::int32_t)));
    pinned_cu_seqlens_ = PinnedHostBuffer(
        checked_mul_size(static_cast<std::size_t>(s_max) + 1U, sizeof(std::int32_t)));
    pinned_scalars_ = PinnedHostBuffer(2U * sizeof(std::int32_t));
    pinned_out_fp32_ = PinnedHostBuffer(
        checked_mul_size(checked_mul_size(static_cast<std::size_t>(s_max), out_dim),
                         sizeof(float)));
    pinned_out_bf16_ = PinnedHostBuffer(
        checked_mul_size(checked_mul_size(static_cast<std::size_t>(s_max), out_dim),
                         sizeof(std::uint16_t)));

    bucket_caps_ = build_graph_buckets(options_.max_batch_tokens);
    if (options_.use_cuda_graph) {
        capture_buckets(observer);
    }
    device_->synchronize();
}

Program::~Program() {
    try {
        if (device_) {
            device_->bind_to_current_thread_noexcept();
            device_->synchronize();
        }
    } catch (...) {}
    buckets_.clear();
}

void Program::bind_to_current_thread() const { device_->bind_to_current_thread(); }

void Program::synchronize() const { device_->synchronize(); }

std::size_t Program::io_pinned_bytes() const noexcept {
    return pinned_ids_.size() + pinned_positions_.size() + pinned_cu_seqlens_.size() +
           pinned_scalars_.size() + pinned_out_fp32_.size() + pinned_out_bf16_.size();
}

Program::BufferViews Program::layout_activation_views(MemorySpan activation_region,
                                                      std::int32_t t_cap, std::int32_t s_cap,
                                                      std::size_t op_workspace_bytes, Tensor d_ids,
                                                      Tensor d_positions, Tensor d_cu_seqlens,
                                                      Tensor d_num_seqs,
                                                      Tensor d_total_tokens) const {
    const auto& c        = params_->config;
    const auto h         = static_cast<std::int32_t>(c.hidden_size);
    const auto l         = static_cast<std::int32_t>(c.num_hidden_layers);
    const auto h_ple     = static_cast<std::int32_t>(c.hidden_size_per_layer_input);
    const auto inter     = static_cast<std::int32_t>(c.intermediate_size);
    const auto out_dim   = static_cast<std::int32_t>(c.output_dim);
    const auto swa_q     = static_cast<std::int32_t>(c.num_attention_heads * c.swa_head_dim);
    const auto full_q    = static_cast<std::int32_t>(c.num_attention_heads * c.full_head_dim);
    const auto swa_kv    = static_cast<std::int32_t>(c.swa_num_key_value_heads * c.swa_head_dim);
    const auto full_kv   = static_cast<std::int32_t>(c.full_num_key_value_heads * c.full_head_dim);
    const auto max_q     = std::max(swa_q, full_q);
    const auto max_kv    = std::max(swa_kv, full_kv);
    const auto max_scr   = std::max({swa_q + 2 * swa_kv, full_q + 2 * full_kv, max_q, inter});

    const auto swa_geom  = swa_geometry(c);
    const auto full_geom = full_geometry(c);
    const std::size_t swa_plan_bytes =
        ops::bidirectional_attention_plan_bytes(swa_geom, t_cap, s_cap);
    const std::size_t full_plan_bytes =
        ops::bidirectional_attention_plan_bytes(full_geom, t_cap, s_cap);

    MemoryArena arena(activation_region);
    BufferViews views{};
    views.d_ids          = d_ids;
    views.d_positions    = d_positions;
    views.d_cu_seqlens   = d_cu_seqlens;
    views.d_num_seqs     = d_num_seqs;
    views.d_total_tokens = d_total_tokens;
    views.batch          = ops::DeviceRaggedBatch{d_cu_seqlens, d_num_seqs, d_total_tokens};

    views.swa_plan  = ops::BidirectionalAttentionPlan{swa_geom, t_cap, s_cap,
                                                      arena.alloc_bytes(swa_plan_bytes, kAlign)};
    views.full_plan = ops::BidirectionalAttentionPlan{full_geom, t_cap, s_cap,
                                                      arena.alloc_bytes(full_plan_bytes, kAlign)};

    views.x            = arena.alloc(DType::BF16, {h, t_cap}, kAlign);
    views.ple_flat     = arena.alloc(DType::BF16, {l * h_ple, t_cap}, kAlign);
    views.norm_buf     = arena.alloc(DType::BF16, {h, t_cap}, kAlign);
    views.branch_buf   = arena.alloc(DType::BF16, {h, t_cap}, kAlign);
    views.scratch_main = arena.alloc_bytes(
        checked_mul_size(checked_mul_size(static_cast<std::size_t>(max_scr),
                                          static_cast<std::size_t>(t_cap)),
                         2U),
        kAlign);
    views.q_span = arena.alloc_bytes(
        checked_mul_size(checked_mul_size(static_cast<std::size_t>(max_q),
                                          static_cast<std::size_t>(t_cap)),
                         2U),
        kAlign);
    views.k_span = arena.alloc_bytes(
        checked_mul_size(checked_mul_size(static_cast<std::size_t>(max_kv),
                                          static_cast<std::size_t>(t_cap)),
                         2U),
        kAlign);
    views.v_span = arena.alloc_bytes(
        checked_mul_size(checked_mul_size(static_cast<std::size_t>(max_kv),
                                          static_cast<std::size_t>(t_cap)),
                         2U),
        kAlign);
    views.pooled_buf = arena.alloc(DType::BF16, {h, s_cap}, kAlign);
    views.proj_buf   = arena.alloc(DType::BF16, {out_dim, s_cap}, kAlign);
    views.out_fp32   = arena.alloc(DType::FP32, {out_dim, s_cap}, kAlign);
    if (op_workspace_bytes > 0) {
        views.op_workspace = arena.alloc_bytes(op_workspace_bytes, kAlign);
    }
    return views;
}

void Program::encode_vision_frames(std::span<const PreparedVisionFrame* const> frames,
                                   Tensor& out_embeddings, CudaExecutionView exec) {
    if (!params_->vision || !params_->config.vision) {
        throw std::invalid_argument("GemmaEmbedding2 vision encoder is not loaded");
    }
    if (frames.empty()) { return; }

    const auto& vc   = *params_->config.vision;
    const auto& vp   = *params_->vision;
    const auto vh    = static_cast<std::int32_t>(vc.hidden_size);
    const auto vinter = static_cast<std::int32_t>(vc.intermediate_size);
    const auto vhq   = static_cast<std::int32_t>(vc.num_attention_heads);
    const auto vd    = static_cast<std::int32_t>(vc.head_dim);
    const auto vq    = vhq * vd;
    const auto vqkv  = 3 * vq;
    const auto vpf   = static_cast<std::int32_t>(vc.patch_features());
    const float veps = vc.rms_norm_eps;
    const auto vgeom = vision_geometry(vc);

    // Chunk frames to cap peak transient vision activation VRAM (~95 MiB) even on 32-frame videos.
    constexpr std::int32_t kMaxChunkPatches = 10080; // 1120 soft tokens * 9

    std::size_t frame_cursor = 0;
    std::int32_t soft_cursor = 0;
    while (frame_cursor < frames.size()) {
        std::size_t chunk_end      = frame_cursor;
        std::int32_t chunk_patches = 0;
        std::int32_t chunk_soft    = 0;
        while (chunk_end < frames.size()) {
            const auto* f = frames[chunk_end];
            if (chunk_end > frame_cursor && chunk_patches + f->patch_count > kMaxChunkPatches) {
                break;
            }
            chunk_patches += f->patch_count;
            chunk_soft += f->soft_tokens;
            ++chunk_end;
        }
        const auto m_frames = static_cast<std::int32_t>(chunk_end - frame_cursor);

        // Pack host staging buffers for this chunk.
        std::vector<std::uint16_t> h_patches;
        h_patches.reserve(static_cast<std::size_t>(chunk_patches) * static_cast<std::size_t>(vpf));
        std::vector<std::int32_t> h_pos_xy;
        h_pos_xy.reserve(static_cast<std::size_t>(chunk_patches) * 2U);
        std::vector<std::int32_t> h_cu_patches(static_cast<std::size_t>(m_frames) + 1U, 0);
        std::vector<std::int32_t> h_grids(static_cast<std::size_t>(m_frames) * 4U, 0);

        std::int32_t p_off = 0;
        std::int32_t s_off = 0;
        for (std::int32_t i = 0; i < m_frames; ++i) {
            const auto& f = *frames[frame_cursor + static_cast<std::size_t>(i)];
            h_patches.insert(h_patches.end(), f.patches_bf16.begin(), f.patches_bf16.end());
            h_pos_xy.insert(h_pos_xy.end(), f.positions_xy.begin(), f.positions_xy.end());
            h_grids[static_cast<std::size_t>(i) * 4U + 0U] = p_off;
            h_grids[static_cast<std::size_t>(i) * 4U + 1U] = f.patch_width;
            h_grids[static_cast<std::size_t>(i) * 4U + 2U] = f.patch_height;
            h_grids[static_cast<std::size_t>(i) * 4U + 3U] = s_off;
            p_off += f.patch_count;
            s_off += f.soft_tokens;
            h_cu_patches[static_cast<std::size_t>(i) + 1U] = p_off;
        }

        const std::size_t plan_bytes =
            ops::bidirectional_attention_plan_bytes(vgeom, chunk_patches, m_frames);
        const std::size_t op_ws_bytes = max_vision_op_workspace(vp, chunk_patches, chunk_soft);
        const std::int32_t max_scr    = std::max({vqkv, vq, vinter});

        std::size_t chunk_bytes = 0;
        const auto add_bytes    = [&](std::size_t bytes) {
            chunk_bytes = checked_add_size(chunk_bytes, align_up_bytes(bytes));
        };
        add_bytes(h_patches.size() * sizeof(std::uint16_t));
        add_bytes(h_pos_xy.size() * sizeof(std::int32_t));
        add_bytes(h_cu_patches.size() * sizeof(std::int32_t));
        add_bytes(sizeof(std::int32_t)); // d_num_frames
        add_bytes(sizeof(std::int32_t)); // d_total_patches
        add_bytes(h_grids.size() * sizeof(std::int32_t));
        add_bytes(plan_bytes);
        add_bytes(checked_mul_size(static_cast<std::size_t>(vh),
                                   static_cast<std::size_t>(chunk_patches)) *
                  2U); // d_h
        add_bytes(checked_mul_size(static_cast<std::size_t>(vh),
                                   static_cast<std::size_t>(chunk_patches)) *
                  2U); // d_norm
        add_bytes(checked_mul_size(static_cast<std::size_t>(vh),
                                   static_cast<std::size_t>(chunk_patches)) *
                  2U); // d_branch
        add_bytes(checked_mul_size(static_cast<std::size_t>(max_scr),
                                   static_cast<std::size_t>(chunk_patches)) *
                  2U); // d_scratch
        add_bytes(checked_mul_size(static_cast<std::size_t>(vq),
                                   static_cast<std::size_t>(chunk_patches)) *
                  2U); // d_q
        add_bytes(checked_mul_size(static_cast<std::size_t>(vq),
                                   static_cast<std::size_t>(chunk_patches)) *
                  2U); // d_k
        add_bytes(checked_mul_size(static_cast<std::size_t>(vq),
                                   static_cast<std::size_t>(chunk_patches)) *
                  2U); // d_v
        add_bytes(checked_mul_size(static_cast<std::size_t>(vh),
                                   static_cast<std::size_t>(chunk_soft)) *
                  2U); // d_pooled_norm
        if (op_ws_bytes > 0) { add_bytes(op_ws_bytes); }

        DeviceBuffer chunk_buf(device_->device(), chunk_bytes);
        peak_workspace_bytes_ =
            std::max(peak_workspace_bytes_, workspace_buffer_.size() + chunk_bytes);

        MemoryArena arena(chunk_buf.span());
        Tensor d_patches = arena.alloc(DType::BF16, {vpf, chunk_patches}, kAlign);
        Tensor d_pos_xy  = arena.alloc(DType::I32, {2, chunk_patches}, kAlign);
        Tensor d_cu      = arena.alloc(DType::I32, {m_frames + 1}, kAlign);
        Tensor d_nf      = arena.alloc(DType::I32, {1}, kAlign);
        Tensor d_tp      = arena.alloc(DType::I32, {1}, kAlign);
        Tensor d_grids   = arena.alloc(DType::I32, {4, m_frames}, kAlign);
        ops::BidirectionalAttentionPlan vis_plan{vgeom, chunk_patches, m_frames,
                                                 arena.alloc_bytes(plan_bytes, kAlign)};
        Tensor d_h       = arena.alloc(DType::BF16, {vh, chunk_patches}, kAlign);
        Tensor d_norm    = arena.alloc(DType::BF16, {vh, chunk_patches}, kAlign);
        Tensor d_branch  = arena.alloc(DType::BF16, {vh, chunk_patches}, kAlign);
        MemorySpan scr   = arena.alloc_bytes(
            checked_mul_size(static_cast<std::size_t>(max_scr),
                             static_cast<std::size_t>(chunk_patches)) *
                2U,
            kAlign);
        Tensor d_q       = arena.alloc(DType::BF16, {vd, vhq, chunk_patches}, kAlign);
        Tensor d_k       = arena.alloc(DType::BF16, {vd, vhq, chunk_patches}, kAlign);
        Tensor d_v       = arena.alloc(DType::BF16, {vd, vhq, chunk_patches}, kAlign);
        Tensor d_pooled  = arena.alloc(DType::BF16, {vh, chunk_soft}, kAlign);
        std::optional<MemoryArena> vis_op_arena;
        if (op_ws_bytes > 0) {
            vis_op_arena.emplace(arena.alloc_bytes(op_ws_bytes, kAlign));
        }
        MemoryArena* ws = vis_op_arena ? &(*vis_op_arena) : nullptr;

        copy_bytes(MemorySpan(d_patches.data, h_patches.size() * sizeof(std::uint16_t),
                              device_->device()),
                   ConstMemorySpan(h_patches.data(), h_patches.size() * sizeof(std::uint16_t),
                                   Device::cpu()),
                   exec);
        copy_bytes(MemorySpan(d_pos_xy.data, h_pos_xy.size() * sizeof(std::int32_t),
                              device_->device()),
                   ConstMemorySpan(h_pos_xy.data(), h_pos_xy.size() * sizeof(std::int32_t),
                                   Device::cpu()),
                   exec);
        copy_bytes(
            MemorySpan(d_cu.data, h_cu_patches.size() * sizeof(std::int32_t), device_->device()),
            ConstMemorySpan(h_cu_patches.data(), h_cu_patches.size() * sizeof(std::int32_t),
                            Device::cpu()),
            exec);
        copy_bytes(MemorySpan(d_nf.data, sizeof(std::int32_t), device_->device()),
                   ConstMemorySpan(&m_frames, sizeof(std::int32_t), Device::cpu()), exec);
        copy_bytes(MemorySpan(d_tp.data, sizeof(std::int32_t), device_->device()),
                   ConstMemorySpan(&chunk_patches, sizeof(std::int32_t), Device::cpu()), exec);
        copy_bytes(MemorySpan(d_grids.data, h_grids.size() * sizeof(std::int32_t),
                              device_->device()),
                   ConstMemorySpan(h_grids.data(), h_grids.size() * sizeof(std::int32_t),
                                   Device::cpu()),
                   exec);

        const ops::DeviceRaggedBatch vis_batch{d_cu, d_nf, d_tp};
        ops::prepare_bidirectional_attention_plan(vis_batch, vis_plan, exec);

        // Step V3: Patch embedder linear + 2D learned position embedding.
        run_linear(d_patches, vp.patch_input_proj, d_h, ws, exec);
        ops::add_2d_position_embedding(d_h, vp.patch_pos_table, d_pos_xy, exec);

        // Step V5: 16 vision encoder layers.
        ops::rmsnorm(d_h, vp.layers[0].attn_input_norm, veps, /*unit_offset=*/false, d_norm, exec);
        for (std::uint32_t il = 0; il < vc.num_hidden_layers; ++il) {
            const auto& layer = vp.layers[il];

            Tensor d_qkv(scr.subspan(0, checked_mul_size(static_cast<std::size_t>(vqkv),
                                                         static_cast<std::size_t>(chunk_patches)) *
                                            2U),
                         DType::BF16, {vqkv, chunk_patches});
            run_linear(d_norm, layer.attn_qkv, d_qkv, ws, exec);

            ops::qkv_rmsnorm_rope_2d_axial_split(d_qkv, d_pos_xy, layer.attn_q_norm,
                                                 layer.attn_k_norm, veps, vc.rope_theta,
                                                 /*v_norm=*/true, d_q, d_k, d_v, exec);

            Tensor d_attn_out_3d(
                scr.subspan(0, checked_mul_size(static_cast<std::size_t>(vq),
                                                static_cast<std::size_t>(chunk_patches)) *
                                   2U),
                DType::BF16, {vd, vhq, chunk_patches});
            ops::bidirectional_attention(d_q, d_k, d_v, vis_plan, vc.attention_scale,
                                         ops::kBidirectionalFullWindow, d_attn_out_3d, exec);

            Tensor d_attn_out_2d = d_attn_out_3d.reshape({vq, chunk_patches});
            run_linear(d_attn_out_2d, layer.attn_output, d_branch, ws, exec);

            ops::post_rmsnorm_residual_add_rmsnorm(d_h, d_branch, layer.attn_post_norm,
                                                   layer.ffn_input_norm, veps, /*output_scale=*/1.0F,
                                                   d_h, d_norm, exec);

            Tensor d_ffn_act(
                scr.subspan(0, checked_mul_size(static_cast<std::size_t>(vinter),
                                                static_cast<std::size_t>(chunk_patches)) *
                                   2U),
                DType::BF16, {vinter, chunk_patches});
            run_linear_geglu(d_norm, layer.ffn_gate_up, d_ffn_act, ws, exec);
            run_linear(d_ffn_act, layer.ffn_down, d_branch, ws, exec);

            if (il + 1U < vc.num_hidden_layers) {
                ops::post_rmsnorm_residual_add_rmsnorm(
                    d_h, d_branch, layer.ffn_post_norm, vp.layers[il + 1U].attn_input_norm, veps,
                    /*output_scale=*/1.0F, d_h, d_norm, exec);
            } else {
                ops::post_rmsnorm_residual_add(d_h, d_branch, layer.ffn_post_norm, veps,
                                               /*output_scale=*/1.0F, d_h, exec);
            }
        }

        // Step V6: 3x3 spatial average pool -> * sqrt(768) -> unweighted RMSNorm -> embed_vision.
        ops::vision_spatial_pool_3x3_rmsnorm(d_h, d_grids, spec::vision::kPoolScale, veps,
                                             d_pooled, exec);
        Tensor out_slice = out_embeddings.slice(1, soft_cursor, chunk_soft);
        run_linear(d_pooled, vp.embed_vision_proj, out_slice, ws, exec);

        // Synchronize before releasing transient chunk_buf.
        device_->synchronize();

        frame_cursor = chunk_end;
        soft_cursor += chunk_soft;
    }
}

void Program::run_forward(BufferViews& views, std::int32_t t_cap, std::int32_t /*s_cap*/,
                          CudaExecutionView exec, const VisionSplice* splice) const {
    const auto& c       = params_->config;
    const auto l        = static_cast<std::int32_t>(c.num_hidden_layers);
    const auto h_ple    = static_cast<std::int32_t>(c.hidden_size_per_layer_input);
    const auto inter    = static_cast<std::int32_t>(c.intermediate_size);
    const auto hq       = static_cast<std::int32_t>(c.num_attention_heads);
    const float eps     = c.rms_norm_eps;

    std::optional<MemoryArena> op_arena;
    if (views.op_workspace.bytes > 0) {
        op_arena.emplace(views.op_workspace);
    }
    MemoryArena* ws = op_arena ? &(*op_arena) : nullptr;

    // 0. On-device bidirectional attention tile planning (reused across all layers of each geom).
    ops::prepare_bidirectional_attention_plan(views.batch, views.swa_plan, exec);
    ops::prepare_bidirectional_attention_plan(views.batch, views.full_plan, exec);

    // 1. Input embedding scaled by sqrt(512): x_0 = token_embd[ids] * sqrt(512).
    ops::embedding(views.d_ids, params_->embedding, spec::kEmbeddingScale, views.x, exec);

    // 1.5 Multimodal splice BEFORE per_layer_model_proj (vision embeddings are already in
    //     post-scaled hidden space — never multiply them by sqrt(512)).
    if (splice != nullptr && splice->embeddings.ne[1] > 0) {
        ops::scatter(splice->embeddings, splice->indices, views.x, exec);
    }

    // 2. Projection-only PLE:
    //    ple = RMSNorm(reshape((W_ple_model_proj @ x_0) * (1 / sqrt(512)), [512, 24, T]), norm).
    run_linear(views.x, params_->per_layer_model_proj, views.ple_flat, ws, exec);
    Tensor ple_3d = views.ple_flat.reshape({h_ple, l, t_cap});
    ops::rmsnorm(ple_3d, params_->per_layer_proj_norm, eps, /*unit_offset=*/false,
                 spec::kPleModelProjScale, ple_3d, exec);

    // 3. Layer 0 pre-attention RMSNorm (subsequent layers fuse this into previous layer's PLE
    //    post-norm + residual + layer_output_scale).
    ops::rmsnorm(views.x, params_->layers[0].attn_input_norm, eps, /*unit_offset=*/false,
                 views.norm_buf, exec);

    // 4. 24 Transformer + PLE layers.
    for (std::uint32_t il = 0; il < c.num_hidden_layers; ++il) {
        const auto& layer    = params_->layers[il];
        const bool is_full   = layer.is_full_attention;
        const auto d         = static_cast<std::int32_t>(c.head_dim(il));
        const auto hkv       = static_cast<std::int32_t>(c.num_key_value_heads(il));
        const auto q_total   = hq * d;
        const auto kv_total  = hkv * d;
        const auto qkv_total = q_total + 2 * kv_total;
        const float theta    = c.rope_theta(il);
        const std::int32_t half_window =
            is_full ? ops::kBidirectionalFullWindow : c.sliding_window_half;
        const auto& plan = is_full ? views.full_plan : views.swa_plan;

        // 4a. Bidirectional GQA attention (scale = 1.0, unweighted V RMSNorm, NeoX RoPE).
        Tensor qkv_proj(
            views.scratch_main.subspan(
                0, checked_mul_size(static_cast<std::size_t>(qkv_total),
                                    static_cast<std::size_t>(t_cap)) *
                       2U),
            DType::BF16, {qkv_total, t_cap});
        run_linear(views.norm_buf, layer.attn_qkv, qkv_proj, ws, exec);

        Tensor q_buf(views.q_span.subspan(
                         0, checked_mul_size(static_cast<std::size_t>(q_total),
                                             static_cast<std::size_t>(t_cap)) *
                                2U),
                     DType::BF16, {d, hq, t_cap});
        Tensor k_buf(views.k_span.subspan(
                         0, checked_mul_size(static_cast<std::size_t>(kv_total),
                                             static_cast<std::size_t>(t_cap)) *
                                2U),
                     DType::BF16, {d, hkv, t_cap});
        Tensor v_buf(views.v_span.subspan(
                         0, checked_mul_size(static_cast<std::size_t>(kv_total),
                                             static_cast<std::size_t>(t_cap)) *
                                2U),
                     DType::BF16, {d, hkv, t_cap});
        ops::qkv_rmsnorm_rope_split(qkv_proj, views.d_positions, layer.attn_q_norm,
                                    layer.attn_k_norm, eps, theta, /*v_norm=*/true, q_buf, k_buf,
                                    v_buf, exec);

        // qkv_proj is now dead; reuse scratch_main for attn_out_3d (disjoint from q/k/v).
        Tensor attn_out_3d(
            views.scratch_main.subspan(
                0, checked_mul_size(static_cast<std::size_t>(q_total),
                                    static_cast<std::size_t>(t_cap)) *
                       2U),
            DType::BF16, {d, hq, t_cap});
        ops::bidirectional_attention(q_buf, k_buf, v_buf, plan, c.attention_scale, half_window,
                                     attn_out_3d, exec);

        Tensor attn_out_2d = attn_out_3d.reshape({q_total, t_cap});
        run_linear(attn_out_2d, layer.attn_output, views.branch_buf, ws, exec);

        // x = x + RMSNorm(attn_out, post_attention_norm); norm_buf = RMSNorm(x, ffn_input_norm).
        ops::post_rmsnorm_residual_add_rmsnorm(views.x, views.branch_buf, layer.attn_post_norm,
                                               layer.ffn_input_norm, eps, /*output_scale=*/1.0F,
                                               views.x, views.norm_buf, exec);

        // 4b. FFN (fused GeGLU gelu_tanh).
        Tensor ffn_act(views.scratch_main.subspan(
                           0, checked_mul_size(static_cast<std::size_t>(inter),
                                               static_cast<std::size_t>(t_cap)) *
                                  2U),
                       DType::BF16, {inter, t_cap});
        run_linear_geglu(views.norm_buf, layer.ffn_gate_up, ffn_act, ws, exec);
        run_linear(ffn_act, layer.ffn_down, views.branch_buf, ws, exec);

        // x = x + RMSNorm(ffn_out, post_ffw_norm). (PLE gate consumes unnormalized x directly.)
        ops::post_rmsnorm_residual_add(views.x, views.branch_buf, layer.ffn_post_norm, eps,
                                       /*output_scale=*/1.0F, views.x, exec);

        // 4c. PLE sub-block: g = gelu_tanh(W_inp_gate @ x) * ple[:, il, :],
        //     x = (x + RMSNorm(W_proj @ g, ple_post_norm)) * layer_output_scale[il].
        run_linear(views.x, layer.ple_input_gate, views.norm_buf, ws, exec);

        Tensor ple_il;
        ple_il.data   = static_cast<std::byte*>(ple_3d.data) +
                        static_cast<std::int64_t>(il) * ple_3d.nb[1];
        ple_il.dtype  = DType::BF16;
        ple_il.device = ple_3d.device;
        ple_il.ne[0]  = h_ple;
        ple_il.ne[1]  = t_cap;
        ple_il.ne[2]  = 1;
        ple_il.ne[3]  = 1;
        ple_il.nb[0]  = ple_3d.nb[0];
        ple_il.nb[1]  = ple_3d.nb[2];
        ple_il.nb[2]  = ple_3d.nb[2] * t_cap;
        ple_il.nb[3]  = ple_il.nb[2];
        ops::gelu_mul(views.norm_buf, ple_il, ops::GeluMode::Tanh, views.norm_buf, exec);

        run_linear(views.norm_buf, layer.ple_proj, views.branch_buf, ws, exec);

        // Fuse layer_output_scale[il] and next layer's pre-attention norm (or final_norm at L-1).
        const Tensor& next_norm = (il + 1U < c.num_hidden_layers)
                                      ? params_->layers[il + 1U].attn_input_norm
                                      : params_->final_norm;
        ops::post_rmsnorm_residual_add_rmsnorm(views.x, views.branch_buf, layer.ple_post_norm,
                                               next_norm, eps, layer.layer_output_scale, views.x,
                                               views.norm_buf, exec);
    }

    // 5. Ragged mean pool BEFORE output_proj (saves T x work; pools all tokens incl. BOS/EOS).
    ops::ragged_mean_pool(views.norm_buf, views.batch, views.pooled_buf, exec);
    run_linear(views.pooled_buf, params_->output_proj, views.proj_buf, ws, exec);

    // 6. Full-dim FP32 L2 normalization inside the graph (preserves proj_buf for Matryoshka /
    //    unnormalized requests without extra launches or recaptures).
    ops::l2_normalize_fp32(views.proj_buf, views.d_num_seqs, spec::kL2NormEps, views.out_fp32,
                           exec);
}

void Program::capture_buckets(const StartupObserver* observer) {
    StartupObserver obs{};
    if (observer != nullptr) { obs = *observer; }
    StartupPhaseScope phase(obs, StartupPhase::CudaGraphPrepare);

    const auto before = device_memory_snapshot(device_->device());

    // Seed valid dummy single-token batch metadata once for warmup & capture.
    const std::int32_t dummy_zero  = 0;
    const std::int32_t dummy_one   = 1;
    const std::int32_t dummy_cu[2] = {0, 1};
    const auto exec                = device_->execution_view();
    copy_bytes(MemorySpan(d_ids_base_.data, sizeof(std::int32_t), device_->device()),
               ConstMemorySpan(&dummy_zero, sizeof(std::int32_t), Device::cpu()), exec);
    copy_bytes(MemorySpan(d_positions_base_.data, sizeof(std::int32_t), device_->device()),
               ConstMemorySpan(&dummy_zero, sizeof(std::int32_t), Device::cpu()), exec);
    copy_bytes(MemorySpan(d_cu_seqlens_base_.data, sizeof(dummy_cu), device_->device()),
               ConstMemorySpan(dummy_cu, sizeof(dummy_cu), Device::cpu()), exec);
    copy_bytes(MemorySpan(d_num_seqs_base_.data, sizeof(std::int32_t), device_->device()),
               ConstMemorySpan(&dummy_one, sizeof(std::int32_t), Device::cpu()), exec);
    copy_bytes(MemorySpan(d_total_tokens_base_.data, sizeof(std::int32_t), device_->device()),
               ConstMemorySpan(&dummy_one, sizeof(std::int32_t), Device::cpu()), exec);

    const MemorySpan activation_region = workspace_buffer_.span().subspan(metadata_region_bytes_);

    // Warm up the largest bucket eagerly once so CUDA lazy kernel/driver state settles outside
    // stream capture.
    {
        const std::int32_t max_t = bucket_caps_.back();
        const std::int32_t max_s =
            std::min<std::int32_t>(max_t, static_cast<std::int32_t>(options_.max_batch_seqs));
        auto warm_views = layout_activation_views(
            activation_region, max_t, max_s, op_workspace_bytes_, d_ids_base_.slice(0, 0, max_t),
            d_positions_base_.slice(0, 0, max_t), d_cu_seqlens_base_.slice(0, 0, max_s + 1),
            d_num_seqs_base_, d_total_tokens_base_);
        run_forward(warm_views, max_t, max_s, exec);
        device_->synchronize();
    }
    const auto after_warmup = device_memory_snapshot(device_->device());

    buckets_.clear();
    buckets_.reserve(bucket_caps_.size());
    std::int64_t peak_growth = 0;

    for (const std::int32_t t_cap : bucket_caps_) {
        const std::int32_t s_cap =
            std::min<std::int32_t>(t_cap, static_cast<std::int32_t>(options_.max_batch_seqs));
        BucketGraph bucket{};
        bucket.t_cap = t_cap;
        bucket.s_cap = s_cap;
        bucket.views = layout_activation_views(
            activation_region, t_cap, s_cap, op_workspace_bytes_, d_ids_base_.slice(0, 0, t_cap),
            d_positions_base_.slice(0, 0, t_cap), d_cu_seqlens_base_.slice(0, 0, s_cap + 1),
            d_num_seqs_base_, d_total_tokens_base_);

        // Warm up this exact bucket shape once before capture (covers shape-specific heuristics).
        run_forward(bucket.views, t_cap, s_cap, exec);
        device_->synchronize();

        bucket.definition.capture(exec.stream(), [&] {
            run_forward(bucket.views, t_cap, s_cap, exec);
        });
        bucket.executable.instantiate(bucket.definition);
        bucket.executable.upload(exec.stream());
        device_->synchronize();

        const auto snap = device_memory_snapshot(device_->device());
        peak_growth     = std::max(peak_growth, device_memory_growth(after_warmup, snap));
        buckets_.push_back(std::move(bucket));
    }

    const auto after = device_memory_snapshot(device_->device());
    GraphMemorySummary summary{};
    summary.warmup_increment_bytes      = device_memory_growth(before, after_warmup);
    summary.preparation_increment_bytes = device_memory_growth(after_warmup, after);
    summary.preparation_peak_bytes      = static_cast<std::size_t>(std::max<std::int64_t>(0, peak_growth));
    graph_memory_                       = summary;

    phase.complete();
}

void Program::unpack_outputs(std::span<const EmbeddingBatchSequence> sequences,
                             bool fast_gpu_normalized, const float* fp32_src,
                             const std::uint16_t* bf16_src) const {
    const std::size_t native_dim = params_->config.output_dim;
    for (std::size_t s = 0; s < sequences.size(); ++s) {
        const auto& seq = sequences[s];
        const std::size_t d_out = seq.output_dim;
        if (fast_gpu_normalized) {
            std::memcpy(seq.output_dest, fp32_src + s * native_dim, d_out * sizeof(float));
        } else {
            const std::uint16_t* col = bf16_src + s * native_dim;
            if (!seq.normalize) {
                for (std::size_t d = 0; d < d_out; ++d) {
                    seq.output_dest[d] = bf16_to_fp32(col[d]);
                }
            } else {
                double sum_sq = 0.0;
                for (std::size_t d = 0; d < d_out; ++d) {
                    const float v      = bf16_to_fp32(col[d]);
                    seq.output_dest[d] = v;
                    sum_sq += static_cast<double>(v) * static_cast<double>(v);
                }
                const float norm = static_cast<float>(std::sqrt(sum_sq));
                const float inv  = 1.0F / std::max(norm, spec::kL2NormEps);
                for (std::size_t d = 0; d < d_out; ++d) {
                    seq.output_dest[d] *= inv;
                }
            }
        }
    }
}

BatchExecutionStats Program::execute_batch(std::span<const EmbeddingBatchSequence> sequences) {
    if (sequences.empty()) {
        throw std::invalid_argument("GemmaEmbedding2 execute_batch requires at least one sequence");
    }

    const std::uint32_t native_dim = params_->config.output_dim;
    std::int64_t total_tokens_64   = 0;
    bool fast_gpu_normalized       = true;
    bool has_vision                = false;
    for (const auto& seq : sequences) {
        if (seq.tokens.empty()) {
            throw std::invalid_argument("GemmaEmbedding2 batch contains an empty sequence");
        }
        if (seq.output_dest == nullptr || seq.output_dim == 0 || seq.output_dim > native_dim) {
            throw std::invalid_argument("GemmaEmbedding2 batch sequence has invalid output buffer");
        }
        if (!seq.normalize || seq.output_dim != native_dim) {
            fast_gpu_normalized = false;
        }
        if (seq.vision != nullptr && !seq.vision->empty()) {
            has_vision = true;
        }
        total_tokens_64 += static_cast<std::int64_t>(seq.tokens.size());
    }
    if (total_tokens_64 > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("GemmaEmbedding2 batch token count exceeds int32");
    }

    const auto t_real = static_cast<std::int32_t>(total_tokens_64);
    const auto s_real = static_cast<std::int32_t>(sequences.size());
    const auto exec   = device_->execution_view();

    // Prepare vision embeddings & splice indices when the batch contains image/video frames.
    std::optional<DeviceBuffer> vis_splice_buf;
    std::optional<VisionSplice> vis_splice;
    if (has_vision) {
        if (!params_->vision || !params_->config.vision) {
            throw std::invalid_argument("GemmaEmbedding2 vision encoder is not loaded");
        }
        std::vector<const PreparedVisionFrame*> all_frames;
        std::vector<std::int32_t> h_splice_indices;
        std::int32_t seq_offset = 0;
        std::int32_t total_soft = 0;
        for (const auto& seq : sequences) {
            if (seq.vision != nullptr && !seq.vision->empty()) {
                for (const auto& f : seq.vision->frames) {
                    all_frames.push_back(&f);
                    total_soft += f.soft_tokens;
                }
                for (const std::int32_t local_pos : seq.vision->splice_token_positions) {
                    if (local_pos < 0 ||
                        static_cast<std::size_t>(local_pos) >= seq.tokens.size()) {
                        throw std::invalid_argument(
                            "GemmaEmbedding2 vision splice position out of sequence bounds");
                    }
                    h_splice_indices.push_back(seq_offset + local_pos);
                }
            }
            seq_offset += static_cast<std::int32_t>(seq.tokens.size());
        }
        if (static_cast<std::int32_t>(h_splice_indices.size()) != total_soft) {
            throw std::invalid_argument(
                "GemmaEmbedding2 vision splice count disagrees with total soft tokens");
        }
        const auto h_text          = static_cast<std::int32_t>(params_->config.hidden_size);
        const std::size_t emb_bytes =
            align_up_bytes(checked_mul_size(static_cast<std::size_t>(h_text),
                                            static_cast<std::size_t>(total_soft)) *
                           2U);
        const std::size_t idx_bytes =
            align_up_bytes(static_cast<std::size_t>(total_soft) * sizeof(std::int32_t));
        vis_splice_buf.emplace(device_->device(), checked_add_size(emb_bytes, idx_bytes));
        MemoryArena splice_arena(vis_splice_buf->span());
        Tensor d_vis_embeds = splice_arena.alloc(DType::BF16, {h_text, total_soft}, kAlign);
        Tensor d_vis_idx    = splice_arena.alloc(DType::I32, {total_soft}, kAlign);

        encode_vision_frames(all_frames, d_vis_embeds, exec);
        copy_bytes(MemorySpan(d_vis_idx.data, h_splice_indices.size() * sizeof(std::int32_t),
                              device_->device()),
                   ConstMemorySpan(h_splice_indices.data(),
                                   h_splice_indices.size() * sizeof(std::int32_t), Device::cpu()),
                   exec);
        vis_splice = VisionSplice{d_vis_embeds, d_vis_idx};
    }

    const auto mask_placeholders = [&](std::int32_t* ids_dst, std::int32_t len,
                                       const PreparedSequenceVision* vis) {
        if (vis == nullptr || vis->empty()) { return; }
        const std::int32_t pad_id = params_->config.pad_token_id;
        for (const std::int32_t local_pos : vis->splice_token_positions) {
            if (local_pos >= 0 && local_pos < len) { ids_dst[local_pos] = pad_id; }
        }
    };

    const bool fits_preallocated =
        static_cast<std::uint32_t>(t_real) <= options_.max_batch_tokens &&
        static_cast<std::uint32_t>(s_real) <=
            std::min(options_.max_batch_tokens, options_.max_batch_seqs);

    if (fits_preallocated) {
        // Pack host pinned staging buffers.
        auto* h_ids      = static_cast<std::int32_t*>(pinned_ids_.data());
        auto* h_pos      = static_cast<std::int32_t*>(pinned_positions_.data());
        auto* h_cu       = static_cast<std::int32_t*>(pinned_cu_seqlens_.data());
        auto* h_scalars  = static_cast<std::int32_t*>(pinned_scalars_.data());

        std::int32_t cursor = 0;
        h_cu[0]             = 0;
        for (std::size_t s = 0; s < sequences.size(); ++s) {
            const auto& toks = sequences[s].tokens;
            const auto len   = static_cast<std::int32_t>(toks.size());
            std::memcpy(h_ids + cursor, toks.data(),
                        static_cast<std::size_t>(len) * sizeof(std::int32_t));
            mask_placeholders(h_ids + cursor, len, sequences[s].vision);
            for (std::int32_t p = 0; p < len; ++p) {
                h_pos[cursor + p] = p;
            }
            cursor += len;
            h_cu[s + 1U] = cursor;
        }
        h_scalars[0] = s_real;
        h_scalars[1] = t_real;

        // Async H2D into fixed non-overlapping metadata spans.
        const std::size_t tok_bytes = static_cast<std::size_t>(t_real) * sizeof(std::int32_t);
        const std::size_t cu_bytes  = static_cast<std::size_t>(s_real + 1) * sizeof(std::int32_t);
        copy_bytes_async(MemorySpan(d_ids_base_.data, tok_bytes, device_->device()),
                         pinned_ids_.span().subspan(0, tok_bytes), exec);
        copy_bytes_async(MemorySpan(d_positions_base_.data, tok_bytes, device_->device()),
                         pinned_positions_.span().subspan(0, tok_bytes), exec);
        copy_bytes_async(MemorySpan(d_cu_seqlens_base_.data, cu_bytes, device_->device()),
                         pinned_cu_seqlens_.span().subspan(0, cu_bytes), exec);
        copy_bytes_async(MemorySpan(d_num_seqs_base_.data, sizeof(std::int32_t), device_->device()),
                         pinned_scalars_.span().subspan(0, sizeof(std::int32_t)), exec);
        copy_bytes_async(
            MemorySpan(d_total_tokens_base_.data, sizeof(std::int32_t), device_->device()),
            pinned_scalars_.span().subspan(sizeof(std::int32_t), sizeof(std::int32_t)), exec);

        // Text-only batches keep the zero-regression captured CUDA Graph fast path; multimodal
        // batches execute eagerly on the same preallocated workspace so vision embeddings splice
        // before PLE.
        const std::optional<std::size_t> bucket_idx =
            (!has_vision && options_.use_cuda_graph) ? select_graph_bucket(bucket_caps_, t_real)
                                                     : std::nullopt;

        const void* out_fp32_data = nullptr;
        const void* proj_buf_data = nullptr;
        BatchExecutionStats stats{};
        stats.seqs   = static_cast<std::uint32_t>(s_real);
        stats.tokens = static_cast<std::uint32_t>(t_real);

        if (bucket_idx && s_real <= buckets_[*bucket_idx].s_cap) {
            auto& bucket = buckets_[*bucket_idx];
            bucket.executable.launch(exec.stream());
            out_fp32_data         = bucket.views.out_fp32.data;
            proj_buf_data         = bucket.views.proj_buf.data;
            stats.used_cuda_graph = true;
            stats.bucket_cap      = bucket.t_cap;
            ++graph_launches_;
        } else {
            const MemorySpan activation_region =
                workspace_buffer_.span().subspan(metadata_region_bytes_);
            auto eager_views = layout_activation_views(
                activation_region, t_real, s_real, op_workspace_bytes_,
                d_ids_base_.slice(0, 0, t_real), d_positions_base_.slice(0, 0, t_real),
                d_cu_seqlens_base_.slice(0, 0, s_real + 1), d_num_seqs_base_, d_total_tokens_base_);
            run_forward(eager_views, t_real, s_real, exec,
                        vis_splice ? &(*vis_splice) : nullptr);
            out_fp32_data         = eager_views.out_fp32.data;
            proj_buf_data         = eager_views.proj_buf.data;
            stats.used_cuda_graph = false;
            stats.bucket_cap      = t_real;
            ++eager_launches_;
        }

        if (fast_gpu_normalized) {
            const std::size_t out_bytes =
                static_cast<std::size_t>(s_real) * native_dim * sizeof(float);
            copy_bytes_async(pinned_out_fp32_.span().subspan(0, out_bytes),
                             ConstMemorySpan(out_fp32_data, out_bytes, device_->device()), exec);
            device_->synchronize();
            unpack_outputs(sequences, true, static_cast<const float*>(pinned_out_fp32_.data()),
                           nullptr);
        } else {
            const std::size_t out_bytes =
                static_cast<std::size_t>(s_real) * native_dim * sizeof(std::uint16_t);
            copy_bytes_async(pinned_out_bf16_.span().subspan(0, out_bytes),
                             ConstMemorySpan(proj_buf_data, out_bytes, device_->device()), exec);
            device_->synchronize();
            unpack_outputs(sequences, false, nullptr,
                           static_cast<const std::uint16_t*>(pinned_out_bf16_.data()));
        }
        return stats;
    }

    // Oversized eager fallback (e.g., single document longer than max_batch_tokens up to
    // EngineOptions::max_context): allocate transient device workspace for exact (t_real, s_real).
    const std::size_t eager_swa_plan =
        ops::bidirectional_attention_plan_bytes(swa_geometry(params_->config), t_real, s_real);
    const std::size_t eager_full_plan =
        ops::bidirectional_attention_plan_bytes(full_geometry(params_->config), t_real, s_real);
    const std::size_t eager_op_ws = max_linear_op_workspace(*params_, t_real, s_real);
    const std::size_t eager_meta  = metadata_bytes_for(t_real, s_real);
    const std::size_t eager_act   = activation_bytes_for(
        params_->config, t_real, s_real, eager_swa_plan, eager_full_plan, eager_op_ws);
    const std::size_t eager_total = checked_add_size(eager_meta, eager_act);

    DeviceBuffer eager_buf(device_->device(), eager_total);
    eager_buf.fill(0);
    peak_workspace_bytes_ = std::max(peak_workspace_bytes_, workspace_buffer_.size() + eager_total);

    MemoryArena meta_arena(eager_buf.span().subspan(0, eager_meta));
    Tensor d_ids          = meta_arena.alloc(DType::I32, {t_real}, kAlign);
    Tensor d_positions    = meta_arena.alloc(DType::I32, {t_real}, kAlign);
    Tensor d_cu_seqlens   = meta_arena.alloc(DType::I32, {s_real + 1}, kAlign);
    Tensor d_num_seqs     = meta_arena.alloc(DType::I32, {1}, kAlign);
    Tensor d_total_tokens = meta_arena.alloc(DType::I32, {1}, kAlign);

    std::vector<std::int32_t> h_ids(static_cast<std::size_t>(t_real));
    std::vector<std::int32_t> h_pos(static_cast<std::size_t>(t_real));
    std::vector<std::int32_t> h_cu(static_cast<std::size_t>(s_real) + 1U);
    std::int32_t cursor = 0;
    h_cu[0]             = 0;
    for (std::size_t s = 0; s < sequences.size(); ++s) {
        const auto& toks = sequences[s].tokens;
        const auto len   = static_cast<std::int32_t>(toks.size());
        std::memcpy(h_ids.data() + cursor, toks.data(),
                    static_cast<std::size_t>(len) * sizeof(std::int32_t));
        mask_placeholders(h_ids.data() + cursor, len, sequences[s].vision);
        for (std::int32_t p = 0; p < len; ++p) {
            h_pos[static_cast<std::size_t>(cursor + p)] = p;
        }
        cursor += len;
        h_cu[s + 1U] = cursor;
    }

    copy_bytes(MemorySpan(d_ids.data, h_ids.size() * sizeof(std::int32_t), device_->device()),
               ConstMemorySpan(h_ids.data(), h_ids.size() * sizeof(std::int32_t), Device::cpu()),
               exec);
    copy_bytes(MemorySpan(d_positions.data, h_pos.size() * sizeof(std::int32_t), device_->device()),
               ConstMemorySpan(h_pos.data(), h_pos.size() * sizeof(std::int32_t), Device::cpu()),
               exec);
    copy_bytes(MemorySpan(d_cu_seqlens.data, h_cu.size() * sizeof(std::int32_t), device_->device()),
               ConstMemorySpan(h_cu.data(), h_cu.size() * sizeof(std::int32_t), Device::cpu()),
               exec);
    copy_bytes(MemorySpan(d_num_seqs.data, sizeof(std::int32_t), device_->device()),
               ConstMemorySpan(&s_real, sizeof(std::int32_t), Device::cpu()), exec);
    copy_bytes(MemorySpan(d_total_tokens.data, sizeof(std::int32_t), device_->device()),
               ConstMemorySpan(&t_real, sizeof(std::int32_t), Device::cpu()), exec);

    auto views = layout_activation_views(eager_buf.span().subspan(eager_meta), t_real, s_real,
                                         eager_op_ws, d_ids, d_positions, d_cu_seqlens, d_num_seqs,
                                         d_total_tokens);
    run_forward(views, t_real, s_real, exec, vis_splice ? &(*vis_splice) : nullptr);

    if (fast_gpu_normalized) {
        std::vector<float> host_out(static_cast<std::size_t>(s_real) * native_dim);
        const std::size_t out_bytes = host_out.size() * sizeof(float);
        copy_bytes(MemorySpan(host_out.data(), out_bytes, Device::cpu()),
                   ConstMemorySpan(views.out_fp32.data, out_bytes, device_->device()), exec);
        unpack_outputs(sequences, true, host_out.data(), nullptr);
    } else {
        std::vector<std::uint16_t> host_out(static_cast<std::size_t>(s_real) * native_dim);
        const std::size_t out_bytes = host_out.size() * sizeof(std::uint16_t);
        copy_bytes(MemorySpan(host_out.data(), out_bytes, Device::cpu()),
                   ConstMemorySpan(views.proj_buf.data, out_bytes, device_->device()), exec);
        unpack_outputs(sequences, false, nullptr, host_out.data());
    }
    ++eager_launches_;

    return BatchExecutionStats{
        .used_cuda_graph = false,
        .bucket_cap      = t_real,
        .seqs            = static_cast<std::uint32_t>(s_real),
        .tokens          = static_cast<std::uint32_t>(t_real),
    };
}

} // namespace ninfer::models::gemma_embedding2
