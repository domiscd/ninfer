#pragma once

#include "artifact/framing.h"
#include "core/buffer.h"
#include "core/device.h"
#include "core/memory.h"
#include "models/muse_glimmer/config.h"
#include "ninfer/ops/overlay.h"
#include "ninfer/types.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::muse_glimmer {

struct ParsedSubspaceLayer {
    std::uint32_t layer = 0;
    std::uint32_t rank  = 0;
    // Column-major orthonormal basis Q_col[k * hidden + i] (already transposed from [hidden, rank]).
    std::vector<float> q_cols;
    std::vector<float> w_attn;
    std::vector<float> w_shared_mlp;
    std::vector<float> attn_row_norm_scale;
    std::vector<float> shared_mlp_row_norm_scale;
};

struct ParsedOverlayFile {
    OverlayKind kind = OverlayKind::SubspaceV1;
    std::string name;
    std::string path;
    std::string architecture;
    std::string base_model;
    std::string base_artifact_id;
    std::string sha256_hex;
    std::array<std::uint8_t, 32> sha256_bytes{};
    float default_scale       = 1.0F;
    std::uint64_t file_bytes  = 0;
    std::uint32_t hidden_size = 0;
    std::uint32_t max_rank    = 0;
    bool has_row_norm_scales  = false;
    std::vector<ParsedSubspaceLayer> subspace_layers;
};

// Format a 16-byte v3 ArtifactId as a 32-character lowercase hexadecimal string.
[[nodiscard]] std::string format_artifact_id_hex(const artifact::ArtifactId& id);

// Validate overlay ID syntax (1..128 ASCII chars; no whitespace, ':', '+', '@', '/', or '\\').
void validate_overlay_id(std::string_view id);

// Pure CPU parser & validator for `.ninfer-overlay` v1 safetensors files (`subspace_v1`).
// Throws OverlayError(InvalidArgument | Unsupported | NotFound) on malformed or unsupported files.
[[nodiscard]] ParsedOverlayFile parse_overlay_file(const std::string& path,
                                                   std::uint32_t expected_hidden_size,
                                                   std::uint32_t expected_num_layers,
                                                   std::string_view expected_artifact_id_hex = {});

struct SignatureComponent {
    OverlayKind kind = OverlayKind::SubspaceV1;
    std::array<std::uint8_t, 32> sha256{};
    std::int32_t quantized_scale = 0; // round(scale * 10000)
};

[[nodiscard]] std::array<std::uint64_t, 2>
compute_overlay_signature(std::span<const SignatureComponent> components);

struct ResolvedOverlaySelection {
    ops::RowOverlayBinding binding{};
    std::array<std::uint64_t, 2> signature{0, 0};
    // RAII lease keeping active_requests incremented for the lifetime of the request.
    std::shared_ptr<void> lease;

    [[nodiscard]] bool active() const noexcept {
        return signature[0] != 0 || signature[1] != 0;
    }
};

struct SubspaceLayerPlan {
    std::uint32_t num_layers = 0;
    bool any_loaded          = false;
    std::array<bool, ops::kMaxSubspaceLayers> has_attn{};
    std::array<bool, ops::kMaxSubspaceLayers> has_shared{};

    [[nodiscard]] bool covers(const SubspaceLayerPlan& required) const noexcept {
        if (!required.any_loaded) return true;
        if (!any_loaded || num_layers != required.num_layers) return false;
        const std::uint32_t limit =
            num_layers < ops::kMaxSubspaceLayers ? num_layers : ops::kMaxSubspaceLayers;
        for (std::uint32_t l = 0; l < limit; ++l) {
            if (required.has_attn[l] && !has_attn[l]) return false;
            if (required.has_shared[l] && !has_shared[l]) return false;
        }
        return true;
    }
};

// Fixed-capacity GPU overlay registry owned by ModelShard.
// The device slot table address is allocated once at construction and never moves,
// preserving full CUDA Graph invariance across dynamic load/unload operations.
class OverlayRegistry {
public:
    OverlayRegistry(const Config& config, const artifact::ArtifactId& artifact_id,
                    DeviceContext& device);
    ~OverlayRegistry();

    OverlayRegistry(const OverlayRegistry&)            = delete;
    OverlayRegistry& operator=(const OverlayRegistry&) = delete;

    [[nodiscard]] const ops::SubspaceOverlayDeviceSlot* subspace_device_slots() const noexcept;
    [[nodiscard]] const std::string& artifact_id_hex() const noexcept { return artifact_id_hex_; }

    // Called at engine quiescence on the worker thread.
    [[nodiscard]] OverlaySlotInfo load_overlay(std::string_view id, const std::string& path,
                                               CudaExecutionView transfer);
    void unload_overlay(std::string_view id, CudaExecutionView transfer);

    // Thread-safe reads and per-request resolution.
    [[nodiscard]] std::vector<OverlaySlotInfo> list_overlays() const;
    [[nodiscard]] SubspaceLayerPlan subspace_layer_plan() const;
    [[nodiscard]] ResolvedOverlaySelection
    resolve(std::span<const OverlayRequestBinding> requests) const;

private:
    struct State;
    std::shared_ptr<State> state_;
    std::string artifact_id_hex_;
};

} // namespace ninfer::models::muse_glimmer
