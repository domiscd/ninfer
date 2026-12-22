#include "models/gemma_embedding2/definition.h"

#include "models/common/bindings.h"
#include "models/gemma_embedding2/spec.h"
#include "ninfer/ops/weight_input.h"

#include <array>
#include <cmath>
#include <cstring>
#include <set>
#include <string>
#include <utility>

namespace ninfer::models::gemma_embedding2 {
namespace {

using artifact::ArtifactError;

FrontendResources bind_resources(artifact::Binder& binder, const Config& config) {
    const auto read_text = [&](std::string_view component, std::string_view role) {
        const auto data = binder.resource_bytes(binder.resource(component, role));
        return std::string_view(reinterpret_cast<const char*>(data.data()), data.size());
    };

    FrontendResources out;
    out.tokenizer_json        = read_text(spec::kComponent, spec::resources::kTokenizerRole);
    out.tokenizer_config_json = read_text(spec::kComponent, spec::resources::kTokenizerConfigRole);
    if (config.vision) {
        out.processor_config_json =
            read_text(spec::kVisionComponent, spec::vision::resources::kProcessorConfigRole);
    }
    if (config.audio) {
        out.preprocessor_config_json =
            read_text(spec::kAudioComponent, spec::audio::resources::kPreprocessorConfigRole);
    }

    auto tokenizer = std::make_shared<const text::Tokenizer>(
        text::TokenizerResources{out.tokenizer_json, out.tokenizer_config_json});
    const auto count = tokenizer->vocab_size();
    if (count == 0 || count > config.vocab_size || !tokenizer->has_exact_token_domain(count)) {
        throw ArtifactError(
            "GemmaEmbedding2 tokenizer must expose a contiguous public domain within vocab_size");
    }
    for (const auto special :
         {config.pad_token_id, config.bos_token_id, config.eos_token_id, config.unk_token_id}) {
        if (!tokenizer->is_valid_token(special)) {
            throw ArtifactError("GemmaEmbedding2 special token id " + std::to_string(special) +
                                " is outside tokenizer domain");
        }
    }
    if (config.vision) {
        for (const auto special :
             {config.vision->boi_token_id, config.vision->eoi_token_id,
              config.vision->image_token_id, config.vision->video_token_id}) {
            if (!tokenizer->is_valid_token(special)) {
                throw ArtifactError("GemmaEmbedding2 vision special token id " +
                                    std::to_string(special) + " is outside tokenizer domain");
            }
        }
    }
    if (config.audio) {
        for (const auto special :
             {config.audio->boa_token_id, config.audio->eoa_token_id,
              config.audio->audio_token_id}) {
            if (!tokenizer->is_valid_token(special)) {
                throw ArtifactError("GemmaEmbedding2 audio special token id " +
                                    std::to_string(special) + " is outside tokenizer domain");
            }
        }
    }
    out.tokenizer          = std::move(tokenizer);
    out.public_token_count = static_cast<std::uint32_t>(count);
    return out;
}

ModelWeights bind_weights(Bindings& b, const Config& config, std::vector<float>& layer_scales,
                          std::vector<AudioLayerClipBounds>& audio_clips) {
    namespace bk = spec::bindings;
    namespace uk = spec::uses_inputs;

    const auto v     = std::uint64_t{config.vocab_size};
    const auto h     = std::uint64_t{config.hidden_size};
    const auto inter = std::uint64_t{config.intermediate_size};
    const auto h_ple = std::uint64_t{config.hidden_size_per_layer_input};
    const auto layers = std::uint64_t{config.num_hidden_layers};
    const auto out_d  = std::uint64_t{config.output_dim};

    ModelWeights w{};
    w.embedding = b.direct(std::string(bk::kEmbedding), {v, h}, QType::BF16);
    w.per_layer_model_proj =
        b.parameter(std::string(bk::kPerLayerModelProj), {layers * h_ple, h},
                    {std::string(uk::kEmbeddingScaled)}, QType::BF16);
    w.per_layer_proj_norm =
        b.direct(std::string(bk::kPerLayerProjNorm), {h_ple}, QType::BF16);
    w.final_norm = b.direct(std::string(bk::kFinalNorm), {h}, QType::BF16);
    w.output_proj =
        b.parameter(std::string(bk::kOutputProj), {out_d, h}, {std::string(uk::kPooledHidden)},
                    QType::BF16);

    w.layers.reserve(config.num_hidden_layers);
    layer_scales.reserve(config.num_hidden_layers);
    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        const auto d     = std::uint64_t{config.head_dim(i)};
        const auto q_dim = std::uint64_t{config.query_dim(i)};
        const auto kv_d  = std::uint64_t{config.kv_dim(i)};

        const std::string attn_in   = uk::layer_input(i, uk::kAttnInput);
        const std::string attn_out  = uk::layer_input(i, uk::kAttnOutput);
        const std::string ffn_in    = uk::layer_input(i, uk::kFfnInput);
        const std::string ffn_act   = uk::layer_input(i, uk::kFfnAct);
        const std::string ple_gate  = uk::layer_input(i, uk::kPleGateInput);
        const std::string ple_proj  = uk::layer_input(i, uk::kPleProjInput);

        LayerWeights lw{};
        lw.attn_input_norm = b.direct(bk::layer_binding(i, bk::kAttnInputNorm), {h}, QType::BF16);
        lw.attn_query =
            b.parameter(bk::layer_binding(i, bk::kAttnQuery), {q_dim, h}, {attn_in}, QType::BF16);
        lw.attn_key =
            b.parameter(bk::layer_binding(i, bk::kAttnKey), {kv_d, h}, {attn_in}, QType::BF16);
        lw.attn_value =
            b.parameter(bk::layer_binding(i, bk::kAttnValue), {kv_d, h}, {attn_in}, QType::BF16);
        lw.attn_q_norm = b.direct(bk::layer_binding(i, bk::kAttnQNorm), {d}, QType::BF16);
        lw.attn_k_norm = b.direct(bk::layer_binding(i, bk::kAttnKNorm), {d}, QType::BF16);
        lw.attn_output =
            b.parameter(bk::layer_binding(i, bk::kAttnOutput), {h, q_dim}, {attn_out}, QType::BF16);
        lw.attn_post_norm = b.direct(bk::layer_binding(i, bk::kAttnPostNorm), {h}, QType::BF16);
        lw.ffn_input_norm = b.direct(bk::layer_binding(i, bk::kFfnInputNorm), {h}, QType::BF16);
        lw.ffn_gate =
            b.parameter(bk::layer_binding(i, bk::kFfnGate), {inter, h}, {ffn_in}, QType::BF16);
        lw.ffn_up =
            b.parameter(bk::layer_binding(i, bk::kFfnUp), {inter, h}, {ffn_in}, QType::BF16);
        lw.ffn_down =
            b.parameter(bk::layer_binding(i, bk::kFfnDown), {h, inter}, {ffn_act}, QType::BF16);
        lw.ffn_post_norm = b.direct(bk::layer_binding(i, bk::kFfnPostNorm), {h}, QType::BF16);
        lw.ple_input_gate = b.parameter(bk::layer_binding(i, bk::kPleInputGate), {h_ple, h},
                                        {ple_gate}, QType::BF16);
        lw.ple_proj =
            b.parameter(bk::layer_binding(i, bk::kPleProj), {h, h_ple}, {ple_proj}, QType::BF16);
        lw.ple_post_norm = b.direct(bk::layer_binding(i, bk::kPlePostNorm), {h}, QType::BF16);
        lw.layer_output_scale =
            b.direct(bk::layer_binding(i, bk::kLayerOutputScale), {1}, QType::FP32);

        const float scale =
            b.binder.values(b.at(lw.layer_output_scale).reference.binding, QType::FP32)
                .scalar_f32();
        if (!std::isfinite(scale)) {
            throw ArtifactError("GemmaEmbedding2 layer " + std::to_string(i) +
                                " layer_output_scale must be finite FP32");
        }
        layer_scales.push_back(scale);
        w.layers.push_back(lw);
    }

    if (config.vision) {
        namespace vbk = spec::vision::bindings;
        namespace vuk = spec::vision::uses_inputs;
        const auto& vc = *config.vision;
        const auto vh     = std::uint64_t{vc.hidden_size};
        const auto vinter = std::uint64_t{vc.intermediate_size};
        const auto vq     = std::uint64_t{vc.num_attention_heads} * vc.head_dim;
        const auto vd     = std::uint64_t{vc.head_dim};
        const auto vpf    = std::uint64_t{vc.patch_features()};
        const auto vpos   = std::uint64_t{vc.position_embedding_size};

        VisionWeights vw{};
        vw.patch_input_proj = b.parameter(std::string(vbk::kPatchInputProj), {vh, vpf},
                                          {std::string(vuk::kPatchPixels)}, QType::BF16);
        vw.patch_pos_table =
            b.direct(std::string(vbk::kPatchPosTable), {2U, vpos, vh}, QType::BF16);
        vw.embed_vision_proj = b.parameter(std::string(vbk::kEmbedVisionProj), {h, vh},
                                           {std::string(vuk::kPooledNorm)}, QType::BF16);

        vw.layers.reserve(vc.num_hidden_layers);
        for (std::uint32_t i = 0; i < vc.num_hidden_layers; ++i) {
            const std::string attn_in  = vuk::layer_input(i, vuk::kAttnInput);
            const std::string attn_out = vuk::layer_input(i, vuk::kAttnOutput);
            const std::string ffn_in   = vuk::layer_input(i, vuk::kFfnInput);
            const std::string ffn_act  = vuk::layer_input(i, vuk::kFfnAct);

            VisionLayerWeights vlw{};
            vlw.attn_input_norm =
                b.direct(vbk::layer_binding(i, vbk::kAttnInputNorm), {vh}, QType::BF16);
            vlw.attn_query = b.parameter(vbk::layer_binding(i, vbk::kAttnQuery), {vq, vh},
                                         {attn_in}, QType::BF16);
            vlw.attn_key   = b.parameter(vbk::layer_binding(i, vbk::kAttnKey), {vq, vh}, {attn_in},
                                         QType::BF16);
            vlw.attn_value = b.parameter(vbk::layer_binding(i, vbk::kAttnValue), {vq, vh},
                                         {attn_in}, QType::BF16);
            vlw.attn_q_norm = b.direct(vbk::layer_binding(i, vbk::kAttnQNorm), {vd}, QType::BF16);
            vlw.attn_k_norm = b.direct(vbk::layer_binding(i, vbk::kAttnKNorm), {vd}, QType::BF16);
            vlw.attn_output = b.parameter(vbk::layer_binding(i, vbk::kAttnOutput), {vh, vq},
                                          {attn_out}, QType::BF16);
            vlw.attn_post_norm =
                b.direct(vbk::layer_binding(i, vbk::kAttnPostNorm), {vh}, QType::BF16);
            vlw.ffn_input_norm =
                b.direct(vbk::layer_binding(i, vbk::kFfnInputNorm), {vh}, QType::BF16);
            vlw.ffn_gate = b.parameter(vbk::layer_binding(i, vbk::kFfnGate), {vinter, vh}, {ffn_in},
                                       QType::BF16);
            vlw.ffn_up   = b.parameter(vbk::layer_binding(i, vbk::kFfnUp), {vinter, vh}, {ffn_in},
                                       QType::BF16);
            vlw.ffn_down = b.parameter(vbk::layer_binding(i, vbk::kFfnDown), {vh, vinter},
                                       {ffn_act}, QType::BF16);
            vlw.ffn_post_norm =
                b.direct(vbk::layer_binding(i, vbk::kFfnPostNorm), {vh}, QType::BF16);
            vw.layers.push_back(vlw);
        }
        w.vision = std::move(vw);
    }

    if (config.audio) {
        namespace abk = spec::audio::bindings;
        namespace auk = spec::audio::uses_inputs;
        const auto& ac    = *config.audio;
        const auto ah     = std::uint64_t{ac.hidden_size};
        const auto ainter = std::uint64_t{ac.intermediate_size};
        const auto ad     = std::uint64_t{ac.head_dim};
        const auto c0     = std::uint64_t{ac.sscp_channels0};
        const auto c1     = std::uint64_t{ac.sscp_channels1};
        const auto sflat  = std::uint64_t{ac.sscp_flat_dim()};
        const auto conv_k = std::uint64_t{ac.conv_kernel_size};
        const auto aout   = std::uint64_t{ac.output_proj_dims};

        AudioWeights aw{};
        aw.sscp_l0_conv = b.direct(std::string(abk::kSscpL0Conv), {c0, 1U, 3U, 3U}, QType::BF16);
        aw.sscp_l0_norm = b.direct(std::string(abk::kSscpL0Norm), {c0}, QType::BF16);
        aw.sscp_l1_conv = b.direct(std::string(abk::kSscpL1Conv), {c1, c0, 3U, 3U}, QType::BF16);
        aw.sscp_l1_norm = b.direct(std::string(abk::kSscpL1Norm), {c1}, QType::BF16);
        aw.sscp_input_proj = b.parameter(std::string(abk::kSscpInputProj), {ah, sflat},
                                         {std::string(auk::kSscpFlat)}, QType::BF16);
        aw.output_proj_weight = b.parameter(std::string(abk::kOutputProjWeight), {aout, ah},
                                            {std::string(auk::kEncoderOut)}, QType::BF16);
        aw.output_proj_bias = b.direct(std::string(abk::kOutputProjBias), {aout}, QType::BF16);
        aw.embed_audio_proj = b.parameter(std::string(abk::kEmbedAudioProj), {h, aout},
                                          {std::string(auk::kOutputNorm)}, QType::BF16);

        aw.layers.reserve(ac.num_hidden_layers);
        audio_clips.reserve(ac.num_hidden_layers);
        for (std::uint32_t i = 0; i < ac.num_hidden_layers; ++i) {
            const std::string ff1_in   = auk::layer_input(i, auk::kFf1In);
            const std::string ff1_act  = auk::layer_input(i, auk::kFf1Act);
            const std::string attn_in  = auk::layer_input(i, auk::kAttnIn);
            const std::string rel_in   = auk::layer_input(i, auk::kRelPosEmb);
            const std::string attn_out = auk::layer_input(i, auk::kAttnOut);
            const std::string lc_in    = auk::layer_input(i, auk::kLconvIn);
            const std::string lc_act   = auk::layer_input(i, auk::kLconvAct);
            const std::string ff2_in   = auk::layer_input(i, auk::kFf2In);
            const std::string ff2_act  = auk::layer_input(i, auk::kFf2Act);

            AudioLayerWeights alw{};
            alw.ff1_pre_norm =
                b.direct(abk::layer_binding(i, abk::kFf1PreNorm), {ah}, QType::BF16);
            alw.ff1_linear1 = b.parameter(abk::layer_binding(i, abk::kFf1Linear1), {ainter, ah},
                                          {ff1_in}, QType::BF16);
            alw.ff1_linear2 = b.parameter(abk::layer_binding(i, abk::kFf1Linear2), {ah, ainter},
                                          {ff1_act}, QType::BF16);
            alw.ff1_post_norm =
                b.direct(abk::layer_binding(i, abk::kFf1PostNorm), {ah}, QType::BF16);
            alw.attn_pre_norm =
                b.direct(abk::layer_binding(i, abk::kAttnPreNorm), {ah}, QType::BF16);
            alw.attn_query = b.parameter(abk::layer_binding(i, abk::kAttnQuery), {ah, ah},
                                         {attn_in}, QType::BF16);
            alw.attn_key = b.parameter(abk::layer_binding(i, abk::kAttnKey), {ah, ah}, {attn_in},
                                       QType::BF16);
            alw.attn_value = b.parameter(abk::layer_binding(i, abk::kAttnValue), {ah, ah},
                                         {attn_in}, QType::BF16);
            alw.attn_relative_k_proj = b.parameter(abk::layer_binding(i, abk::kAttnRelativeKProj),
                                                   {ah, ah}, {rel_in}, QType::BF16);
            alw.attn_per_dim_scale =
                b.direct(abk::layer_binding(i, abk::kAttnPerDimScale), {ad}, QType::BF16);
            alw.attn_post = b.parameter(abk::layer_binding(i, abk::kAttnPost), {ah, ah},
                                        {attn_out}, QType::BF16);
            alw.attn_post_norm =
                b.direct(abk::layer_binding(i, abk::kAttnPostNorm), {ah}, QType::BF16);
            alw.lconv_pre_norm =
                b.direct(abk::layer_binding(i, abk::kLconvPreNorm), {ah}, QType::BF16);
            alw.lconv_linear_start = b.parameter(abk::layer_binding(i, abk::kLconvLinearStart),
                                                 {2U * ah, ah}, {lc_in}, QType::BF16);
            alw.lconv_depthwise_conv =
                b.direct(abk::layer_binding(i, abk::kLconvDepthwise), {ah, 1U, conv_k},
                         QType::BF16);
            alw.lconv_conv_norm =
                b.direct(abk::layer_binding(i, abk::kLconvConvNorm), {ah}, QType::BF16);
            alw.lconv_linear_end = b.parameter(abk::layer_binding(i, abk::kLconvLinearEnd),
                                               {ah, ah}, {lc_act}, QType::BF16);
            alw.ff2_pre_norm =
                b.direct(abk::layer_binding(i, abk::kFf2PreNorm), {ah}, QType::BF16);
            alw.ff2_linear1 = b.parameter(abk::layer_binding(i, abk::kFf2Linear1), {ainter, ah},
                                          {ff2_in}, QType::BF16);
            alw.ff2_linear2 = b.parameter(abk::layer_binding(i, abk::kFf2Linear2), {ah, ainter},
                                          {ff2_act}, QType::BF16);
            alw.ff2_post_norm =
                b.direct(abk::layer_binding(i, abk::kFf2PostNorm), {ah}, QType::BF16);
            alw.norm_out = b.direct(abk::layer_binding(i, abk::kNormOut), {ah}, QType::BF16);
            alw.clip_bounds = b.direct(abk::layer_binding(i, abk::kClipBounds),
                                       {spec::audio::kClipLinearCount, 4U}, QType::FP32);

            const auto raw_clips =
                b.binder.values(b.at(alw.clip_bounds).reference.binding, QType::FP32);
            constexpr std::size_t kExpectedElems = spec::audio::kClipLinearCount * 4U;
            if (raw_clips.elements != kExpectedElems ||
                raw_clips.data.size() != kExpectedElems * sizeof(float)) {
                throw ArtifactError("GemmaEmbedding2 audio layer " + std::to_string(i) +
                                    " clip_bounds must contain 40 FP32 values");
            }
            std::array<float, kExpectedElems> vals{};
            std::memcpy(vals.data(), raw_clips.data.data(), raw_clips.data.size());
            AudioLayerClipBounds layer_clips{};
            for (std::size_t k = 0; k < spec::audio::kClipLinearCount; ++k) {
                ClipBounds cb{
                    .input_min  = vals[k * 4U + 0U],
                    .input_max  = vals[k * 4U + 1U],
                    .output_min = vals[k * 4U + 2U],
                    .output_max = vals[k * 4U + 3U],
                };
                if (!std::isfinite(cb.input_min) || !std::isfinite(cb.input_max) ||
                    !std::isfinite(cb.output_min) || !std::isfinite(cb.output_max) ||
                    cb.input_min > cb.input_max || cb.output_min > cb.output_max) {
                    throw ArtifactError("GemmaEmbedding2 audio layer " + std::to_string(i) +
                                        " clip_bounds[" + std::to_string(k) + "] invalid");
                }
                layer_clips.linears[k] = cb;
            }
            audio_clips.push_back(layer_clips);
            aw.layers.push_back(alw);
        }
        w.audio = std::move(aw);
    }

    return w;
}

} // namespace

struct ModelDefinition::Impl {
    // Kept first so string_views in resources outlive everything that references them.
    artifact::PreparedResources prepared_resources;
    artifact::ArtifactId artifact_id{};
    artifact::MaterializationStats resource_stats{};
    Config config;
    ModelWeights weights;
    FrontendResources resources;
    InstanceInfo info;
    std::vector<float> layer_output_scales;
    std::vector<AudioLayerClipBounds> audio_layer_clip_bounds;
    std::vector<artifact::ParameterReference> references;
    std::vector<WeightParent> parents;
    std::vector<BoundWeight> descriptions;
};

ModelDefinition::ModelDefinition(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

ModelDefinition::~ModelDefinition() = default;

const Config& ModelDefinition::config() const noexcept { return impl_->config; }

const ModelWeights& ModelDefinition::weights() const noexcept { return impl_->weights; }

const FrontendResources& ModelDefinition::resources() const noexcept { return impl_->resources; }

const InstanceInfo& ModelDefinition::info() const noexcept { return impl_->info; }

const artifact::ArtifactId& ModelDefinition::artifact_id() const noexcept {
    return impl_->artifact_id;
}

const artifact::MaterializationStats& ModelDefinition::resource_stats() const noexcept {
    return impl_->resource_stats;
}

const artifact::ParameterReference& ModelDefinition::parameter(WeightId id) const {
    return impl_->references.at(id.index);
}

std::span<const BoundWeight> ModelDefinition::weight_data() const noexcept {
    return impl_->descriptions;
}

std::span<const float> ModelDefinition::layer_output_scales() const noexcept {
    return impl_->layer_output_scales;
}

std::span<const AudioLayerClipBounds> ModelDefinition::audio_layer_clip_bounds() const noexcept {
    return impl_->audio_layer_clip_bounds;
}

std::size_t ModelDefinition::expected_physical_objects() const noexcept {
    return spec::kTotalPhysicalTensorObjects +
           (impl_->config.vision ? spec::kVisionPhysicalTensorObjects : 0U) +
           (impl_->config.audio ? spec::kAudioPhysicalTensorObjects : 0U);
}

ops::WeightInput ModelDefinition::input(WeightId id) const {
    return weight_input(impl_->descriptions, id);
}

std::shared_ptr<const ModelDefinition> read_definition(const artifact::Reader& reader,
                                                       DefinitionOptions options) {
    auto out         = std::make_unique<ModelDefinition::Impl>();
    out->artifact_id = reader.artifact_id();
    out->config      = parse_config(reader.directory(), options.load_vision, options.load_audio);

    artifact::Binder binder(reader);
    out->resources = bind_resources(binder, out->config);

    Bindings bindings(binder);
    out->weights =
        bind_weights(bindings, out->config, out->layer_output_scales, out->audio_layer_clip_bounds);

    auto pending            = std::move(bindings.weights);
    out->prepared_resources = std::move(binder).finish();

    out->info.name =
        reader.directory().metadata.value("name", std::string(spec::kArchitecture));
    out->info.native_context    = out->config.trained_context_length;
    out->info.position_capacity = out->config.max_position_embeddings;
    out->info.embedding_dim     = out->config.output_dim;
    out->info.supports_vision   = out->config.vision.has_value();
    out->info.supports_audio    = out->config.audio.has_value();

    out->parents.resize(reader.directory().objects.size());
    out->references.reserve(pending.size());
    out->descriptions.reserve(pending.size());

    std::set<std::size_t> unique_tensor_objects;
    for (auto& parameter : pending) {
        WeightView view{parameter.reference.shape, {}};
        for (const auto& part : parameter.reference.binding.parts) {
            unique_tensor_objects.insert(part.object.index);
            auto& parent = out->parents.at(part.object.index);
            if (!parent.geometry.elements) {
                parent.geometry = reader.geometry(part.object);
            }
            if (parent.geometry.layout != QuantLayout::Contiguous) {
                throw ArtifactError(parameter.reference.name +
                                    ": GemmaEmbedding2 requires contiguous_le_v1 storage layout");
            }
            view.parts.push_back({&parent, part.begin, part.end});
        }
        out->descriptions.push_back({parameter.reference.name, std::move(parameter.source_objects),
                                     std::move(view), std::move(parameter.uses)});
        out->references.push_back(std::move(parameter.reference));
    }

    const std::size_t expected_logical =
        spec::kTotalLogicalParameters +
        (out->config.vision ? spec::kVisionLogicalParameters : 0U) +
        (out->config.audio ? spec::kAudioLogicalParameters : 0U);
    const std::size_t expected_physical =
        spec::kTotalPhysicalTensorObjects +
        (out->config.vision ? spec::kVisionPhysicalTensorObjects : 0U) +
        (out->config.audio ? spec::kAudioPhysicalTensorObjects : 0U);
    if (out->descriptions.size() != expected_logical) {
        throw ArtifactError("GemmaEmbedding2 expected " + std::to_string(expected_logical) +
                            " logical parameters, bound " +
                            std::to_string(out->descriptions.size()));
    }
    if (unique_tensor_objects.size() != expected_physical) {
        throw ArtifactError("GemmaEmbedding2 expected " + std::to_string(expected_physical) +
                            " physical tensor objects, resolved " +
                            std::to_string(unique_tensor_objects.size()));
    }

    // Validate packed QKV and FFN gate+up contiguity eagerly at definition time.
    for (std::uint32_t i = 0; i < out->config.num_hidden_layers; ++i) {
        const auto& lw = out->weights.layers[i];
        try {
            const std::array qkv{
                weight_input(out->descriptions, lw.attn_query),
                weight_input(out->descriptions, lw.attn_key),
                weight_input(out->descriptions, lw.attn_value),
            };
            (void)ops::describe_linear_weight(qkv);
        } catch (const std::exception& error) {
            throw ArtifactError("GemmaEmbedding2 layer " + std::to_string(i) +
                                " packed QKV binding invalid: " + error.what());
        }
        try {
            const std::array gate_up{
                weight_input(out->descriptions, lw.ffn_gate),
                weight_input(out->descriptions, lw.ffn_up),
            };
            (void)ops::describe_linear_weight(gate_up);
        } catch (const std::exception& error) {
            throw ArtifactError("GemmaEmbedding2 layer " + std::to_string(i) +
                                " packed FFN gate+up binding invalid: " + error.what());
        }
    }
    if (out->weights.vision) {
        const auto& vw = *out->weights.vision;
        for (std::uint32_t i = 0; i < vw.layers.size(); ++i) {
            const auto& vlw = vw.layers[i];
            try {
                const std::array qkv{
                    weight_input(out->descriptions, vlw.attn_query),
                    weight_input(out->descriptions, vlw.attn_key),
                    weight_input(out->descriptions, vlw.attn_value),
                };
                (void)ops::describe_linear_weight(qkv);
            } catch (const std::exception& error) {
                throw ArtifactError("GemmaEmbedding2 vision layer " + std::to_string(i) +
                                    " packed QKV binding invalid: " + error.what());
            }
            try {
                const std::array gate_up{
                    weight_input(out->descriptions, vlw.ffn_gate),
                    weight_input(out->descriptions, vlw.ffn_up),
                };
                (void)ops::describe_linear_weight(gate_up);
            } catch (const std::exception& error) {
                throw ArtifactError("GemmaEmbedding2 vision layer " + std::to_string(i) +
                                    " packed FFN gate+up binding invalid: " + error.what());
            }
        }
    }
    if (out->weights.audio) {
        const auto& aw = *out->weights.audio;
        for (std::uint32_t i = 0; i < aw.layers.size(); ++i) {
            const auto& alw = aw.layers[i];
            try {
                const std::array qkv{
                    weight_input(out->descriptions, alw.attn_query),
                    weight_input(out->descriptions, alw.attn_key),
                    weight_input(out->descriptions, alw.attn_value),
                };
                (void)ops::describe_linear_weight(qkv);
            } catch (const std::exception& error) {
                throw ArtifactError("GemmaEmbedding2 audio layer " + std::to_string(i) +
                                    " packed QKV binding invalid: " + error.what());
            }
        }
    }

    out->prepared_resources.source = nullptr;
    auto& stats                    = out->resource_stats;
    stats.file_bytes               = reader.file_bytes();
    stats.read_bytes               = out->prepared_resources.read_bytes;
    stats.owned_value_bytes        = out->prepared_resources.owned_value_bytes;
    stats.host_object_count        = out->prepared_resources.objects.size();
    for (const auto& resource : out->prepared_resources.objects) {
        stats.retained_host_bytes += resource.data.size();
    }

    return std::shared_ptr<const ModelDefinition>(new ModelDefinition(std::move(out)));
}

} // namespace ninfer::models::gemma_embedding2
