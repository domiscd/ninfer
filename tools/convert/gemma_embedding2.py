"""Pure-BF16 NInfer v3 converter for EmbeddingGemma 2 (GemmaEmbedding2).

Supports both:
  1. Official HuggingFace `google/embeddinggemma-2` checkpoints (safetensors + config.json +
     tokenizer.json + tokenizer_config.json + optional vision tower + optional audio tower).
  2. Local GGUF v3 text checkpoints (`general.architecture == "gemma-embedding2"`, e.g. Ollama's
     `embeddinggemma-2` blob or `ggml-org/embeddinggemma-2-GGUF`), deterministically synthesizing
     canonical `tokenizer.json` and `tokenizer_config.json` from `tokenizer.ggml.*` metadata.

Emits a v3 `.ninfer` artifact matching `src/models/gemma_embedding2/spec.h` byte-for-byte:
  - Text component: 341 physical tensor objects (317 BF16 + 24 FP32 `layer_output_scale`) +
    2 resources, 413 logical bindings (packed `w.l{i}.attn.qkv` and `w.l{i}.ffn.gate_up`),
    218 `uses` entries with `activation_policy = "A16Only"`.
  - Optional Vision component (`gemma4_vision` + `embed_vision`): 163 physical BF16 tensor
    objects + 1 resource (`processor_config.json`), 211 logical bindings (packed
    `w.v{i}.attn.qkv` and `w.v{i}.ffn.gate_up`), 114 `uses` entries with `A16Only`.
  - Optional Audio component (`gemma4_audio` + `embed_audio`): 260 physical tensor objects
    (248 BF16 + 12 FP32 `[10, 4]` `clip_bounds` packing all 480 ClippableLinear bounds) +
    1 resource (`preprocessor_config.json`), 284 logical bindings (packed `w.a{i}.attn.qkv`),
    135 `uses` entries with `A16Only` — consuming all 752 HF audio tensors.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from math import isfinite, prod
from pathlib import Path
import time
from typing import Callable, Mapping

import torch

from tools.artifact.schema import ResourceSpec, TensorSpec
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import ArtifactWriter, DEFAULT_MAX_FILE_BYTES

from .config import expect_value, positive_float, positive_integer
from .resources import token_domain
from .sources.gguf import GgufSource, gguf_tensor_source, is_gguf_file
from .sources.logical import LogicalSource, concat_sources
from .sources.safetensors import SafetensorsSource, tensor_source

# Canonical constants matching src/models/gemma_embedding2/spec.h
ARCHITECTURE = "GemmaEmbedding2"
MODEL_TYPE = "gemma_embedding2"
COMPONENT = "text"
VISION_COMPONENT = "vision"
VISION_MODEL_TYPE = "gemma4_vision"
AUDIO_COMPONENT = "audio"
AUDIO_MODEL_TYPE = "gemma4_audio"

TOKENIZER_ROLE = "tokenizer.json"
TOKENIZER_CONFIG_ROLE = "tokenizer_config.json"
PROCESSOR_CONFIG_ROLE = "processor_config.json"
PREPROCESSOR_CONFIG_ROLE = "preprocessor_config.json"
TOKENIZER_OBJECT_ID = "r.tokenizer"
TOKENIZER_CONFIG_OBJECT_ID = "r.tokenizer_config"
PROCESSOR_CONFIG_OBJECT_ID = "r.processor_config"
PREPROCESSOR_CONFIG_OBJECT_ID = "r.preprocessor_config"

SUPPORTED_COMPONENTS = (COMPONENT, VISION_COMPONENT, AUDIO_COMPONENT)

AUDIO_CLIP_LINEARS = (
    "feed_forward1.ffw_layer_1",
    "feed_forward1.ffw_layer_2",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.post",
    "lconv1d.linear_start",
    "lconv1d.linear_end",
    "feed_forward2.ffw_layer_1",
    "feed_forward2.ffw_layer_2",
)
AUDIO_CLIP_FIELDS = ("input_min", "input_max", "output_min", "output_max")

METASPACE = "\u2581"  # U+2581 LOWER ONE EIGHTH BLOCK
TRAINED_CONTEXT_LENGTH = 8192
ATTENTION_SCALE = 1.0

_GGUF_TOKEN_TYPE_CONTROL = 3
_GGUF_TOKEN_TYPE_USER_DEFINED = 4

_STREAM_CHUNK_ELEMENTS = 4 * 1024 * 1024  # 4M elements (~8 MiB BF16 / 16 MiB FP32)


@dataclass(frozen=True, slots=True)
class PhysicalWriteJob:
    spec: TensorSpec
    source: LogicalSource
    parameters: tuple[str, ...]
    sources: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PreparedGemmaEmbedding2:
    config: dict
    components: dict
    resources: dict[str, bytes]
    jobs: tuple[PhysicalWriteJob, ...]
    bindings: dict
    uses: tuple[dict, ...]
    provenance: dict


def _snap_f32_eps(value: float) -> float:
    """Clean single-precision float32 rounding artifact (e.g. 9.999999974752427e-07 -> 1e-6)."""
    if abs(value - 1e-6) <= 1e-12:
        return 1e-6
    return float(value)


def config_from_gguf(kv: Mapping[str, object]) -> dict:
    """Parse and validate canonical `GemmaEmbedding2` text config from GGUF v3 KV metadata."""
    arch = kv.get("general.architecture")
    if arch != "gemma-embedding2":
        raise ValueError(
            f"expected GGUF general.architecture='gemma-embedding2', got {arch!r}"
        )

    pfx = "gemma-embedding2."
    tokens = kv.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list) or not tokens:
        raise ValueError("GGUF missing tokenizer.ggml.tokens")
    vocab_size = len(tokens)

    hidden = positive_integer(kv.get(pfx + "embedding_length"), pfx + "embedding_length")
    intermediate = positive_integer(
        kv.get(pfx + "feed_forward_length"), pfx + "feed_forward_length"
    )
    num_layers = positive_integer(kv.get(pfx + "block_count"), pfx + "block_count")
    num_heads = positive_integer(
        kv.get(pfx + "attention.head_count"), pfx + "attention.head_count"
    )
    kv_heads_per_layer = kv.get(pfx + "attention.head_count_kv")
    swa_pattern = kv.get(pfx + "attention.sliding_window_pattern")
    if (
        not isinstance(kv_heads_per_layer, list)
        or len(kv_heads_per_layer) != num_layers
        or not isinstance(swa_pattern, list)
        or len(swa_pattern) != num_layers
    ):
        raise ValueError("GGUF head_count_kv / sliding_window_pattern length mismatch")

    layer_types = [
        "sliding_attention" if bool(is_swa) else "full_attention"
        for is_swa in swa_pattern
    ]
    swa_kv_set = {
        int(kv_heads_per_layer[i])
        for i, lt in enumerate(layer_types)
        if lt == "sliding_attention"
    }
    full_kv_set = {
        int(kv_heads_per_layer[i])
        for i, lt in enumerate(layer_types)
        if lt == "full_attention"
    }
    if len(swa_kv_set) != 1 or len(full_kv_set) != 1:
        raise ValueError(
            f"GGUF requires uniform SWA and Full KV head counts, got swa={swa_kv_set}, full={full_kv_set}"
        )
    swa_kv_heads = positive_integer(next(iter(swa_kv_set)), "swa_num_key_value_heads")
    full_kv_heads = positive_integer(next(iter(full_kv_set)), "full_num_key_value_heads")
    if num_heads % swa_kv_heads or num_heads % full_kv_heads:
        raise ValueError("num_attention_heads must be divisible by KV head counts")

    swa_head_dim = positive_integer(
        kv.get(pfx + "attention.key_length_swa"), pfx + "attention.key_length_swa"
    )
    full_head_dim = positive_integer(
        kv.get(pfx + "attention.key_length"), pfx + "attention.key_length"
    )
    val_dim_full = positive_integer(
        kv.get(pfx + "attention.value_length", full_head_dim),
        pfx + "attention.value_length",
    )
    if val_dim_full != full_head_dim:
        raise ValueError("GGUF attention.value_length disagrees with key_length")

    gguf_swa_window = positive_integer(
        kv.get(pfx + "attention.sliding_window"), pfx + "attention.sliding_window"
    )
    if gguf_swa_window % 2 != 0:
        raise ValueError(
            f"GGUF symmetric sliding_window must be even, got {gguf_swa_window}"
        )
    sliding_window_half = gguf_swa_window // 2

    rope_theta_local = positive_float(
        kv.get(pfx + "rope.freq_base_swa"), pfx + "rope.freq_base_swa"
    )
    rope_theta_global = positive_float(
        kv.get(pfx + "rope.freq_base"), pfx + "rope.freq_base"
    )
    rms_norm_eps = _snap_f32_eps(
        positive_float(
            kv.get(pfx + "attention.layer_norm_rms_epsilon"),
            pfx + "attention.layer_norm_rms_epsilon",
        )
    )
    ple_hidden = positive_integer(
        kv.get(pfx + "embedding_length_per_layer_input"),
        pfx + "embedding_length_per_layer_input",
    )
    output_dim = positive_integer(
        kv.get(pfx + "embedding_length_out"), pfx + "embedding_length_out"
    )
    max_pos = positive_integer(
        kv.get(pfx + "context_length"), pfx + "context_length"
    )

    if kv.get(pfx + "attention.causal", False) is not False:
        raise ValueError("GemmaEmbedding2 requires bidirectional attention (causal=False)")
    if int(kv.get(pfx + "pooling_type", 1)) != 1:
        raise ValueError(
            f"GemmaEmbedding2 requires mean pooling (pooling_type=1), got {kv.get(pfx + 'pooling_type')!r}"
        )
    if int(kv.get(pfx + "attention.shared_kv_layers", 0)) != 0:
        raise ValueError("GemmaEmbedding2 does not support shared_kv_layers != 0")

    pad_id = int(kv.get("tokenizer.ggml.padding_token_id", 0))
    bos_id = int(kv.get("tokenizer.ggml.bos_token_id", 2))
    eos_id = int(kv.get("tokenizer.ggml.eos_token_id", 1))
    unk_id = int(kv.get("tokenizer.ggml.unknown_token_id", 3))
    add_bos = bool(kv.get("tokenizer.ggml.add_bos_token", True))
    add_eos = bool(kv.get("tokenizer.ggml.add_eos_token", True))
    if kv.get("tokenizer.ggml.add_space_prefix", False) is not False:
        raise ValueError("GemmaEmbedding2 requires tokenizer.ggml.add_space_prefix=False")

    return {
        "architectures": [ARCHITECTURE],
        "model_type": MODEL_TYPE,
        "vocab_size": vocab_size,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "swa_num_key_value_heads": swa_kv_heads,
        "full_num_key_value_heads": full_kv_heads,
        "swa_head_dim": swa_head_dim,
        "full_head_dim": full_head_dim,
        "sliding_window_half": sliding_window_half,
        "layer_types": layer_types,
        "rope_theta_local": rope_theta_local,
        "rope_theta_global": rope_theta_global,
        "attention_scale": ATTENTION_SCALE,
        "rms_norm_eps": rms_norm_eps,
        "hidden_size_per_layer_input": ple_hidden,
        "output_dim": output_dim,
        "pooling": "mean",
        "l2_normalize": True,
        "trained_context_length": TRAINED_CONTEXT_LENGTH,
        "max_position_embeddings": max_pos,
        "pad_token_id": pad_id,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "unk_token_id": unk_id,
        "add_bos_token": add_bos,
        "add_eos_token": add_eos,
    }


def config_from_hf(source_config: Mapping[str, object]) -> dict:
    """Parse and validate canonical `GemmaEmbedding2` text config from HF `config.json`."""
    architectures = source_config.get("architectures")
    model_type = source_config.get("model_type")
    if model_type not in ("embedding_gemma2", "embedding_gemma2_text") and (
        not isinstance(architectures, list)
        or not any(
            a in ("EmbeddingGemma2Model", "EmbeddingGemma2TextModel")
            for a in architectures
        )
    ):
        raise ValueError(
            f"expected EmbeddingGemma2 config, got model_type={model_type!r}, architectures={architectures!r}"
        )

    raw = source_config.get("text_config", source_config)
    if not isinstance(raw, Mapping):
        raise ValueError("HF config.json text_config must be an object")

    expect_value(raw, "attention_bias", False, "gemma_embedding2")
    if "hidden_activation" in raw:
        expect_value(raw, "hidden_activation", "gelu_pytorch_tanh", "gemma_embedding2")

    vocab_size = positive_integer(raw.get("vocab_size"), "gemma_embedding2.vocab_size")
    hidden = positive_integer(raw.get("hidden_size"), "gemma_embedding2.hidden_size")
    intermediate = positive_integer(
        raw.get("intermediate_size"), "gemma_embedding2.intermediate_size"
    )
    num_layers = positive_integer(
        raw.get("num_hidden_layers"), "gemma_embedding2.num_hidden_layers"
    )
    num_heads = positive_integer(
        raw.get("num_attention_heads"), "gemma_embedding2.num_attention_heads"
    )
    swa_kv_heads = positive_integer(
        raw.get("num_key_value_heads"), "gemma_embedding2.num_key_value_heads"
    )
    swa_head_dim = positive_integer(raw.get("head_dim"), "gemma_embedding2.head_dim")
    sliding_window_half = positive_integer(
        raw.get("sliding_window"), "gemma_embedding2.sliding_window"
    )

    layer_types = raw.get("layer_types")
    if (
        not isinstance(layer_types, list)
        or len(layer_types) != num_layers
        or any(t not in ("sliding_attention", "full_attention") for t in layer_types)
    ):
        raise ValueError("gemma_embedding2.layer_types: invalid layer type schedule")

    per_layer_cfg = raw.get("per_layer_config", {})
    if not isinstance(per_layer_cfg, Mapping):
        raise ValueError("gemma_embedding2.per_layer_config must be an object")
    full_head_dims = set()
    full_kv_set = set()
    for i, lt in enumerate(layer_types):
        if lt != "full_attention":
            continue
        entry = per_layer_cfg.get(f"{i:02d}", per_layer_cfg.get(str(i), {}))
        full_head_dims.add(
            positive_integer(
                entry.get("head_dim", raw.get("global_head_dim", swa_head_dim)),
                f"per_layer_config[{i}].head_dim",
            )
        )
        full_kv_set.add(
            positive_integer(
                entry.get("num_key_value_heads", swa_kv_heads),
                f"per_layer_config[{i}].num_key_value_heads",
            )
        )
    if len(full_head_dims) != 1 or len(full_kv_set) != 1:
        raise ValueError(
            f"gemma_embedding2 requires uniform full-attention geometry, got dims={full_head_dims}, kv={full_kv_set}"
        )
    full_head_dim = next(iter(full_head_dims))
    full_kv_heads = next(iter(full_kv_set))
    if num_heads % swa_kv_heads or num_heads % full_kv_heads:
        raise ValueError("num_attention_heads must be divisible by KV head counts")

    rope_params = raw.get("rope_parameters", {})
    if not isinstance(rope_params, Mapping):
        raise ValueError("gemma_embedding2.rope_parameters must be an object")
    local_rope = rope_params.get("sliding_attention", {})
    global_rope = rope_params.get("full_attention", {})
    rope_theta_local = positive_float(
        local_rope.get("rope_theta", raw.get("rope_local_base_freq", 10000.0)),
        "gemma_embedding2.rope_theta_local",
    )
    rope_theta_global = positive_float(
        global_rope.get("rope_theta", raw.get("rope_theta", 1000000.0)),
        "gemma_embedding2.rope_theta_global",
    )
    rms_norm_eps = _snap_f32_eps(
        positive_float(raw.get("rms_norm_eps", 1e-6), "gemma_embedding2.rms_norm_eps")
    )
    ple_hidden = positive_integer(
        raw.get("hidden_size_per_layer_input"),
        "gemma_embedding2.hidden_size_per_layer_input",
    )
    output_dim = positive_integer(
        raw.get("embedding_dim", raw.get("output_dim")), "gemma_embedding2.embedding_dim"
    )
    max_pos = positive_integer(
        raw.get("max_position_embeddings"), "gemma_embedding2.max_position_embeddings"
    )

    pad_id = int(raw.get("pad_token_id", 0))
    bos_id = int(raw.get("bos_token_id", 2))
    eos_id = int(raw.get("eos_token_id", 1))
    unk_id = int(raw.get("unk_token_id", 3))

    return {
        "architectures": [ARCHITECTURE],
        "model_type": MODEL_TYPE,
        "vocab_size": vocab_size,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "swa_num_key_value_heads": swa_kv_heads,
        "full_num_key_value_heads": full_kv_heads,
        "swa_head_dim": swa_head_dim,
        "full_head_dim": full_head_dim,
        "sliding_window_half": sliding_window_half,
        "layer_types": list(layer_types),
        "rope_theta_local": rope_theta_local,
        "rope_theta_global": rope_theta_global,
        "attention_scale": ATTENTION_SCALE,
        "rms_norm_eps": rms_norm_eps,
        "hidden_size_per_layer_input": ple_hidden,
        "output_dim": output_dim,
        "pooling": "mean",
        "l2_normalize": True,
        "trained_context_length": TRAINED_CONTEXT_LENGTH,
        "max_position_embeddings": max_pos,
        "pad_token_id": pad_id,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "unk_token_id": unk_id,
        "add_bos_token": True,
        "add_eos_token": True,
    }


def vision_config_from_hf(
    source_config: Mapping[str, object],
    text_config: Mapping[str, object],
    processor_config: Mapping[str, object] | None = None,
) -> dict:
    """Parse and validate canonical `gemma4_vision` config from HF `config.json`."""
    raw = source_config.get("vision_config")
    if not isinstance(raw, Mapping):
        raise ValueError("HF config.json missing vision_config object")

    model_type = raw.get("model_type")
    if model_type != VISION_MODEL_TYPE:
        raise ValueError(
            f"expected vision_config.model_type={VISION_MODEL_TYPE!r}, got {model_type!r}"
        )
    expect_value(raw, "attention_bias", False, "gemma4_vision")
    if "hidden_activation" in raw:
        expect_value(raw, "hidden_activation", "gelu_pytorch_tanh", "gemma4_vision")
    if raw.get("standardize", False) is not False:
        raise ValueError("gemma4_vision requires standardize=False")
    if raw.get("use_clipped_linears", False) is not False:
        raise ValueError("gemma4_vision requires use_clipped_linears=False")

    hidden = positive_integer(raw.get("hidden_size"), "gemma4_vision.hidden_size")
    intermediate = positive_integer(
        raw.get("intermediate_size"), "gemma4_vision.intermediate_size"
    )
    num_layers = positive_integer(
        raw.get("num_hidden_layers"), "gemma4_vision.num_hidden_layers"
    )
    num_heads = positive_integer(
        raw.get("num_attention_heads"), "gemma4_vision.num_attention_heads"
    )
    kv_heads = positive_integer(
        raw.get("num_key_value_heads", num_heads), "gemma4_vision.num_key_value_heads"
    )
    head_dim = positive_integer(raw.get("head_dim"), "gemma4_vision.head_dim")
    if num_heads != kv_heads:
        raise ValueError("gemma4_vision requires num_key_value_heads == num_attention_heads")
    if num_heads * head_dim != hidden:
        raise ValueError("gemma4_vision requires num_attention_heads * head_dim == hidden_size")

    patch_size = positive_integer(raw.get("patch_size"), "gemma4_vision.patch_size")
    pooling_kernel = positive_integer(
        raw.get("pooling_kernel_size"), "gemma4_vision.pooling_kernel_size"
    )
    pos_emb_size = positive_integer(
        raw.get("position_embedding_size"), "gemma4_vision.position_embedding_size"
    )
    default_output_length = positive_integer(
        raw.get(
            "default_output_length",
            source_config.get("vision_soft_tokens_per_image", 280),
        ),
        "gemma4_vision.default_output_length",
    )
    video_default_output_length = 140
    if isinstance(processor_config, Mapping):
        vp = processor_config.get("video_processor")
        if isinstance(vp, Mapping) and "max_soft_tokens" in vp:
            video_default_output_length = positive_integer(
                vp["max_soft_tokens"], "video_processor.max_soft_tokens"
            )

    rope_params = raw.get("rope_parameters", {})
    if not isinstance(rope_params, Mapping):
        raise ValueError("gemma4_vision.rope_parameters must be an object")
    rope_type = str(rope_params.get("rope_type", "axial"))
    if rope_type != "axial":
        raise ValueError(f"gemma4_vision requires axial RoPE, got {rope_type!r}")
    rope_theta = positive_float(
        rope_params.get("rope_theta", 100.0), "gemma4_vision.rope_theta"
    )
    rms_norm_eps = _snap_f32_eps(
        positive_float(raw.get("rms_norm_eps", 1e-6), "gemma4_vision.rms_norm_eps")
    )

    boi_id = int(source_config.get("boi_token_id", 255999))
    eoi_id = int(source_config.get("eoi_token_id", 258882))
    image_id = int(source_config.get("image_token_id", 258880))
    video_id = int(source_config.get("video_token_id", 258884))

    return {
        "model_type": VISION_MODEL_TYPE,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "patch_size": patch_size,
        "pooling_kernel_size": pooling_kernel,
        "position_embedding_size": pos_emb_size,
        "default_output_length": default_output_length,
        "video_default_output_length": video_default_output_length,
        "rope_theta": rope_theta,
        "rope_type": rope_type,
        "attention_scale": ATTENTION_SCALE,
        "rms_norm_eps": rms_norm_eps,
        "hidden_activation": "gelu_pytorch_tanh",
        "standardize": False,
        "use_clipped_linears": False,
        "text_hidden_size": int(text_config["hidden_size"]),
        "boi_token_id": boi_id,
        "eoi_token_id": eoi_id,
        "image_token_id": image_id,
        "video_token_id": video_id,
    }


def audio_config_from_hf(
    source_config: Mapping[str, object],
    text_config: Mapping[str, object],
    preprocessor_config: Mapping[str, object] | None = None,
) -> dict:
    """Parse and validate canonical `gemma4_audio` config from HF `config.json`."""
    raw = source_config.get("audio_config")
    if not isinstance(raw, Mapping):
        raise ValueError("HF config.json missing audio_config object")

    model_type = raw.get("model_type")
    if model_type != AUDIO_MODEL_TYPE:
        raise ValueError(
            f"expected audio_config.model_type={AUDIO_MODEL_TYPE!r}, got {model_type!r}"
        )
    if "hidden_act" in raw:
        expect_value(raw, "hidden_act", "silu", "gemma4_audio")
    if raw.get("use_clipped_linears", True) is not True:
        raise ValueError("gemma4_audio requires use_clipped_linears=True")

    hidden = positive_integer(raw.get("hidden_size"), "gemma4_audio.hidden_size")
    intermediate = positive_integer(
        raw.get("intermediate_size", hidden * 4), "gemma4_audio.intermediate_size"
    )
    num_layers = positive_integer(
        raw.get("num_hidden_layers"), "gemma4_audio.num_hidden_layers"
    )
    num_heads = positive_integer(
        raw.get("num_attention_heads"), "gemma4_audio.num_attention_heads"
    )
    if hidden % num_heads != 0:
        raise ValueError("gemma4_audio hidden_size must be divisible by num_attention_heads")
    head_dim = hidden // num_heads

    conv_channels_raw = raw.get("subsampling_conv_channels")
    if (
        not isinstance(conv_channels_raw, list)
        or len(conv_channels_raw) != 2
        or any(not isinstance(c, int) or isinstance(c, bool) or c <= 0 for c in conv_channels_raw)
    ):
        raise ValueError("gemma4_audio.subsampling_conv_channels must be a 2-element positive int list")
    conv_channels = [int(conv_channels_raw[0]), int(conv_channels_raw[1])]

    conv_kernel = positive_integer(
        raw.get("conv_kernel_size", 5), "gemma4_audio.conv_kernel_size"
    )
    residual_weight = positive_float(
        raw.get("residual_weight", 0.5), "gemma4_audio.residual_weight"
    )
    rms_norm_eps = _snap_f32_eps(
        positive_float(raw.get("rms_norm_eps", 1e-6), "gemma4_audio.rms_norm_eps")
    )
    gradient_clipping = positive_float(
        raw.get("gradient_clipping", 1e10), "gemma4_audio.gradient_clipping"
    )
    attn_chunk = positive_integer(
        raw.get("attention_chunk_size", 12), "gemma4_audio.attention_chunk_size"
    )
    attn_left = positive_integer(
        raw.get("attention_context_left", 13), "gemma4_audio.attention_context_left"
    )
    attn_right_raw = raw.get("attention_context_right", 0)
    if type(attn_right_raw) is not int or attn_right_raw < 0:
        raise ValueError("gemma4_audio.attention_context_right must be a non-negative integer")
    if attn_right_raw != 0:
        raise ValueError("gemma4_audio requires causal attention_context_right == 0")
    attn_logit_cap = positive_float(
        raw.get("attention_logit_cap", 50.0), "gemma4_audio.attention_logit_cap"
    )
    attn_invalid_val = float(raw.get("attention_invalid_logits_value", -1e9))
    if not isfinite(attn_invalid_val):
        raise ValueError("gemma4_audio.attention_invalid_logits_value must be finite")
    output_proj_dims = positive_integer(
        raw.get("output_proj_dims"), "gemma4_audio.output_proj_dims"
    )

    feature_size = 128
    if isinstance(preprocessor_config, Mapping) and "feature_size" in preprocessor_config:
        feature_size = positive_integer(
            preprocessor_config["feature_size"], "preprocessor_config.feature_size"
        )

    boa_id = int(source_config.get("boa_token_id", 256000))
    eoa_id = int(
        source_config.get(
            "eoa_token_id", source_config.get("eoa_token_index", 258883)
        )
    )
    audio_id = int(source_config.get("audio_token_id", 258881))

    return {
        "model_type": AUDIO_MODEL_TYPE,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "head_dim": head_dim,
        "subsampling_conv_channels": conv_channels,
        "feature_size": feature_size,
        "conv_kernel_size": conv_kernel,
        "hidden_act": "silu",
        "residual_weight": residual_weight,
        "rms_norm_eps": rms_norm_eps,
        "gradient_clipping": gradient_clipping,
        "use_clipped_linears": True,
        "attention_chunk_size": attn_chunk,
        "attention_context_left": attn_left,
        "attention_context_right": attn_right_raw,
        "attention_logit_cap": attn_logit_cap,
        "attention_invalid_logits_value": attn_invalid_val,
        "output_proj_dims": output_proj_dims,
        "text_hidden_size": int(text_config["hidden_size"]),
        "boa_token_id": boa_id,
        "eoa_token_id": eoa_id,
        "audio_token_id": audio_id,
    }


def synthesize_tokenizer_resources_from_gguf(
    kv: Mapping[str, object],
) -> tuple[bytes, bytes]:
    """Deterministically synthesize canonical HF `tokenizer.json` and `tokenizer_config.json`
    from GGUF `tokenizer.ggml.*` KV metadata."""
    tok_model = kv.get("tokenizer.ggml.model")
    if tok_model != "gemma4":
        raise ValueError(
            f"expected tokenizer.ggml.model='gemma4', got {tok_model!r}"
        )
    if kv.get("tokenizer.ggml.add_space_prefix", False) is not False:
        raise ValueError("Gemma4 tokenizer requires add_space_prefix=False")

    tokens = kv.get("tokenizer.ggml.tokens")
    token_types = kv.get("tokenizer.ggml.token_type")
    raw_merges = kv.get("tokenizer.ggml.merges")
    if (
        not isinstance(tokens, list)
        or not isinstance(token_types, list)
        or not isinstance(raw_merges, list)
        or len(tokens) != len(token_types)
    ):
        raise ValueError("GGUF missing or inconsistent tokenizer.ggml arrays")

    pad_id = int(kv.get("tokenizer.ggml.padding_token_id", 0))
    eos_id = int(kv.get("tokenizer.ggml.eos_token_id", 1))
    bos_id = int(kv.get("tokenizer.ggml.bos_token_id", 2))
    unk_id = int(kv.get("tokenizer.ggml.unknown_token_id", 3))
    mask_id = int(kv.get("tokenizer.ggml.mask_token_id", 4))
    add_bos = bool(kv.get("tokenizer.ggml.add_bos_token", True))
    add_eos = bool(kv.get("tokenizer.ggml.add_eos_token", True))

    vocab = {tok: idx for idx, tok in enumerate(tokens)}
    if len(vocab) != len(tokens):
        raise ValueError("GGUF tokenizer.ggml.tokens contains duplicate entries")

    added_tokens = [
        {
            "id": idx,
            "content": tok,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for idx, (tok, tt) in enumerate(zip(tokens, token_types))
        if int(tt) in (_GGUF_TOKEN_TYPE_CONTROL, _GGUF_TOKEN_TYPE_USER_DEFINED)
    ]

    merges: list[list[str]] = []
    for entry in raw_merges:
        if not isinstance(entry, str):
            raise ValueError("GGUF tokenizer.ggml.merges entries must be strings")
        sep = entry.find(" ")
        if sep <= 0 or sep + 1 >= len(entry) or entry.find(" ", sep + 1) != -1:
            raise ValueError(f"malformed GGUF merge rule: {entry!r}")
        merges.append([entry[:sep], entry[sep + 1 :]])

    bos_tok = tokens[bos_id]
    eos_tok = tokens[eos_id]
    unk_tok = tokens[unk_id]
    pad_tok = tokens[pad_id]
    mask_tok = tokens[mask_id]

    post_processor = None
    if add_bos or add_eos:
        single = []
        pair = []
        special_map = {}
        if add_bos:
            single.append({"SpecialToken": {"id": bos_tok, "type_id": 0}})
            pair.append({"SpecialToken": {"id": bos_tok, "type_id": 0}})
            special_map[bos_tok] = {"id": bos_tok, "ids": [bos_id], "tokens": [bos_tok]}
        single.append({"Sequence": {"id": "A", "type_id": 0}})
        pair.append({"Sequence": {"id": "A", "type_id": 0}})
        if add_eos:
            single.append({"SpecialToken": {"id": eos_tok, "type_id": 0}})
            pair.append({"SpecialToken": {"id": eos_tok, "type_id": 0}})
            special_map[eos_tok] = {"id": eos_tok, "ids": [eos_id], "tokens": [eos_tok]}
        if add_bos:
            pair.append({"SpecialToken": {"id": bos_tok, "type_id": 1}})
        pair.append({"Sequence": {"id": "B", "type_id": 1}})
        if add_eos:
            pair.append({"SpecialToken": {"id": eos_tok, "type_id": 1}})
        post_processor = {
            "type": "TemplateProcessing",
            "single": single,
            "pair": pair,
            "special_tokens": special_map,
        }

    tokenizer_obj = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": {
            "type": "Replace",
            "pattern": {"String": " "},
            "content": METASPACE,
        },
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"String": " "},
            "behavior": "MergedWithPrevious",
            "invert": False,
        },
        "post_processor": post_processor,
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {
                    "type": "Replace",
                    "pattern": {"String": METASPACE},
                    "content": " ",
                },
                {"type": "ByteFallback"},
                {"type": "Fuse"},
            ],
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": unk_tok,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": True,
            "byte_fallback": True,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }

    tokenizer_config_obj = {
        "backend": "tokenizers",
        "tokenizer_class": "GemmaTokenizer",
        "bos_token": bos_tok,
        "eos_token": eos_tok,
        "pad_token": pad_tok,
        "unk_token": unk_tok,
        "mask_token": mask_tok,
        "add_bos_token": add_bos,
        "add_eos_token": add_eos,
        "padding_side": "right",
    }

    tokenizer_bytes = json.dumps(
        tokenizer_obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    tokenizer_config_bytes = (
        json.dumps(
            tokenizer_config_obj,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    return tokenizer_bytes, tokenizer_config_bytes


def _load_or_synthesize_resources(
    *,
    vocab_size: int,
    default_tok_bytes: bytes | None,
    default_tok_cfg_bytes: bytes | None,
    model_dir: Path | None,
    resource_overrides: Mapping[str, str | Path | bytes] | None,
    include_vision: bool = False,
    include_audio: bool = False,
) -> tuple[dict[str, bytes], int, tuple[int, ...]]:
    overrides = {} if resource_overrides is None else dict(resource_overrides)
    allowed = {TOKENIZER_ROLE, TOKENIZER_CONFIG_ROLE}
    if include_vision:
        allowed.add(PROCESSOR_CONFIG_ROLE)
    if include_audio:
        allowed.add(PREPROCESSOR_CONFIG_ROLE)
    extra = set(overrides) - allowed
    if extra:
        raise ValueError(f"unsupported resource override roles: {sorted(extra)}")

    def resolve(role: str, default_bytes: bytes | None) -> bytes:
        if role in overrides:
            src = overrides[role]
            data = src if isinstance(src, bytes) else Path(src).read_bytes()
        elif default_bytes is not None:
            data = default_bytes
        elif model_dir is not None and (model_dir / role).is_file():
            data = (model_dir / role).read_bytes()
        else:
            raise FileNotFoundError(f"missing required resource {role!r}")
        if not data:
            raise ValueError(f"resource {role!r} is empty")
        return data

    tok_bytes = resolve(TOKENIZER_ROLE, default_tok_bytes)
    tok_cfg_bytes = resolve(TOKENIZER_CONFIG_ROLE, default_tok_cfg_bytes)
    tok_json = json.loads(tok_bytes.decode("utf-8"))
    tok_cfg_json = json.loads(tok_cfg_bytes.decode("utf-8"))
    if not isinstance(tok_json, dict) or not isinstance(tok_cfg_json, dict):
        raise ValueError("tokenizer resources must contain JSON objects")

    count, special = token_domain(tok_json, tok_cfg_json, vocab_size)
    if count != vocab_size:
        raise ValueError(
            f"tokenizer domain size {count} disagrees with config vocab_size {vocab_size}"
        )
    out = {
        TOKENIZER_OBJECT_ID: tok_bytes,
        TOKENIZER_CONFIG_OBJECT_ID: tok_cfg_bytes,
    }
    if include_vision:
        proc_bytes = resolve(PROCESSOR_CONFIG_ROLE, None)
        proc_json = json.loads(proc_bytes.decode("utf-8"))
        if not isinstance(proc_json, dict):
            raise ValueError("processor_config.json resource must contain a JSON object")
        out[PROCESSOR_CONFIG_OBJECT_ID] = proc_bytes
    if include_audio:
        default_preproc: bytes | None = None
        if (
            PREPROCESSOR_CONFIG_ROLE not in overrides
            and (model_dir is None or not (model_dir / PREPROCESSOR_CONFIG_ROLE).is_file())
            and model_dir is not None
            and (model_dir / PROCESSOR_CONFIG_ROLE).is_file()
        ):
            proc_data = json.loads((model_dir / PROCESSOR_CONFIG_ROLE).read_text(encoding="utf-8"))
            if isinstance(proc_data, dict) and isinstance(proc_data.get("feature_extractor"), dict):
                default_preproc = (
                    json.dumps(proc_data["feature_extractor"], indent=2, sort_keys=True) + "\n"
                ).encode("utf-8")
        preproc_bytes = resolve(PREPROCESSOR_CONFIG_ROLE, default_preproc)
        preproc_json = json.loads(preproc_bytes.decode("utf-8"))
        if not isinstance(preproc_json, dict):
            raise ValueError("preprocessor_config.json resource must contain a JSON object")
        out[PREPROCESSOR_CONFIG_OBJECT_ID] = preproc_bytes
    return out, count, special


def _build_plan(
    config: dict,
    resolve_tensor: Callable[[str, tuple[int, ...], torch.dtype], LogicalSource],
    resources: dict[str, bytes],
    provenance: dict,
    *,
    vision_config: dict | None = None,
    resolve_vision_tensor: Callable[[str, tuple[int, ...], torch.dtype], LogicalSource] | None = None,
    audio_config: dict | None = None,
    resolve_audio_tensor: Callable[[str, tuple[int, ...], torch.dtype], LogicalSource] | None = None,
    resolve_audio_clip_bounds: Callable[[int], tuple[LogicalSource, tuple[str, ...]]] | None = None,
) -> PreparedGemmaEmbedding2:
    """Build physical tensor specs, logical bindings, and A16Only uses for text (+ optional vision/audio)."""
    v = config["vocab_size"]
    h = config["hidden_size"]
    inter = config["intermediate_size"]
    num_layers = config["num_hidden_layers"]
    hq = config["num_attention_heads"]
    swa_hkv = config["swa_num_key_value_heads"]
    full_hkv = config["full_num_key_value_heads"]
    swa_d = config["swa_head_dim"]
    full_d = config["full_head_dim"]
    h_ple = config["hidden_size_per_layer_input"]
    out_dim = config["output_dim"]
    layer_types = config["layer_types"]

    jobs: list[PhysicalWriteJob] = []
    bindings: dict[str, dict] = {}
    uses: list[dict] = []

    def add_single(
        obj_id: str,
        binding_name: str,
        logical_key: str,
        shape: tuple[int, ...],
        *,
        fmt: str = "bf16",
        use_input: str | None = None,
    ) -> None:
        torch_dt = torch.float32 if fmt == "fp32" else torch.bfloat16
        src = resolve_tensor(logical_key, shape, torch_dt)
        spec = TensorSpec(obj_id, shape, fmt, "contiguous_le_v1")
        jobs.append(PhysicalWriteJob(spec, src, (binding_name,), (src.label,)))
        bindings[binding_name] = {"object": obj_id}
        if use_input is not None:
            uses.append(
                {
                    "parameter": binding_name,
                    "input": use_input,
                    "activation_policy": "A16Only",
                }
            )

    def add_packed(
        obj_id: str,
        parts: list[tuple[str, str, tuple[int, ...]]],
        use_input: str,
    ) -> None:
        sources: list[LogicalSource] = []
        total_rows = 0
        cols = parts[0][2][1]
        for _, logical_key, part_shape in parts:
            if len(part_shape) != 2 or part_shape[1] != cols:
                raise ValueError(f"{obj_id}: incompatible packed part shape {part_shape}")
            sources.append(resolve_tensor(logical_key, part_shape, torch.bfloat16))
            total_rows += part_shape[0]
        packed_shape = (total_rows, cols)
        packed_src = concat_sources(sources, label=obj_id)
        spec = TensorSpec(obj_id, packed_shape, "bf16", "contiguous_le_v1")
        jobs.append(
            PhysicalWriteJob(
                spec,
                packed_src,
                tuple(b for b, _, _ in parts),
                tuple(s.label for s in sources),
            )
        )
        cursor = 0
        for binding_name, _, part_shape in parts:
            elems = prod(part_shape)
            bindings[binding_name] = {
                "parts": [{"object": obj_id, "range": [cursor, cursor + elems]}]
            }
            uses.append(
                {
                    "parameter": binding_name,
                    "input": use_input,
                    "activation_policy": "A16Only",
                }
            )
            cursor += elems

    # 5 non-layer parameters -> 5 physical objects
    add_single("w.text.embedding", "text/embedding", "embedding", (v, h))
    add_single(
        "w.text.per_layer_model_proj",
        "text/per_layer_model_proj",
        "per_layer_model_proj",
        (num_layers * h_ple, h),
        use_input="text/embedding_scaled",
    )
    add_single(
        "w.text.per_layer_proj_norm",
        "text/per_layer_proj_norm",
        "per_layer_proj_norm",
        (h_ple,),
    )
    add_single("w.text.final_norm", "text/final_norm", "final_norm", (h,))
    add_single(
        "w.text.output_proj",
        "text/output_proj",
        "output_proj",
        (out_dim, h),
        use_input="text/pooled_hidden",
    )

    # 24 layers x (17 logical parameters -> 14 physical objects)
    for il in range(num_layers):
        is_full = layer_types[il] == "full_attention"
        d = full_d if is_full else swa_d
        hkv = full_hkv if is_full else swa_hkv
        q_rows = hq * d
        kv_rows = hkv * d

        bp = f"text/layers/{il}/"
        op = f"w.l{il}."

        add_single(
            op + "attn.input_norm",
            bp + "attention/input_norm",
            f"l{il}.attn_input_norm",
            (h,),
        )
        add_packed(
            op + "attn.qkv",
            [
                (bp + "attention/query", f"l{il}.attn_query", (q_rows, h)),
                (bp + "attention/key", f"l{il}.attn_key", (kv_rows, h)),
                (bp + "attention/value", f"l{il}.attn_value", (kv_rows, h)),
            ],
            use_input=bp + "attention_input",
        )
        add_single(
            op + "attn.q_norm",
            bp + "attention/q_norm",
            f"l{il}.attn_q_norm",
            (d,),
        )
        add_single(
            op + "attn.k_norm",
            bp + "attention/k_norm",
            f"l{il}.attn_k_norm",
            (d,),
        )
        add_single(
            op + "attn.output",
            bp + "attention/output",
            f"l{il}.attn_output",
            (h, q_rows),
            use_input=bp + "attention_output",
        )
        add_single(
            op + "attn.post_norm",
            bp + "attention/post_norm",
            f"l{il}.attn_post_norm",
            (h,),
        )
        add_single(
            op + "ffn.input_norm",
            bp + "ffn/input_norm",
            f"l{il}.ffn_input_norm",
            (h,),
        )
        add_packed(
            op + "ffn.gate_up",
            [
                (bp + "ffn/gate", f"l{il}.ffn_gate", (inter, h)),
                (bp + "ffn/up", f"l{il}.ffn_up", (inter, h)),
            ],
            use_input=bp + "ffn_input",
        )
        add_single(
            op + "ffn.down",
            bp + "ffn/down",
            f"l{il}.ffn_down",
            (h, inter),
            use_input=bp + "ffn_act",
        )
        add_single(
            op + "ffn.post_norm",
            bp + "ffn/post_norm",
            f"l{il}.ffn_post_norm",
            (h,),
        )
        add_single(
            op + "ple.input_gate",
            bp + "ple/input_gate",
            f"l{il}.ple_input_gate",
            (h_ple, h),
            use_input=bp + "ple_gate_input",
        )
        add_single(
            op + "ple.proj",
            bp + "ple/proj",
            f"l{il}.ple_proj",
            (h, h_ple),
            use_input=bp + "ple_proj_input",
        )
        add_single(
            op + "ple.post_norm",
            bp + "ple/post_norm",
            f"l{il}.ple_post_norm",
            (h,),
        )
        add_single(
            op + "layer_output_scale",
            bp + "layer_output_scale",
            f"l{il}.layer_output_scale",
            (1,),
            fmt="fp32",
        )

    components = {
        COMPONENT: {
            "config": config,
            "resources": {
                TOKENIZER_ROLE: TOKENIZER_OBJECT_ID,
                TOKENIZER_CONFIG_ROLE: TOKENIZER_CONFIG_OBJECT_ID,
            },
        }
    }

    if vision_config is not None:
        if resolve_vision_tensor is None:
            raise ValueError("vision_config requires resolve_vision_tensor")
        vh = vision_config["hidden_size"]
        vinter = vision_config["intermediate_size"]
        vlayers = vision_config["num_hidden_layers"]
        vhq = vision_config["num_attention_heads"]
        vd = vision_config["head_dim"]
        vpos = vision_config["position_embedding_size"]
        vpatch = vision_config["patch_size"]
        vpatch_in = vpatch * vpatch * 3

        def add_v_single(
            obj_id: str,
            binding_name: str,
            logical_key: str,
            shape: tuple[int, ...],
            *,
            use_input: str | None = None,
        ) -> None:
            src = resolve_vision_tensor(logical_key, shape, torch.bfloat16)
            spec = TensorSpec(obj_id, shape, "bf16", "contiguous_le_v1")
            jobs.append(PhysicalWriteJob(spec, src, (binding_name,), (src.label,)))
            bindings[binding_name] = {"object": obj_id}
            if use_input is not None:
                uses.append(
                    {
                        "parameter": binding_name,
                        "input": use_input,
                        "activation_policy": "A16Only",
                    }
                )

        def add_v_packed(
            obj_id: str,
            parts: list[tuple[str, str, tuple[int, ...]]],
            use_input: str,
        ) -> None:
            sources: list[LogicalSource] = []
            total_rows = 0
            cols = parts[0][2][1]
            for _, logical_key, part_shape in parts:
                if len(part_shape) != 2 or part_shape[1] != cols:
                    raise ValueError(
                        f"{obj_id}: incompatible packed vision part shape {part_shape}"
                    )
                sources.append(resolve_vision_tensor(logical_key, part_shape, torch.bfloat16))
                total_rows += part_shape[0]
            packed_shape = (total_rows, cols)
            packed_src = concat_sources(sources, label=obj_id)
            spec = TensorSpec(obj_id, packed_shape, "bf16", "contiguous_le_v1")
            jobs.append(
                PhysicalWriteJob(
                    spec,
                    packed_src,
                    tuple(b for b, _, _ in parts),
                    tuple(s.label for s in sources),
                )
            )
            cursor = 0
            for binding_name, _, part_shape in parts:
                elems = prod(part_shape)
                bindings[binding_name] = {
                    "parts": [{"object": obj_id, "range": [cursor, cursor + elems]}]
                }
                uses.append(
                    {
                        "parameter": binding_name,
                        "input": use_input,
                        "activation_policy": "A16Only",
                    }
                )
                cursor += elems

        # 3 non-layer vision parameters -> 3 physical BF16 objects
        add_v_single(
            "w.vision.patch_embedder.input_proj",
            "vision/patch_embedder/input_proj",
            "patch_input_proj",
            (vh, vpatch_in),
            use_input="vision/patch_pixels",
        )
        add_v_single(
            "w.vision.patch_embedder.position_embedding_table",
            "vision/patch_embedder/position_embedding_table",
            "patch_pos_table",
            (2, vpos, vh),
        )
        add_v_single(
            "w.vision.embed_vision.embedding_projection",
            "vision/embed_vision/embedding_projection",
            "embed_vision_proj",
            (h, vh),
            use_input="vision/pooled_norm",
        )

        # 16 layers x (13 logical parameters -> 10 physical BF16 objects)
        vq_rows = vhq * vd
        for il in range(vlayers):
            bp = f"vision/layers/{il}/"
            op = f"w.v{il}."
            add_v_single(
                op + "attn.input_norm",
                bp + "attention/input_norm",
                f"v{il}.attn_input_norm",
                (vh,),
            )
            add_v_packed(
                op + "attn.qkv",
                [
                    (bp + "attention/query", f"v{il}.attn_query", (vq_rows, vh)),
                    (bp + "attention/key", f"v{il}.attn_key", (vq_rows, vh)),
                    (bp + "attention/value", f"v{il}.attn_value", (vq_rows, vh)),
                ],
                use_input=bp + "attention_input",
            )
            add_v_single(
                op + "attn.q_norm",
                bp + "attention/q_norm",
                f"v{il}.attn_q_norm",
                (vd,),
            )
            add_v_single(
                op + "attn.k_norm",
                bp + "attention/k_norm",
                f"v{il}.attn_k_norm",
                (vd,),
            )
            add_v_single(
                op + "attn.output",
                bp + "attention/output",
                f"v{il}.attn_output",
                (vh, vq_rows),
                use_input=bp + "attention_output",
            )
            add_v_single(
                op + "attn.post_norm",
                bp + "attention/post_norm",
                f"v{il}.attn_post_norm",
                (vh,),
            )
            add_v_single(
                op + "ffn.input_norm",
                bp + "ffn/input_norm",
                f"v{il}.ffn_input_norm",
                (vh,),
            )
            add_v_packed(
                op + "ffn.gate_up",
                [
                    (bp + "ffn/gate", f"v{il}.ffn_gate", (vinter, vh)),
                    (bp + "ffn/up", f"v{il}.ffn_up", (vinter, vh)),
                ],
                use_input=bp + "ffn_input",
            )
            add_v_single(
                op + "ffn.down",
                bp + "ffn/down",
                f"v{il}.ffn_down",
                (vh, vinter),
                use_input=bp + "ffn_act",
            )
            add_v_single(
                op + "ffn.post_norm",
                bp + "ffn/post_norm",
                f"v{il}.ffn_post_norm",
                (vh,),
            )

        components[VISION_COMPONENT] = {
            "config": vision_config,
            "resources": {
                PROCESSOR_CONFIG_ROLE: PROCESSOR_CONFIG_OBJECT_ID,
            },
        }

    if audio_config is not None:
        if resolve_audio_tensor is None or resolve_audio_clip_bounds is None:
            raise ValueError("audio_config requires resolve_audio_tensor and resolve_audio_clip_bounds")
        ah = audio_config["hidden_size"]
        ainter = audio_config["intermediate_size"]
        alayers = audio_config["num_hidden_layers"]
        ad = audio_config["head_dim"]
        c0, c1 = audio_config["subsampling_conv_channels"]
        feat = audio_config["feature_size"]
        f1 = (feat + 1) // 2
        f2 = (f1 + 1) // 2
        sscp_flat = f2 * c1
        conv_k = audio_config["conv_kernel_size"]
        aout = audio_config["output_proj_dims"]

        def add_a_single(
            obj_id: str,
            binding_name: str,
            logical_key: str,
            shape: tuple[int, ...],
            *,
            fmt: str = "bf16",
            use_input: str | None = None,
        ) -> None:
            torch_dt = torch.float32 if fmt == "fp32" else torch.bfloat16
            src = resolve_audio_tensor(logical_key, shape, torch_dt)
            spec = TensorSpec(obj_id, shape, fmt, "contiguous_le_v1")
            jobs.append(PhysicalWriteJob(spec, src, (binding_name,), (src.label,)))
            bindings[binding_name] = {"object": obj_id}
            if use_input is not None:
                uses.append(
                    {
                        "parameter": binding_name,
                        "input": use_input,
                        "activation_policy": "A16Only",
                    }
                )

        def add_a_packed(
            obj_id: str,
            parts: list[tuple[str, str, tuple[int, ...]]],
            use_input: str,
        ) -> None:
            sources: list[LogicalSource] = []
            total_rows = 0
            cols = parts[0][2][1]
            for _, logical_key, part_shape in parts:
                if len(part_shape) != 2 or part_shape[1] != cols:
                    raise ValueError(
                        f"{obj_id}: incompatible packed audio part shape {part_shape}"
                    )
                sources.append(resolve_audio_tensor(logical_key, part_shape, torch.bfloat16))
                total_rows += part_shape[0]
            packed_shape = (total_rows, cols)
            packed_src = concat_sources(sources, label=obj_id)
            spec = TensorSpec(obj_id, packed_shape, "bf16", "contiguous_le_v1")
            jobs.append(
                PhysicalWriteJob(
                    spec,
                    packed_src,
                    tuple(b for b, _, _ in parts),
                    tuple(s.label for s in sources),
                )
            )
            cursor = 0
            for binding_name, _, part_shape in parts:
                elems = prod(part_shape)
                bindings[binding_name] = {
                    "parts": [{"object": obj_id, "range": [cursor, cursor + elems]}]
                }
                uses.append(
                    {
                        "parameter": binding_name,
                        "input": use_input,
                        "activation_policy": "A16Only",
                    }
                )
                cursor += elems

        # 8 non-layer audio parameters -> 8 physical BF16 objects
        add_a_single("w.audio.sscp.l0.conv", "audio/sscp/layer0/conv", "sscp_l0_conv", (c0, 1, 3, 3))
        add_a_single("w.audio.sscp.l0.norm", "audio/sscp/layer0/norm", "sscp_l0_norm", (c0,))
        add_a_single("w.audio.sscp.l1.conv", "audio/sscp/layer1/conv", "sscp_l1_conv", (c1, c0, 3, 3))
        add_a_single("w.audio.sscp.l1.norm", "audio/sscp/layer1/norm", "sscp_l1_norm", (c1,))
        add_a_single(
            "w.audio.sscp.input_proj",
            "audio/sscp/input_proj",
            "sscp_input_proj",
            (ah, sscp_flat),
            use_input="audio/sscp_flat",
        )
        add_a_single(
            "w.audio.output_proj.weight",
            "audio/output_proj/weight",
            "output_proj_weight",
            (aout, ah),
            use_input="audio/encoder_out",
        )
        add_a_single(
            "w.audio.output_proj.bias",
            "audio/output_proj/bias",
            "output_proj_bias",
            (aout,),
        )
        add_a_single(
            "w.audio.embed_audio.embedding_projection",
            "audio/embed_audio/embedding_projection",
            "embed_audio_proj",
            (h, aout),
            use_input="audio/output_norm",
        )

        # 12 layers x (23 logical parameters -> 21 physical objects, consuming 62 HF tensors/layer)
        for il in range(alayers):
            bp = f"audio/layers/{il}/"
            op = f"w.a{il}."
            add_a_single(op + "ff1.pre_norm", bp + "ff1/pre_norm", f"a{il}.ff1_pre_norm", (ah,))
            add_a_single(
                op + "ff1.linear1",
                bp + "ff1/linear1",
                f"a{il}.ff1_linear1",
                (ainter, ah),
                use_input=bp + "ff1_in",
            )
            add_a_single(
                op + "ff1.linear2",
                bp + "ff1/linear2",
                f"a{il}.ff1_linear2",
                (ah, ainter),
                use_input=bp + "ff1_act",
            )
            add_a_single(op + "ff1.post_norm", bp + "ff1/post_norm", f"a{il}.ff1_post_norm", (ah,))
            add_a_single(op + "attn.pre_norm", bp + "attention/pre_norm", f"a{il}.attn_pre_norm", (ah,))
            add_a_packed(
                op + "attn.qkv",
                [
                    (bp + "attention/query", f"a{il}.attn_query", (ah, ah)),
                    (bp + "attention/key", f"a{il}.attn_key", (ah, ah)),
                    (bp + "attention/value", f"a{il}.attn_value", (ah, ah)),
                ],
                use_input=bp + "attention_in",
            )
            add_a_single(
                op + "attn.relative_k_proj",
                bp + "attention/relative_k_proj",
                f"a{il}.attn_relative_k_proj",
                (ah, ah),
                use_input=bp + "rel_pos_emb",
            )
            add_a_single(
                op + "attn.per_dim_scale",
                bp + "attention/per_dim_scale",
                f"a{il}.attn_per_dim_scale",
                (ad,),
            )
            add_a_single(
                op + "attn.post",
                bp + "attention/post",
                f"a{il}.attn_post",
                (ah, ah),
                use_input=bp + "attention_out",
            )
            add_a_single(op + "attn.post_norm", bp + "attention/post_norm", f"a{il}.attn_post_norm", (ah,))
            add_a_single(op + "lconv.pre_norm", bp + "lconv/pre_norm", f"a{il}.lconv_pre_norm", (ah,))
            add_a_single(
                op + "lconv.linear_start",
                bp + "lconv/linear_start",
                f"a{il}.lconv_linear_start",
                (2 * ah, ah),
                use_input=bp + "lconv_in",
            )
            add_a_single(
                op + "lconv.depthwise_conv",
                bp + "lconv/depthwise_conv",
                f"a{il}.lconv_depthwise_conv",
                (ah, 1, conv_k),
            )
            add_a_single(op + "lconv.conv_norm", bp + "lconv/conv_norm", f"a{il}.lconv_conv_norm", (ah,))
            add_a_single(
                op + "lconv.linear_end",
                bp + "lconv/linear_end",
                f"a{il}.lconv_linear_end",
                (ah, ah),
                use_input=bp + "lconv_act",
            )
            add_a_single(op + "ff2.pre_norm", bp + "ff2/pre_norm", f"a{il}.ff2_pre_norm", (ah,))
            add_a_single(
                op + "ff2.linear1",
                bp + "ff2/linear1",
                f"a{il}.ff2_linear1",
                (ainter, ah),
                use_input=bp + "ff2_in",
            )
            add_a_single(
                op + "ff2.linear2",
                bp + "ff2/linear2",
                f"a{il}.ff2_linear2",
                (ah, ainter),
                use_input=bp + "ff2_act",
            )
            add_a_single(op + "ff2.post_norm", bp + "ff2/post_norm", f"a{il}.ff2_post_norm", (ah,))
            add_a_single(op + "norm_out", bp + "norm_out", f"a{il}.norm_out", (ah,))

            clip_src, clip_labels = resolve_audio_clip_bounds(il)
            clip_obj = op + "clip_bounds"
            clip_binding = bp + "clip_bounds"
            clip_spec = TensorSpec(clip_obj, (len(AUDIO_CLIP_LINEARS), 4), "fp32", "contiguous_le_v1")
            jobs.append(PhysicalWriteJob(clip_spec, clip_src, (clip_binding,), clip_labels))
            bindings[clip_binding] = {"object": clip_obj}

        components[AUDIO_COMPONENT] = {
            "config": audio_config,
            "resources": {
                PREPROCESSOR_CONFIG_ROLE: PREPROCESSOR_CONFIG_OBJECT_ID,
            },
        }

    return PreparedGemmaEmbedding2(
        config=config,
        components=components,
        resources=resources,
        jobs=tuple(jobs),
        bindings=bindings,
        uses=tuple(uses),
        provenance=provenance,
    )


def _gguf_tensor_name(logical_key: str) -> str:
    non_layer = {
        "embedding": "token_embd.weight",
        "per_layer_model_proj": "per_layer_model_proj.weight",
        "per_layer_proj_norm": "per_layer_proj_norm.weight",
        "final_norm": "output_norm.weight",
        "output_proj": "output.weight",
    }
    if logical_key in non_layer:
        return non_layer[logical_key]
    layer_tag, suffix = logical_key.split(".", 1)
    il = int(layer_tag[1:])
    layer_map = {
        "attn_input_norm": "attn_norm.weight",
        "attn_query": "attn_q.weight",
        "attn_key": "attn_k.weight",
        "attn_value": "attn_v.weight",
        "attn_q_norm": "attn_q_norm.weight",
        "attn_k_norm": "attn_k_norm.weight",
        "attn_output": "attn_output.weight",
        "attn_post_norm": "post_attention_norm.weight",
        "ffn_input_norm": "ffn_norm.weight",
        "ffn_gate": "ffn_gate.weight",
        "ffn_up": "ffn_up.weight",
        "ffn_down": "ffn_down.weight",
        "ffn_post_norm": "post_ffw_norm.weight",
        "ple_input_gate": "inp_gate.weight",
        "ple_proj": "proj.weight",
        "ple_post_norm": "post_norm.weight",
        "layer_output_scale": "layer_output_scale.weight",
    }
    return f"blk.{il}.{layer_map[suffix]}"


def _hf_tensor_name(prefix: str, logical_key: str) -> str:
    non_layer = {
        "embedding": "embed_tokens.weight",
        "per_layer_model_proj": "ple.per_layer_model_projection.weight",
        "per_layer_proj_norm": "ple.per_layer_projection_norm.weight",
        "final_norm": "norm.weight",
        "output_proj": "embedding_projection.weight",
    }
    if logical_key in non_layer:
        return prefix + non_layer[logical_key]
    layer_tag, suffix = logical_key.split(".", 1)
    il = int(layer_tag[1:])
    layer_map = {
        "attn_input_norm": "input_layernorm.weight",
        "attn_query": "self_attn.q_proj.weight",
        "attn_key": "self_attn.k_proj.weight",
        "attn_value": "self_attn.v_proj.weight",
        "attn_q_norm": "self_attn.q_norm.weight",
        "attn_k_norm": "self_attn.k_norm.weight",
        "attn_output": "self_attn.o_proj.weight",
        "attn_post_norm": "post_attention_layernorm.weight",
        "ffn_input_norm": "pre_feedforward_layernorm.weight",
        "ffn_gate": "mlp.gate_proj.weight",
        "ffn_up": "mlp.up_proj.weight",
        "ffn_down": "mlp.down_proj.weight",
        "ffn_post_norm": "post_feedforward_layernorm.weight",
        "ple_input_gate": "ple_block.per_layer_input_gate.weight",
        "ple_proj": "ple_block.per_layer_projection.weight",
        "ple_post_norm": "ple_block.post_per_layer_input_norm.weight",
        "layer_output_scale": "layer_scalar",
    }
    return f"{prefix}layers.{il}.{layer_map[suffix]}"


def _hf_vision_tensor_name(logical_key: str) -> str:
    non_layer = {
        "patch_input_proj": "vision_tower.patch_embedder.input_proj.weight",
        "patch_pos_table": "vision_tower.patch_embedder.position_embedding_table",
        "embed_vision_proj": "embed_vision.embedding_projection.weight",
    }
    if logical_key in non_layer:
        return non_layer[logical_key]
    layer_tag, suffix = logical_key.split(".", 1)
    il = int(layer_tag[1:])
    layer_map = {
        "attn_input_norm": "input_layernorm.weight",
        "attn_query": "self_attn.q_proj.linear.weight",
        "attn_key": "self_attn.k_proj.linear.weight",
        "attn_value": "self_attn.v_proj.linear.weight",
        "attn_q_norm": "self_attn.q_norm.weight",
        "attn_k_norm": "self_attn.k_norm.weight",
        "attn_output": "self_attn.o_proj.linear.weight",
        "attn_post_norm": "post_attention_layernorm.weight",
        "ffn_input_norm": "pre_feedforward_layernorm.weight",
        "ffn_gate": "mlp.gate_proj.linear.weight",
        "ffn_up": "mlp.up_proj.linear.weight",
        "ffn_down": "mlp.down_proj.linear.weight",
        "ffn_post_norm": "post_feedforward_layernorm.weight",
    }
    return f"vision_tower.encoder.layers.{il}.{layer_map[suffix]}"


def _hf_audio_tensor_name(logical_key: str) -> str:
    non_layer = {
        "sscp_l0_conv": "audio_tower.subsample_conv_projection.layer0.conv.weight",
        "sscp_l0_norm": "audio_tower.subsample_conv_projection.layer0.norm.weight",
        "sscp_l1_conv": "audio_tower.subsample_conv_projection.layer1.conv.weight",
        "sscp_l1_norm": "audio_tower.subsample_conv_projection.layer1.norm.weight",
        "sscp_input_proj": "audio_tower.subsample_conv_projection.input_proj_linear.weight",
        "output_proj_weight": "audio_tower.output_proj.weight",
        "output_proj_bias": "audio_tower.output_proj.bias",
        "embed_audio_proj": "embed_audio.embedding_projection.weight",
    }
    if logical_key in non_layer:
        return non_layer[logical_key]
    layer_tag, suffix = logical_key.split(".", 1)
    il = int(layer_tag[1:])
    layer_map = {
        "ff1_pre_norm": "feed_forward1.pre_layer_norm.weight",
        "ff1_linear1": "feed_forward1.ffw_layer_1.linear.weight",
        "ff1_linear2": "feed_forward1.ffw_layer_2.linear.weight",
        "ff1_post_norm": "feed_forward1.post_layer_norm.weight",
        "attn_pre_norm": "norm_pre_attn.weight",
        "attn_query": "self_attn.q_proj.linear.weight",
        "attn_key": "self_attn.k_proj.linear.weight",
        "attn_value": "self_attn.v_proj.linear.weight",
        "attn_relative_k_proj": "self_attn.relative_k_proj.weight",
        "attn_per_dim_scale": "self_attn.per_dim_scale",
        "attn_post": "self_attn.post.linear.weight",
        "attn_post_norm": "norm_post_attn.weight",
        "lconv_pre_norm": "lconv1d.pre_layer_norm.weight",
        "lconv_linear_start": "lconv1d.linear_start.linear.weight",
        "lconv_depthwise_conv": "lconv1d.depthwise_conv1d.weight",
        "lconv_conv_norm": "lconv1d.conv_norm.weight",
        "lconv_linear_end": "lconv1d.linear_end.linear.weight",
        "ff2_pre_norm": "feed_forward2.pre_layer_norm.weight",
        "ff2_linear1": "feed_forward2.ffw_layer_1.linear.weight",
        "ff2_linear2": "feed_forward2.ffw_layer_2.linear.weight",
        "ff2_post_norm": "feed_forward2.post_layer_norm.weight",
        "norm_out": "norm_out.weight",
    }
    return f"audio_tower.layers.{il}.{layer_map[suffix]}"


def _normalize_components(components: tuple[str, ...] | list[str] | str | None) -> tuple[str, ...] | None:
    if components is None:
        return None
    if isinstance(components, str):
        raw = [part.strip().lower() for part in components.split(",") if part.strip()]
        if raw == ["auto"]:
            return None
    else:
        raw = [str(part).strip().lower() for part in components if str(part).strip()]
    if not raw:
        raise ValueError("components must not be empty")
    unknown = [c for c in raw if c not in SUPPORTED_COMPONENTS]
    if unknown:
        raise ValueError(
            f"unsupported components {unknown!r} (supported: {', '.join(SUPPORTED_COMPONENTS)})"
        )
    if COMPONENT not in raw:
        raise ValueError("components must include 'text'")
    ordered = tuple(c for c in SUPPORTED_COMPONENTS if c in raw)
    return ordered


def _hf_has_vision(store: SafetensorsSource) -> bool:
    return (
        isinstance(store.config.get("vision_config"), Mapping)
        and store.has("vision_tower.patch_embedder.input_proj.weight")
        and store.has("embed_vision.embedding_projection.weight")
    )


def _hf_has_audio(store: SafetensorsSource) -> bool:
    return (
        isinstance(store.config.get("audio_config"), Mapping)
        and store.has("audio_tower.subsample_conv_projection.layer0.conv.weight")
        and store.has("audio_tower.output_proj.weight")
        and store.has("audio_tower.output_proj.bias")
        and store.has("embed_audio.embedding_projection.weight")
    )


def prepare_from_gguf(
    store: GgufSource,
    *,
    components: tuple[str, ...] | list[str] | str | None = None,
    resource_overrides: Mapping[str, str | Path | bytes] | None = None,
) -> PreparedGemmaEmbedding2:
    requested = _normalize_components(components)
    if requested is not None and (
        VISION_COMPONENT in requested or AUDIO_COMPONENT in requested
    ):
        raise ValueError(
            "GGUF sources contain text weights only; cannot include 'vision' or 'audio' components"
        )
    config = config_from_gguf(store.kv)
    default_tok, default_tok_cfg = synthesize_tokenizer_resources_from_gguf(store.kv)
    resources, _, _ = _load_or_synthesize_resources(
        vocab_size=config["vocab_size"],
        default_tok_bytes=default_tok,
        default_tok_cfg_bytes=default_tok_cfg,
        model_dir=None,
        resource_overrides=resource_overrides,
        include_vision=False,
    )

    consumed: set[str] = set()

    def resolve(logical_key: str, shape: tuple[int, ...], torch_dt: torch.dtype) -> LogicalSource:
        gguf_name = _gguf_tensor_name(logical_key)
        consumed.add(gguf_name)
        return gguf_tensor_source(store, gguf_name, shape, dtype=torch_dt)

    provenance = {
        "converter": "ninfer-v3-gemma-embedding2",
        "source_kind": "gguf",
        "source_path": str(store.path),
        "components": [COMPONENT],
        "gguf_architecture": store.kv.get("general.architecture"),
        "gguf_file_type": store.kv.get("general.file_type"),
        "tokenizer_source": (
            "override" if resource_overrides else "synthesized_from_gguf"
        ),
    }
    plan = _build_plan(config, resolve, resources, provenance)

    unconsumed = sorted(set(store.tensors) - consumed)
    if unconsumed:
        raise ValueError(
            f"GGUF source contains {len(unconsumed)} unconsumed tensors: {unconsumed[:5]}"
        )
    return plan


def prepare_from_safetensors(
    store: SafetensorsSource,
    *,
    components: tuple[str, ...] | list[str] | str | None = None,
    resource_overrides: Mapping[str, str | Path | bytes] | None = None,
) -> PreparedGemmaEmbedding2:
    requested = _normalize_components(components)
    has_vision = _hf_has_vision(store)
    has_audio = _hf_has_audio(store)
    if requested is None:
        include_vision = has_vision
        include_audio = has_audio
    else:
        include_vision = VISION_COMPONENT in requested
        include_audio = AUDIO_COMPONENT in requested
        if include_vision and not has_vision:
            raise ValueError(
                f"{store.path}: 'vision' component requested, but checkpoint lacks vision_config or vision weights"
            )
        if include_audio and not has_audio:
            raise ValueError(
                f"{store.path}: 'audio' component requested, but checkpoint lacks audio_config or audio weights"
            )

    config = config_from_hf(store.config)
    resources, _, _ = _load_or_synthesize_resources(
        vocab_size=config["vocab_size"],
        default_tok_bytes=None,
        default_tok_cfg_bytes=None,
        model_dir=store.root,
        resource_overrides=resource_overrides,
        include_vision=include_vision,
        include_audio=include_audio,
    )

    vision_cfg: dict | None = None
    if include_vision:
        proc_json = json.loads(resources[PROCESSOR_CONFIG_OBJECT_ID].decode("utf-8"))
        vision_cfg = vision_config_from_hf(store.config, config, proc_json)

    audio_cfg: dict | None = None
    if include_audio:
        preproc_json = json.loads(resources[PREPROCESSOR_CONFIG_OBJECT_ID].decode("utf-8"))
        audio_cfg = audio_config_from_hf(store.config, config, preproc_json)

    if store.has("language_model.embed_tokens.weight"):
        prefix = "language_model."
    elif store.has("embed_tokens.weight"):
        prefix = ""
    else:
        raise ValueError(
            f"{store.path}: missing 'language_model.embed_tokens.weight' or 'embed_tokens.weight'"
        )

    consumed_text: set[str] = set()
    consumed_vision: set[str] = set()
    consumed_audio: set[str] = set()

    def _resolve_hf(
        hf_name: str, shape: tuple[int, ...], torch_dt: torch.dtype, bucket: set[str]
    ) -> LogicalSource:
        info = store.describe(hf_name)
        if info.dtype not in ("BF16", "F32", "F16"):
            raise ValueError(
                f"{hf_name}: unsupported source dtype {info.dtype} (expected BF16/F32/F16)"
            )
        bucket.add(hf_name)
        base_src = tensor_source(store, hf_name, shape)

        def read_cast(begin: int, end: int) -> torch.Tensor:
            vals = base_src.values(begin, end)
            return vals if vals.dtype == torch_dt else vals.to(torch_dt)

        return LogicalSource(shape, base_src.label, read_cast)

    def resolve_text(logical_key: str, shape: tuple[int, ...], torch_dt: torch.dtype) -> LogicalSource:
        return _resolve_hf(_hf_tensor_name(prefix, logical_key), shape, torch_dt, consumed_text)

    def resolve_vision(logical_key: str, shape: tuple[int, ...], torch_dt: torch.dtype) -> LogicalSource:
        return _resolve_hf(_hf_vision_tensor_name(logical_key), shape, torch_dt, consumed_vision)

    def resolve_audio(logical_key: str, shape: tuple[int, ...], torch_dt: torch.dtype) -> LogicalSource:
        return _resolve_hf(_hf_audio_tensor_name(logical_key), shape, torch_dt, consumed_audio)

    def resolve_audio_clip_bounds(layer_idx: int) -> tuple[LogicalSource, tuple[str, ...]]:
        names: list[str] = []
        values: list[float] = []
        for lin in AUDIO_CLIP_LINEARS:
            quad: list[float] = []
            for field in AUDIO_CLIP_FIELDS:
                hf_name = f"audio_tower.layers.{layer_idx}.{lin}.{field}"
                info = store.describe(hf_name)
                if info.dtype not in ("BF16", "F32", "F16"):
                    raise ValueError(f"{hf_name}: unsupported clip bound dtype {info.dtype}")
                if info.shape not in ((), (1,)):
                    raise ValueError(f"{hf_name}: expected scalar clip bound, got {info.shape}")
                consumed_audio.add(hf_name)
                val = float(store.read_flat(hf_name, 0, 1).to(torch.float32).item())
                if not isfinite(val):
                    raise ValueError(f"{hf_name}: non-finite clip bound {val}")
                names.append(f"{store.path}:{hf_name}")
                quad.append(val)
            if quad[0] > quad[1] or quad[2] > quad[3]:
                raise ValueError(
                    f"audio_tower.layers.{layer_idx}.{lin}: invalid clip bounds {quad}"
                )
            values.extend(quad)
        packed = torch.tensor(values, dtype=torch.float32)

        def read_bounds(begin: int, end: int) -> torch.Tensor:
            return packed[begin:end]

        return (
            LogicalSource(
                (len(AUDIO_CLIP_LINEARS), 4),
                f"{store.path}:audio_tower.layers.{layer_idx}.clip_bounds",
                read_bounds,
            ),
            tuple(names),
        )

    selected_components = (
        [COMPONENT]
        + ([VISION_COMPONENT] if include_vision else [])
        + ([AUDIO_COMPONENT] if include_audio else [])
    )
    provenance = {
        "converter": "ninfer-v3-gemma-embedding2",
        "source_kind": "safetensors",
        "source_path": str(store.path),
        "components": selected_components,
        "tensor_prefix": prefix,
        "tokenizer_source": "override" if resource_overrides else "hf_checkpoint",
    }
    plan = _build_plan(
        config,
        resolve_text,
        resources,
        provenance,
        vision_config=vision_cfg,
        resolve_vision_tensor=resolve_vision if include_vision else None,
        audio_config=audio_cfg,
        resolve_audio_tensor=resolve_audio if include_audio else None,
        resolve_audio_clip_bounds=resolve_audio_clip_bounds if include_audio else None,
    )

    if prefix:
        text_tensors = {n for n in store.weight_map if n.startswith(prefix)}
    else:
        text_tensors = {
            n
            for n in store.weight_map
            if not n.startswith(("vision_tower.", "embed_vision.", "audio_tower.", "embed_audio."))
        }
    unconsumed_text = sorted(text_tensors - consumed_text)
    if unconsumed_text:
        raise ValueError(
            f"HF safetensors source contains {len(unconsumed_text)} unconsumed text tensors: {unconsumed_text[:5]}"
        )
    if include_vision:
        vision_tensors = {
            n
            for n in store.weight_map
            if n.startswith(("vision_tower.", "embed_vision."))
        }
        unconsumed_vision = sorted(vision_tensors - consumed_vision)
        if unconsumed_vision:
            raise ValueError(
                f"HF safetensors source contains {len(unconsumed_vision)} unconsumed vision tensors: {unconsumed_vision[:5]}"
            )
    if include_audio:
        audio_tensors = {
            n
            for n in store.weight_map
            if n.startswith(("audio_tower.", "embed_audio."))
        }
        unconsumed_audio = sorted(audio_tensors - consumed_audio)
        if unconsumed_audio:
            raise ValueError(
                f"HF safetensors source contains {len(unconsumed_audio)} unconsumed audio tensors: {unconsumed_audio[:5]}"
            )
    return plan


def _write_direct_tensor(output: TensorOutput, source: LogicalSource) -> None:
    total = prod(source.shape)
    cursor = 0
    while cursor < total:
        end = min(total, cursor + _STREAM_CHUNK_ELEMENTS)
        chunk = source.values(cursor, end)
        if not bool(torch.isfinite(chunk.float()).all()):
            raise ValueError(f"{source.label}: non-finite values in [{cursor},{end})")
        output.write_values(cursor, chunk)
        cursor = end


def convert_gemma_embedding2(
    source: str | Path,
    output: str | Path,
    *,
    name: str | None = None,
    components: tuple[str, ...] | list[str] | str | None = None,
    resource_overrides: Mapping[str, str | Path | bytes] | None = None,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    overwrite: bool = False,
    progress: Callable[[int, int, PhysicalWriteJob], None] | None = None,
) -> dict:
    """Convert a GGUF or HF safetensors EmbeddingGemma 2 checkpoint into a v3 `.ninfer` artifact."""
    source_path = Path(source)
    out_path = Path(output)
    report_path = Path(str(out_path) + ".conversion.json")

    if overwrite:
        out_path.unlink(missing_ok=True)
        report_path.unlink(missing_ok=True)
    elif out_path.exists() or report_path.exists():
        raise FileExistsError(
            f"conversion output already exists: {out_path} or {report_path}"
        )

    start = time.perf_counter()
    if is_gguf_file(source_path):
        with GgufSource(source_path) as store:
            plan = prepare_from_gguf(
                store, components=components, resource_overrides=resource_overrides
            )
            return _emit_artifact(
                plan,
                out_path,
                report_path,
                name=name,
                max_file_bytes=max_file_bytes,
                start=start,
                progress=progress,
            )

    with SafetensorsSource(source_path) as store:
        plan = prepare_from_safetensors(
            store, components=components, resource_overrides=resource_overrides
        )
        return _emit_artifact(
            plan,
            out_path,
            report_path,
            name=name,
            max_file_bytes=max_file_bytes,
            start=start,
            progress=progress,
        )


def _emit_artifact(
    plan: PreparedGemmaEmbedding2,
    out_path: Path,
    report_path: Path,
    *,
    name: str | None,
    max_file_bytes: int,
    start: float,
    progress: Callable[[int, int, PhysicalWriteJob], None] | None,
) -> dict:
    prep_seconds = time.perf_counter() - start
    metadata = {} if name is None else {"name": name}

    resource_specs = [
        ResourceSpec(obj_id, len(data)) for obj_id, data in plan.resources.items()
    ]
    tensor_specs = [job.spec for job in plan.jobs]
    all_specs = resource_specs + tensor_specs

    report = {
        "components": plan.components,
        "name": name,
        "output": str(out_path),
        "torch_version": torch.__version__,
        "provenance": plan.provenance,
        "preparation_seconds": prep_seconds,
        "parameters": len(plan.bindings),
        "uses": len(plan.uses),
        "objects": len(all_specs),
        "tensors": len(tensor_specs),
        "resources": len(resource_specs),
        "formats": dict(Counter(job.spec.format for job in plan.jobs)),
        "methods": [
            {
                "object": job.spec.id,
                "parameters": list(job.parameters),
                "sources": list(job.sources),
                "format": job.spec.format,
                "layout": job.spec.layout,
                "shape": list(job.spec.shape),
            }
            for job in plan.jobs
        ],
    }
    json.dumps(report, allow_nan=False)

    with ArtifactWriter(
        out_path,
        all_specs,
        components=plan.components,
        bindings=plan.bindings,
        uses=plan.uses,
        metadata=metadata,
        provenance=plan.provenance,
        max_file_bytes=max_file_bytes,
    ) as writer:
        for obj_id, data in plan.resources.items():
            writer.write_object(obj_id, data)
        for index, job in enumerate(plan.jobs):
            if progress is not None:
                progress(index, len(plan.jobs), job)
            job_start = time.perf_counter()
            _write_direct_tensor(TensorOutput(writer, job.spec.id), job.source)
            report["methods"][index]["seconds"] = time.perf_counter() - job_start
        report["artifact_id"] = writer.artifact_id.hex()
        report["files"] = [
            {
                "path": str(out_path if i == 0 else out_path.parent / f.path),
                "payload_bytes": f.payload_bytes,
            }
            for i, f in enumerate(writer.directory.files)
        ]
        report["payload_bytes"] = writer.directory.payload_bytes

    report["seconds"] = time.perf_counter() - start
    temp_report = Path(str(report_path) + ".tmp")
    try:
        with temp_report.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        temp_report.replace(report_path)
    finally:
        temp_report.unlink(missing_ok=True)
    return report
