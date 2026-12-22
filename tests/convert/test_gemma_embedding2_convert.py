"""Unit tests for the EmbeddingGemma 2 v3 converter (text-only and text+vision modes)."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest

import torch

from tools.convert.gemma_embedding2 import (
    AUDIO_CLIP_FIELDS,
    AUDIO_CLIP_LINEARS,
    AUDIO_COMPONENT,
    COMPONENT,
    PREPROCESSOR_CONFIG_OBJECT_ID,
    PREPROCESSOR_CONFIG_ROLE,
    PROCESSOR_CONFIG_OBJECT_ID,
    PROCESSOR_CONFIG_ROLE,
    VISION_COMPONENT,
    convert_gemma_embedding2,
)


def _write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    dtype_map = {
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.float16: "F16",
    }
    for name, tensor in tensors.items():
        t = tensor.contiguous().cpu()
        raw = t.reshape(-1).view(torch.uint8).numpy().tobytes()
        header[name] = {
            "dtype": dtype_map[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(header_bytes)))
        stream.write(header_bytes)
        for chunk in chunks:
            stream.write(chunk)


def _make_synthetic_hf_checkpoint(
    root: Path, *, include_vision: bool = True, include_audio: bool = False
) -> None:
    """Create a tiny valid HF EmbeddingGemma 2 checkpoint (minimal dims for fast unit tests)."""
    vocab = 32
    h = 16
    inter = 32
    layers = 2
    hq = 4
    swa_hkv = 2
    full_hkv = 1
    swa_d = 8
    full_d = 16
    h_ple = 16
    out_dim = 24

    vh = 12
    vinter = 24
    vlayers = 2
    vhq = 2
    vd = 6
    vpatch = 2
    vpos = 16

    config: dict[str, object] = {
        "architectures": ["EmbeddingGemma2Model"],
        "model_type": "embedding_gemma2",
        "boi_token_id": 10,
        "eoi_token_id": 11,
        "image_token_id": 12,
        "video_token_id": 13,
        "boa_token_id": 14,
        "eoa_token_index": 15,
        "audio_token_id": 16,
        "text_config": {
            "attention_bias": False,
            "bos_token_id": 2,
            "eos_token_id": 1,
            "pad_token_id": 0,
            "unk_token_id": 3,
            "vocab_size": vocab,
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": layers,
            "num_attention_heads": hq,
            "num_key_value_heads": swa_hkv,
            "head_dim": swa_d,
            "hidden_size_per_layer_input": h_ple,
            "embedding_dim": out_dim,
            "hidden_activation": "gelu_pytorch_tanh",
            "layer_types": ["sliding_attention", "full_attention"],
            "per_layer_config": {"01": {"head_dim": full_d, "num_key_value_heads": full_hkv}},
            "rms_norm_eps": 1e-6,
            "sliding_window": 4,
            "max_position_embeddings": 8192,
            "rope_parameters": {
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 1000000.0, "rope_type": "default"},
            },
        },
    }
    if include_vision:
        config["vision_config"] = {
            "model_type": "gemma4_vision",
            "attention_bias": False,
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size": vh,
            "intermediate_size": vinter,
            "num_hidden_layers": vlayers,
            "num_attention_heads": vhq,
            "num_key_value_heads": vhq,
            "head_dim": vd,
            "patch_size": vpatch,
            "pooling_kernel_size": 3,
            "position_embedding_size": vpos,
            "default_output_length": 280,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 100.0, "rope_type": "axial"},
            "standardize": False,
            "use_clipped_linears": False,
        }

    if include_audio:
        ah = 16
        alayers = 2
        ahq = 2
        ad = ah // ahq
        ac0, ac1 = 8, 4
        afeat = 16
        aout = 24
        config["audio_config"] = {
            "model_type": "gemma4_audio",
            "hidden_size": ah,
            "num_hidden_layers": alayers,
            "num_attention_heads": ahq,
            "subsampling_conv_channels": [ac0, ac1],
            "conv_kernel_size": 5,
            "hidden_act": "silu",
            "residual_weight": 0.5,
            "rms_norm_eps": 1e-6,
            "gradient_clipping": 1e10,
            "use_clipped_linears": True,
            "attention_chunk_size": 12,
            "attention_context_left": 13,
            "attention_context_right": 0,
            "attention_logit_cap": 50.0,
            "attention_invalid_logits_value": -1e9,
            "output_proj_dims": aout,
        }

    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    tok_vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3}
    for i in range(4, vocab):
        tok_vocab[f"t{i}"] = i
    tok_json = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<pad>", "special": True},
            {"id": 1, "content": "<eos>", "special": True},
            {"id": 2, "content": "<bos>", "special": True},
            {"id": 3, "content": "<unk>", "special": True},
        ],
        "model": {"type": "BPE", "vocab": tok_vocab, "merges": []},
    }
    tok_cfg = {
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "pad_token": "<pad>",
        "unk_token": "<unk>",
    }
    (root / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(json.dumps(tok_cfg), encoding="utf-8")

    if include_vision:
        proc_cfg = {
            "processor_class": "EmbeddingGemma2Processor",
            "image_processor": {
                "image_processor_type": "Gemma4ImageProcessor",
                "patch_size": vpatch,
                "pooling_kernel_size": 3,
                "max_soft_tokens": 280,
            },
            "video_processor": {
                "video_processor_type": "EmbeddingGemma2VideoProcessor",
                "fps": 1,
                "max_frames": 32,
                "max_soft_tokens": 140,
                "overflow_strategy": "uniform",
                "add_timestamps": False,
            },
        }
        (root / "processor_config.json").write_text(json.dumps(proc_cfg), encoding="utf-8")

    if include_audio:
        preproc_cfg = {
            "feature_extractor_type": "Gemma4AudioFeatureExtractor",
            "feature_size": 16,
            "sampling_rate": 16000,
            "frame_length": 320,
            "hop_length": 160,
            "fft_length": 512,
            "min_frequency": 0.0,
            "max_frequency": 8000.0,
            "mel_floor": 0.001,
            "preemphasis": 0.0,
            "dither": 0.0,
            "input_scale_factor": 1.0,
        }
        (root / "preprocessor_config.json").write_text(json.dumps(preproc_cfg), encoding="utf-8")

    tensors: dict[str, torch.Tensor] = {
        "language_model.embed_tokens.weight": torch.zeros((vocab, h), dtype=torch.bfloat16),
        "language_model.ple.per_layer_model_projection.weight": torch.zeros(
            (layers * h_ple, h), dtype=torch.bfloat16
        ),
        "language_model.ple.per_layer_projection_norm.weight": torch.ones(
            (h_ple,), dtype=torch.bfloat16
        ),
        "language_model.norm.weight": torch.ones((h,), dtype=torch.bfloat16),
        "language_model.embedding_projection.weight": torch.zeros(
            (out_dim, h), dtype=torch.bfloat16
        ),
    }
    for il in range(layers):
        d = full_d if il == 1 else swa_d
        hkv = full_hkv if il == 1 else swa_hkv
        q_rows = hq * d
        kv_rows = hkv * d
        p = f"language_model.layers.{il}."
        tensors[p + "input_layernorm.weight"] = torch.ones((h,), dtype=torch.bfloat16)
        tensors[p + "self_attn.q_proj.weight"] = torch.zeros((q_rows, h), dtype=torch.bfloat16)
        tensors[p + "self_attn.k_proj.weight"] = torch.zeros((kv_rows, h), dtype=torch.bfloat16)
        tensors[p + "self_attn.v_proj.weight"] = torch.zeros((kv_rows, h), dtype=torch.bfloat16)
        tensors[p + "self_attn.q_norm.weight"] = torch.ones((d,), dtype=torch.bfloat16)
        tensors[p + "self_attn.k_norm.weight"] = torch.ones((d,), dtype=torch.bfloat16)
        tensors[p + "self_attn.o_proj.weight"] = torch.zeros((h, q_rows), dtype=torch.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = torch.ones((h,), dtype=torch.bfloat16)
        tensors[p + "pre_feedforward_layernorm.weight"] = torch.ones((h,), dtype=torch.bfloat16)
        tensors[p + "mlp.gate_proj.weight"] = torch.zeros((inter, h), dtype=torch.bfloat16)
        tensors[p + "mlp.up_proj.weight"] = torch.zeros((inter, h), dtype=torch.bfloat16)
        tensors[p + "mlp.down_proj.weight"] = torch.zeros((h, inter), dtype=torch.bfloat16)
        tensors[p + "post_feedforward_layernorm.weight"] = torch.ones((h,), dtype=torch.bfloat16)
        tensors[p + "ple_block.per_layer_input_gate.weight"] = torch.zeros(
            (h_ple, h), dtype=torch.bfloat16
        )
        tensors[p + "ple_block.per_layer_projection.weight"] = torch.zeros(
            (h, h_ple), dtype=torch.bfloat16
        )
        tensors[p + "ple_block.post_per_layer_input_norm.weight"] = torch.ones(
            (h,), dtype=torch.bfloat16
        )
        tensors[p + "layer_scalar"] = torch.ones((1,), dtype=torch.bfloat16)

    if include_vision:
        tensors["vision_tower.patch_embedder.input_proj.weight"] = torch.zeros(
            (vh, vpatch * vpatch * 3), dtype=torch.bfloat16
        )
        tensors["vision_tower.patch_embedder.position_embedding_table"] = torch.zeros(
            (2, vpos, vh), dtype=torch.bfloat16
        )
        tensors["embed_vision.embedding_projection.weight"] = torch.zeros(
            (h, vh), dtype=torch.bfloat16
        )
        for il in range(vlayers):
            p = f"vision_tower.encoder.layers.{il}."
            tensors[p + "input_layernorm.weight"] = torch.ones((vh,), dtype=torch.bfloat16)
            tensors[p + "self_attn.q_proj.linear.weight"] = torch.zeros(
                (vhq * vd, vh), dtype=torch.bfloat16
            )
            tensors[p + "self_attn.k_proj.linear.weight"] = torch.zeros(
                (vhq * vd, vh), dtype=torch.bfloat16
            )
            tensors[p + "self_attn.v_proj.linear.weight"] = torch.zeros(
                (vhq * vd, vh), dtype=torch.bfloat16
            )
            tensors[p + "self_attn.q_norm.weight"] = torch.ones((vd,), dtype=torch.bfloat16)
            tensors[p + "self_attn.k_norm.weight"] = torch.ones((vd,), dtype=torch.bfloat16)
            tensors[p + "self_attn.o_proj.linear.weight"] = torch.zeros(
                (vh, vhq * vd), dtype=torch.bfloat16
            )
            tensors[p + "post_attention_layernorm.weight"] = torch.ones((vh,), dtype=torch.bfloat16)
            tensors[p + "pre_feedforward_layernorm.weight"] = torch.ones((vh,), dtype=torch.bfloat16)
            tensors[p + "mlp.gate_proj.linear.weight"] = torch.zeros(
                (vinter, vh), dtype=torch.bfloat16
            )
            tensors[p + "mlp.up_proj.linear.weight"] = torch.zeros(
                (vinter, vh), dtype=torch.bfloat16
            )
            tensors[p + "mlp.down_proj.linear.weight"] = torch.zeros(
                (vh, vinter), dtype=torch.bfloat16
            )
            tensors[p + "post_feedforward_layernorm.weight"] = torch.ones(
                (vh,), dtype=torch.bfloat16
            )

    if include_audio:
        ah = 16
        ainter = ah * 4
        alayers = 2
        ad = 8
        ac0, ac1 = 8, 4
        aout = 24
        tensors["audio_tower.subsample_conv_projection.layer0.conv.weight"] = torch.zeros(
            (ac0, 1, 3, 3), dtype=torch.bfloat16
        )
        tensors["audio_tower.subsample_conv_projection.layer0.norm.weight"] = torch.ones(
            (ac0,), dtype=torch.bfloat16
        )
        tensors["audio_tower.subsample_conv_projection.layer1.conv.weight"] = torch.zeros(
            (ac1, ac0, 3, 3), dtype=torch.bfloat16
        )
        tensors["audio_tower.subsample_conv_projection.layer1.norm.weight"] = torch.ones(
            (ac1,), dtype=torch.bfloat16
        )
        # feat=16 -> f1=8 -> f2=4 -> flat=4*4=16
        tensors["audio_tower.subsample_conv_projection.input_proj_linear.weight"] = torch.zeros(
            (ah, 16), dtype=torch.bfloat16
        )
        tensors["audio_tower.output_proj.weight"] = torch.zeros((aout, ah), dtype=torch.bfloat16)
        tensors["audio_tower.output_proj.bias"] = torch.full((aout,), 0.25, dtype=torch.bfloat16)
        tensors["embed_audio.embedding_projection.weight"] = torch.zeros(
            (h, aout), dtype=torch.bfloat16
        )
        for il in range(alayers):
            p = f"audio_tower.layers.{il}."
            tensors[p + "feed_forward1.pre_layer_norm.weight"] = torch.ones((ah,), dtype=torch.bfloat16)
            tensors[p + "feed_forward1.ffw_layer_1.linear.weight"] = torch.zeros(
                (ainter, ah), dtype=torch.bfloat16
            )
            tensors[p + "feed_forward1.ffw_layer_2.linear.weight"] = torch.zeros(
                (ah, ainter), dtype=torch.bfloat16
            )
            tensors[p + "feed_forward1.post_layer_norm.weight"] = torch.ones((ah,), dtype=torch.bfloat16)
            tensors[p + "norm_pre_attn.weight"] = torch.ones((ah,), dtype=torch.bfloat16)
            tensors[p + "self_attn.q_proj.linear.weight"] = torch.zeros((ah, ah), dtype=torch.bfloat16)
            tensors[p + "self_attn.k_proj.linear.weight"] = torch.zeros((ah, ah), dtype=torch.bfloat16)
            tensors[p + "self_attn.v_proj.linear.weight"] = torch.zeros((ah, ah), dtype=torch.bfloat16)
            tensors[p + "self_attn.relative_k_proj.weight"] = torch.zeros((ah, ah), dtype=torch.bfloat16)
            tensors[p + "self_attn.per_dim_scale"] = torch.zeros((ad,), dtype=torch.bfloat16)
            tensors[p + "self_attn.post.linear.weight"] = torch.zeros((ah, ah), dtype=torch.bfloat16)
            tensors[p + "norm_post_attn.weight"] = torch.ones((ah,), dtype=torch.bfloat16)
            tensors[p + "lconv1d.pre_layer_norm.weight"] = torch.ones((ah,), dtype=torch.bfloat16)
            tensors[p + "lconv1d.linear_start.linear.weight"] = torch.zeros(
                (2 * ah, ah), dtype=torch.bfloat16
            )
            tensors[p + "lconv1d.depthwise_conv1d.weight"] = torch.zeros(
                (ah, 1, 5), dtype=torch.bfloat16
            )
            tensors[p + "lconv1d.conv_norm.weight"] = torch.ones((ah,), dtype=torch.bfloat16)
            tensors[p + "lconv1d.linear_end.linear.weight"] = torch.zeros((ah, ah), dtype=torch.bfloat16)
            tensors[p + "feed_forward2.pre_layer_norm.weight"] = torch.ones((ah,), dtype=torch.bfloat16)
            tensors[p + "feed_forward2.ffw_layer_1.linear.weight"] = torch.zeros(
                (ainter, ah), dtype=torch.bfloat16
            )
            tensors[p + "feed_forward2.ffw_layer_2.linear.weight"] = torch.zeros(
                (ah, ainter), dtype=torch.bfloat16
            )
            tensors[p + "feed_forward2.post_layer_norm.weight"] = torch.ones((ah,), dtype=torch.bfloat16)
            tensors[p + "norm_out.weight"] = torch.ones((ah,), dtype=torch.bfloat16)
            for lin in AUDIO_CLIP_LINEARS:
                for field, val in zip(AUDIO_CLIP_FIELDS, (-10.0, 10.0, -25.0, 25.0)):
                    tensors[f"{p}{lin}.{field}"] = torch.tensor(val, dtype=torch.bfloat16)

    _write_safetensors(root / "model.safetensors", tensors)


class GemmaEmbedding2ConvertTest(unittest.TestCase):
    def test_auto_includes_vision_and_packs_tensors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "hf"
            root.mkdir()
            _make_synthetic_hf_checkpoint(root, include_vision=True)
            out = Path(td) / "out.ninfer"

            report = convert_gemma_embedding2(root, out, name="eg2-test")
            self.assertIn(COMPONENT, report["components"])
            self.assertIn(VISION_COMPONENT, report["components"])
            vcomp = report["components"][VISION_COMPONENT]
            self.assertEqual(vcomp["config"]["model_type"], "gemma4_vision")
            self.assertEqual(vcomp["config"]["rope_theta"], 100.0)
            self.assertEqual(vcomp["config"]["rope_type"], "axial")
            self.assertEqual(vcomp["config"]["video_default_output_length"], 140)
            self.assertEqual(vcomp["resources"][PROCESSOR_CONFIG_ROLE], PROCESSOR_CONFIG_OBJECT_ID)

            # Text (5 + 2*14 = 33 phys, 5 + 2*17 = 39 log) + Vision (3 + 2*10 = 23 phys, 3 + 2*13 = 29 log)
            self.assertEqual(report["tensors"], 33 + 23)
            self.assertEqual(report["parameters"], 39 + 29)
            self.assertEqual(report["resources"], 3)

            obj_ids = {m["object"] for m in report["methods"]}
            self.assertIn("w.vision.patch_embedder.input_proj", obj_ids)
            self.assertIn("w.vision.patch_embedder.position_embedding_table", obj_ids)
            self.assertIn("w.vision.embed_vision.embedding_projection", obj_ids)
            self.assertIn("w.v0.attn.qkv", obj_ids)
            self.assertIn("w.v0.ffn.gate_up", obj_ids)

    def test_explicit_text_only_excludes_vision(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "hf"
            root.mkdir()
            _make_synthetic_hf_checkpoint(root, include_vision=True)
            out = Path(td) / "out_text.ninfer"

            report = convert_gemma_embedding2(root, out, name="eg2-text", components="text")
            self.assertEqual(list(report["components"].keys()), [COMPONENT])
            self.assertEqual(report["tensors"], 33)
            self.assertEqual(report["parameters"], 39)
            self.assertEqual(report["resources"], 2)

    def test_requesting_vision_on_text_only_checkpoint_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "hf"
            root.mkdir()
            _make_synthetic_hf_checkpoint(root, include_vision=False)
            out = Path(td) / "out_fail.ninfer"

            with self.assertRaisesRegex(ValueError, "vision"):
                convert_gemma_embedding2(root, out, components="text,vision")

            # Auto mode succeeds as text-only
            report = convert_gemma_embedding2(root, out, components="auto")
            self.assertEqual(list(report["components"].keys()), [COMPONENT])

    def test_auto_and_explicit_text_vision_audio(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "hf"
            root.mkdir()
            _make_synthetic_hf_checkpoint(root, include_vision=True, include_audio=True)
            out = Path(td) / "out_full.ninfer"

            report = convert_gemma_embedding2(root, out, name="eg2-full")
            self.assertEqual(
                list(report["components"].keys()),
                [COMPONENT, VISION_COMPONENT, AUDIO_COMPONENT],
            )
            acomp = report["components"][AUDIO_COMPONENT]
            self.assertEqual(acomp["config"]["model_type"], "gemma4_audio")
            self.assertEqual(acomp["config"]["boa_token_id"], 14)
            self.assertEqual(acomp["config"]["eoa_token_id"], 15)
            self.assertEqual(acomp["config"]["audio_token_id"], 16)
            self.assertEqual(
                acomp["resources"][PREPROCESSOR_CONFIG_ROLE], PREPROCESSOR_CONFIG_OBJECT_ID
            )
            # Audio: 8 + 2*21 = 50 phys, 8 + 2*23 = 54 log
            self.assertEqual(report["tensors"], 33 + 23 + 50)
            self.assertEqual(report["parameters"], 39 + 29 + 54)
            self.assertEqual(report["resources"], 4)
            obj_ids = {m["object"] for m in report["methods"]}
            self.assertIn("w.audio.output_proj.bias", obj_ids)
            self.assertIn("w.a0.attn.qkv", obj_ids)
            self.assertIn("w.a0.clip_bounds", obj_ids)

    def test_explicit_text_audio_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "hf"
            root.mkdir()
            _make_synthetic_hf_checkpoint(root, include_vision=True, include_audio=True)
            out = Path(td) / "out_audio.ninfer"

            report = convert_gemma_embedding2(
                root, out, name="eg2-audio", components="text,audio"
            )
            self.assertEqual(list(report["components"].keys()), [COMPONENT, AUDIO_COMPONENT])
            self.assertEqual(report["tensors"], 33 + 50)
            self.assertEqual(report["parameters"], 39 + 54)
            self.assertEqual(report["resources"], 3)

    def test_requesting_audio_without_audio_weights_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "hf"
            root.mkdir()
            _make_synthetic_hf_checkpoint(root, include_vision=True, include_audio=False)
            out = Path(td) / "out_fail_audio.ninfer"

            with self.assertRaisesRegex(ValueError, "audio"):
                convert_gemma_embedding2(root, out, components="text,audio")


if __name__ == "__main__":
    unittest.main()
