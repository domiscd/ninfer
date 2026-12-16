"""Tests for Qwen4 causal DFlash2 conversion, Q8 mixed recipe, and proposal-head wiring."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert.__main__ import main

from tests.convert.test_qwen4_exp_convert import (
    _checkpoint_compat,
    _official_tensors,
    _qwen4_moe_source_config,
)


def _causal_dflash2_checkpoint(root: Path, text_cfg: dict) -> Path:
    root.mkdir()
    h = text_cfg["hidden_size"]
    vocab = text_cfg["vocab_size"]
    rank, top_k = 16, min(4, vocab)
    d2_cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": h,
        "vocab_size": vocab,
        "num_target_layers": text_cfg["num_hidden_layers"],
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "num_hidden_layers": 1,
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000000,
        "hidden_act": "silu",
        "attention_bias": False,
        "is_causal": True,
        "use_sliding_window": True,
        "max_window_layers": 0,
        "sliding_window": 64,
        "dflash_config": {
            "target_layer_ids": [0, 1],
            "mask_token_id": 1,
            "block_size": 8,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": rank,
            "selector_top_k": top_k,
            "sample_from_anchor": False,
            "input_embedding_scale": 1.0,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
        },
    }
    (root / "config.json").write_text(json.dumps(d2_cfg))
    groups = h // 16
    tensors = {
        "fc.weight": torch.randn((h, 2 * h), dtype=torch.bfloat16),
        "hidden_norm.weight": torch.ones((h,), dtype=torch.bfloat16),
        "norm.weight": torch.ones((h,), dtype=torch.bfloat16),
        "layers.0.input_layernorm.weight": torch.ones((h,), dtype=torch.bfloat16),
        "layers.0.post_attention_layernorm.weight": torch.ones((h,), dtype=torch.bfloat16),
        "layers.0.self_attn.q_proj.weight": torch.randn((64, h), dtype=torch.bfloat16),
        "layers.0.self_attn.k_proj.weight": torch.randn((32, h), dtype=torch.bfloat16),
        "layers.0.self_attn.v_proj.weight": torch.randn((32, h), dtype=torch.bfloat16),
        "layers.0.self_attn.q_norm.weight": torch.ones((16,), dtype=torch.bfloat16),
        "layers.0.self_attn.k_norm.weight": torch.ones((16,), dtype=torch.bfloat16),
        "layers.0.self_attn.o_proj.weight": torch.randn((h, 64), dtype=torch.bfloat16),
        "layers.0.mlp.gate_proj.weight": torch.randn((128, h), dtype=torch.bfloat16),
        "layers.0.mlp.up_proj.weight": torch.randn((128, h), dtype=torch.bfloat16),
        "layers.0.mlp.down_proj.weight": torch.randn((h, 128), dtype=torch.bfloat16),
        "layers.0.attention_conv.base_kernel": torch.randn((2, 2, h), dtype=torch.bfloat16),
        "layers.0.attention_conv.kernel_projection.weight": torch.randn(
            (4 * groups, h), dtype=torch.bfloat16
        ),
        "layers.0.mlp_conv.base_kernel": torch.randn((2, 2, h), dtype=torch.bfloat16),
        "layers.0.mlp_conv.kernel_projection.weight": torch.randn(
            (4 * groups, h), dtype=torch.bfloat16
        ),
        "candidate_selector.hidden_projection.weight": torch.randn(
            (rank, h), dtype=torch.bfloat16
        ),
        "candidate_selector.predecessor_codebook": torch.randn(
            (vocab, rank), dtype=torch.bfloat16
        ),
        "candidate_selector.successor_codebook": torch.randn(
            (vocab, rank), dtype=torch.bfloat16
        ),
    }
    save_file(tensors, root / "model.safetensors")
    return root


def test_qwen4_dflash2_causal_and_q8_recipe(tmp_path):
    config = _qwen4_moe_source_config(nested=True)
    text_cfg = config["text_config"]
    tensors = _official_tensors(text_cfg, nested=True, seed=41)
    qwen4_checkpoint, _ = _checkpoint_compat(tmp_path / "qwen4", config, tensors)
    d2_root = _causal_dflash2_checkpoint(tmp_path / "dflash2", text_cfg)

    destination = tmp_path / "qwen4_dflash2.ninfer"
    main(
        [
            "--model",
            str(qwen4_checkpoint),
            "--source",
            f"dflash2={d2_root}",
            "--recipe",
            "qwen4_35b_a3b_a16",
            "--components",
            "text,mtp,dflash2",
            "--device",
            "cpu",
            "--out",
            str(destination),
        ]
    )
    with Artifact(destination) as artifact:
        directory = artifact.directory
        assert set(directory.components) == {"text", "mtp", "dflash2"}
        d2 = directory.components["dflash2"]["config"]
        assert d2["is_causal"] is True
        assert d2["sliding_window"] == 64
        assert d2["dflash_config"]["target_layer_ids"] == [0, 1]
        assert (
            directory.bindings["dflash2/token_embedding"]
            == directory.bindings["text/token_embedding"]
        )
        assert (
            directory.bindings["dflash2/output_head"]
            == directory.bindings["text/output_head"]
        )
        assert (
            directory.bindings["dflash2/layers/0/attention/context_key"]
            == directory.bindings["dflash2/layers/0/attention/key"]
        )
        assert (
            directory.bindings["dflash2/layers/0/attention/context_value"]
            == directory.bindings["dflash2/layers/0/attention/value"]
        )
        objects = {o.id: o for o in directory.objects}
        for name in (
            "dflash2/feature_projection",
            "dflash2/layers/0/attention/query",
            "dflash2/layers/0/attention/output",
            "dflash2/layers/0/mlp/gate",
            "dflash2/layers/0/mlp/down",
            "dflash2/candidate_selector/predecessor_codebook",
            "dflash2/candidate_selector/successor_codebook",
        ):
            obj_id = binding_parts(directory.bindings[name], objects)[0][0]
            assert objects[obj_id].format == "q8_g32_fp16", name
        for name in (
            "dflash2/layers/0/attention_conv/kernel_projection",
            "dflash2/layers/0/mlp_conv/kernel_projection",
            "dflash2/candidate_selector/hidden_projection",
            "dflash2/context_norm",
            "dflash2/final_norm",
        ):
            obj_id = binding_parts(directory.bindings[name], objects)[0][0]
            assert objects[obj_id].format == "bf16", name
        proposal_inputs = {
            u["input"] for u in directory.uses if u["parameter"] == "proposal/head"
        }
        assert proposal_inputs == {"mtp/final_hidden", "dflash2/final_hidden"}
