"""Tests for nvfp4_batched_mse and the 3 GSQ-RCO Blackwell Qwen4-35B-A3B recipes."""

from __future__ import annotations

from decimal import Decimal, localcontext
import json
from math import prod
from pathlib import Path
import struct

import numpy as np
import pytest
import torch

from tools.artifact.codecs.nvfp4 import decode_nvfp4_words
from tools.artifact.layouts import BATCHED_BLOCK_SCALE_K16_M128X4_V1, encoded_size
from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorSpec, binding_parts
from tools.convert import qwen4_exp
from tools.convert.methods import (
    METHODS,
    AuxiliaryValue,
    MethodInput,
    PrepareRequest,
    nvfp4_batched_maxabs,
    nvfp4_batched_mse,
)
from tools.convert.model import Model, Parameter
from tools.convert.official_recipes import (
    FP8,
    FP8_BLOCK128,
    FP8_FP32,
    NF4,
    Q4,
    Q5,
    Q6,
    Q8,
    RECIPES,
    _QWEN4_RCO_ASYM_GDN_IN_Q8_LAYERS,
    _QWEN4_RCO_ASYM_GDN_OUT_BF16_LAYERS,
    _QWEN4_RCO_ASYM_Q4_Q6_MOE_LAYERS,
    _QWEN4_RCO_ASYM_QSA_OUT_BF16_LAYERS,
    _QWEN4_RCO_ASYM_QSA_QGKV_BF16_LAYERS,
    _QWEN4_RCO_BALANCED_FP8_MOE_LAYERS,
    _QWEN4_RCO_BALANCED_GDN_IN_Q8_LAYERS,
    _QWEN4_RCO_BALANCED_GDN_OUT_BF16_LAYERS,
    _QWEN4_RCO_BALANCED_GDN_OUT_Q8_LAYERS,
    _QWEN4_RCO_BALANCED_NVFP4_A16_LAYERS,
    _QWEN4_RCO_BALANCED_QSA_OUT_BF16_LAYERS,
    _QWEN4_RCO_BALANCED_QSA_QGKV_BF16_LAYERS,
    _QWEN4_RCO_QUALITY_FP8_MOE_LAYERS,
    _qwen4_35b_a3b_rco,
)
from tools.convert.pipeline import convert
from tools.convert.quantization.stored_scale import quantize_stored_scale
from tools.convert.qwen4_calibrate import (
    build_calibration_document,
    divisor as cal_divisor,
    qwen4_expert_calibration_sites,
)
from tools.convert.recipe import Recipe
from tools.convert.sources.logical import LogicalSource, array_source
from tools.convert.sources.safetensors import SafetensorsSource

from tests.convert.test_qwen4_exp_convert import (
    _checkpoint_compat,
    _official_tensors,
    _qwen4_moe_source_config,
)
from tests.convert.test_qwen4_turbo_recipe import _dflash2_companion


_E2M1_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)


def _decode_nvfp4_bank_fp64(payload: bytes, shape: tuple[int, int, int]) -> torch.Tensor:
    """Independent FP64 decoder for rank-3 [E, N, K] batched NVFP4 payloads."""
    e, n, k = shape
    codes, scales, divisors = decode_nvfp4_words(payload, shape)
    lo = codes & 0x0F
    hi = codes >> 4
    nibbles = torch.stack((lo, hi), dim=-1).reshape(e, n, k)
    mag = _E2M1_TABLE[(nibbles & 7).long()]
    sign = torch.where((nibbles & 8) != 0, -1.0, 1.0)
    scale_fp64 = scales.view(torch.float8_e4m3fn).to(torch.float64)
    reconstructed = (sign * mag).reshape(e, n, k // 16, 16) * scale_fp64[..., None]
    return reconstructed.reshape(e, n, k) / divisors.to(torch.float64)[:, None, None]


def _decimal_nvfp4_group_oracle(group, divisor_fp32: float) -> tuple[list[int], int]:
    """Independent 100-digit Decimal oracle for one NVFP4 16-element group."""
    with localcontext() as ctx:
        ctx.prec = 100
        table = [Decimal(x) / 2 for x in (0, 1, 2, 3, 4, 6, 8, 12)]
        x = [Decimal(float(w)) * Decimal(divisor_fp32) for w in group]
        if not any(x):
            return [0] * 16, 0
        best = None
        for word in range(1, 127):
            exp, mant = divmod(word, 8)
            scale = (
                Decimal(mant) / 512
                if exp == 0
                else Decimal(8 + mant) * Decimal(2) ** (exp - 10)
            )
            codes, err = [], Decimal(0)
            for value in x:
                target = abs(value)
                code = min(
                    range(8),
                    key=lambda j: (abs(target - table[j] * scale), j % 2, j),
                )
                err += (target - table[code] * scale) ** 2
                codes.append(code | (8 if value < 0 else 0))
            if best is None or err < best[0]:
                best = (err, codes, word)
        return best[1], best[2]


def _convert_expert_bank(
    tmp_path: Path,
    values: torch.Tensor,
    method,
    *,
    name: str,
    policy: str = "A16Only",
    divisor_override: float | None = None,
) -> tuple[bytes, dict]:
    e, n, k = values.shape
    model = Model({"text": {"config": {}}})
    model.add(Parameter("experts", (e, n, k), array_source(values, "experts"), inputs=("x",)))
    recipe = Recipe(model)
    recipe.assign(
        "experts",
        format="nvfp4",
        layout=BATCHED_BLOCK_SCALE_K16_M128X4_V1.name,
        method=method,
        activation_policy=policy,
    )
    if divisor_override is not None:
        recipe.use(
            "experts",
            "x",
            auxiliaries={"activation_input_divisor": AuxiliaryValue.activation_scale(divisor_override)},
        )
    out_path = tmp_path / f"{name}.ninfer"
    report = convert(model, recipe, out_path, device="cpu")
    with Artifact(out_path) as artifact:
        oid = artifact.directory.bindings["experts"]["object"]
        payload = bytes(artifact.read_object(oid))
    return payload, report


# ---------------------------------------------------------------------------
# 1. nvfp4_batched_mse unit, parity, edge-case, and MSE optimality tests
# ---------------------------------------------------------------------------


def test_nvfp4_batched_mse_registered_and_decoder_parity(tmp_path):
    assert METHODS["nvfp4_batched_mse"] is nvfp4_batched_mse

    gen = torch.Generator().manual_seed(2026)
    e, n, k = 5, 128, 64
    values = torch.zeros((e, n, k), dtype=torch.float32)

    # Expert 0: heavy-tailed Gaussian + sparse outliers.
    values[0] = torch.randn((n, k), generator=gen) * 0.25
    values[0, 0, 0] = 18.5
    values[0, 17, 33] = -24.0

    # Expert 1: all-zero expert (including -0.0 rows).
    values[1, 0].fill_(-0.0)

    # Expert 2: E2M1 midpoint ties + zero groups + tiny groups.
    values[2, 0, :16] = torch.tensor(
        [-0.25, 0.25, -0.75, 0.75, -1.25, 1.25, -1.75, 1.75, -2.5, 2.5, -3.5, 3.5, -5.0, 5.0, -6.0, 6.0]
    )
    values[2, 1, :16] = 2.0**-15
    values[2, 2, :16] = 0.0
    values[2, 3:, :] = torch.randn((n - 3, k), generator=gen) * 0.5

    # Expert 3: subnormal nonzero values (divisor clamps cleanly to FLT_MAX).
    values[3, 0, 0] = 1e-40
    values[3, 1, 1] = -5e-41

    # Expert 4: extreme large finite values near FLT_MAX.
    values[4, 0, 0] = 3.4e38
    values[4, 0, 1] = -3.4e38
    values[4, 1, :16] = 1.0e37

    payload, _ = _convert_expert_bank(tmp_path, values, "nvfp4_batched_mse", name="edge_cases")
    codes, scales, divisors = decode_nvfp4_words(payload, (e, n, k))

    assert codes.shape == (e, n, k // 2)
    assert scales.shape == (e, n, k // 16)
    assert divisors.shape == (e,)
    assert bool(torch.isfinite(divisors).all()) and bool((divisors > 0).all())
    assert bool((scales <= 126).all())

    # Expert 1 (all-zero) must have divisor 1.0 and all-zero codes/scales.
    assert divisors[1].item() == 1.0
    assert bool((codes[1] == 0).all())
    assert bool((scales[1] == 0).all())

    # Expert 3 (subnormal) clamped cleanly without OverflowError/NaN/Inf.
    assert divisors[3].item() == pytest.approx(float(torch.finfo(torch.float32).max))

    # Every expert matches quantize_stored_scale directly on CPU.
    for expert in range(e):
        div_bytes = struct.pack("<f", divisors[expert].item())
        ref = quantize_stored_scale(values[expert], "nvfp4", div_bytes, device="cpu")
        assert torch.equal(codes[expert], ref.codes)
        assert torch.equal(scales[expert], ref.scales)

    # Independent 100-digit Decimal oracle check on representative rows of Expert 0 and Expert 2.
    for expert, row in ((0, 0), (0, 17), (2, 0), (2, 1), (2, 2)):
        div_f = divisors[expert].item()
        for grp in range(k // 16):
            raw_bytes = codes[expert, row, grp * 8 : (grp + 1) * 8]
            got_codes = torch.stack((raw_bytes & 15, raw_bytes >> 4), dim=-1).reshape(16).tolist()
            got_scale = int(scales[expert, row, grp].item())
            exp_codes, exp_scale = _decimal_nvfp4_group_oracle(
                values[expert, row, grp * 16 : (grp + 1) * 16].tolist(), div_f
            )
            assert (got_codes, got_scale) == (exp_codes, exp_scale)


def test_nvfp4_batched_mse_strictly_better_or_equal_mse_vs_maxabs(tmp_path):
    gen = torch.Generator().manual_seed(777)
    e, n, k = 4, 128, 128
    # Synthetic heavy-tailed expert tensors (Gaussian bulk + sparse high-magnitude spikes).
    base = torch.randn((e, n, k), generator=gen) * 0.15
    spike_mask = torch.rand((e, n, k), generator=gen) < 0.02
    spikes = torch.randn((e, n, k), generator=gen) * 6.0
    values = torch.where(spike_mask, spikes, base).to(torch.bfloat16)

    payload_maxabs, _ = _convert_expert_bank(
        tmp_path, values, nvfp4_batched_maxabs, name="maxabs", policy="AllowA4", divisor_override=1.0
    )
    payload_mse, _ = _convert_expert_bank(
        tmp_path, values, nvfp4_batched_mse, name="mse", policy="AllowA4", divisor_override=1.0
    )

    ref = values.to(torch.float64)
    rec_maxabs = _decode_nvfp4_bank_fp64(payload_maxabs, (e, n, k))
    rec_mse = _decode_nvfp4_bank_fp64(payload_mse, (e, n, k))

    err_maxabs = (ref - rec_maxabs).square().reshape(e, n, k // 16, 16).mean(dim=-1)
    err_mse = (ref - rec_mse).square().reshape(e, n, k // 16, 16).mean(dim=-1)

    # Every single G16 group must have MSE <= maxabs (within FP64 rounding tolerance).
    assert bool((err_mse <= err_maxabs + 1e-12).all())
    # Every expert must have strictly lower MSE on heavy-tailed weights.
    for expert in range(e):
        assert float(err_mse[expert].mean()) < float(err_maxabs[expert].mean())


def test_nvfp4_batched_mse_validation_errors(tmp_path):
    # Rejects rank-2 targets or non-batched layout.
    spec_2d = TensorSpec("w", (128, 64), "nvfp4", "block_scale_k16_m128x4_v1")
    src_2d = array_source(torch.ones((128, 64), dtype=torch.float32), "w")
    req_2d = PrepareRequest(spec_2d, (MethodInput("w", src_2d, ()),), {}, {}, device="cpu")
    with pytest.raises(ValueError, match="expert-bank"):
        nvfp4_batched_mse(req_2d)

    # Rejects AllowA4 without explicit activation divisor.
    spec_3d = TensorSpec("w", (2, 128, 64), "nvfp4", BATCHED_BLOCK_SCALE_K16_M128X4_V1.name)
    src_3d = array_source(torch.ones((2, 128, 64), dtype=torch.float32), "w")
    req_a4_no_div = PrepareRequest(
        spec_3d,
        (MethodInput("w", src_3d, (("w", "x"),)),),
        {("w", "x"): "AllowA4"},
        {},
        device="cpu",
    )
    with pytest.raises(ValueError, match="activation divisor"):
        nvfp4_batched_mse(req_a4_no_div)

    # Rejects NaN and Inf.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad = torch.zeros((2, 128, 64), dtype=torch.float32)
        bad[1, 0, 0] = bad_val
        with pytest.raises(ValueError, match="NaN or infinity"):
            _convert_expert_bank(tmp_path, bad, nvfp4_batched_mse, name=f"bad_{bad_val}")

    # Rejects non-floating-point tensors (convert() wraps produce() errors in ValueError).
    int_vals = torch.ones((2, 128, 64), dtype=torch.int32)
    with pytest.raises(ValueError, match="floating-point") as exc_info:
        _convert_expert_bank(tmp_path, int_vals, nvfp4_batched_mse, name="bad_int")
    assert isinstance(exc_info.value.__cause__, TypeError)


# ---------------------------------------------------------------------------
# 2. Full 40-layer Qwen4-35B-A3B RCO dry-run plan verification
# ---------------------------------------------------------------------------


def _dummy_bf16_source(shape: tuple[int, ...], label: str, dtype=torch.bfloat16) -> LogicalSource:
    def read(begin: int, end: int) -> torch.Tensor:
        return torch.zeros(end - begin, dtype=dtype)

    return LogicalSource(shape, label, read)


def _build_40l_qwen4_metadata_model(*, include_vision=True, include_mtp=True, include_dflash2=True) -> Model:
    """Build an exact 40-layer Qwen4-35B-A3B logical Model with zero-allocation stub sources."""
    h, vocab, layers = 2048, 248320, 40
    e, i, is_ = 256, 512, 512
    hc_c, hc_r = 4, 256
    q_w, kv_w, iq_w, ik_w = 4096, 512, 512, 128
    gdn_k_w, gdn_v_w, gdn_nv = 2048, 4096, 32
    ple_rows, ple_k, ple_shards = 1000004, 160, 128
    layer_types = ["indexed_attention" if l % 4 == 3 else "linear_attention" for l in range(layers)]

    text_cfg = {
        "architectures": ["Qwen4ExpForCausalLM"],
        "model_type": "qwen4_exp_text",
        "hidden_size": h,
        "vocab_size": vocab,
        "num_hidden_layers": layers,
        "num_experts": e,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": i,
        "shared_expert_intermediate_size": is_,
        "hc_count": hc_c,
        "hc_lowrank": hc_r,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": gdn_nv,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "ple_layer_ids": [1],
        "split_ngram_parts": ple_shards,
        "ple_shard_shape": [ple_rows, ple_k],
        "ple_embed_dim": h,
        "ple_conv_kernel_size": 4,
        "layer_types": layer_types,
    }
    components: dict = {"text": {"config": text_cfg}}
    if include_vision:
        components["vision"] = {
            "config": {
                "model_type": "qwen4_exp_vision",
                "depth": 27,
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_heads": 16,
                "patch_size": 16,
                "temporal_patch_size": 2,
                "spatial_merge_size": 2,
                "in_channels": 3,
                "num_position_embeddings": 2304,
                "out_hidden_size": h,
            },
            "target": "text",
        }
    if include_mtp:
        components["mtp"] = {
            "config": {
                "architectures": ["Qwen4ExpMTP"],
                "model_type": "qwen4_exp_mtp",
                "num_hidden_layers": 1,
                "layer_types": ["indexed_attention"],
            },
            "target": "text",
        }
    if include_dflash2:
        components["dflash2"] = {
            "config": {
                "num_hidden_layers": 5,
                "hidden_size": h,
                "intermediate_size": 6144,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 128,
            },
            "target": "text",
        }

    model = Model(components)

    def add(name, shape, *, inputs=(), direct="bf16", residency=None):
        dtype = torch.float32 if direct == "fp32" else torch.bfloat16
        model.add(
            Parameter(
                name,
                shape,
                _dummy_bf16_source(shape, name, dtype=dtype),
                inputs=inputs,
                direct_format=direct,
                residency=residency or name.split("/")[0],
            )
        )

    def add_hc(p, inject=True):
        add(p + "norm", (hc_c * h,))
        add(p + "down", (hc_r, hc_c * h), inputs=(p + "normalized_streams",))
        add(p + "up", (hc_c * h, hc_r), inputs=(p + "lowrank_activation",))
        if inject:
            add(p + "inject", (hc_c, hc_c * h), inputs=(p + "normalized_streams",))
            model.packing_groups.append((p + "down", p + "inject"))

    def add_gdn(p):
        for role, n in (("query", gdn_k_w), ("key", gdn_k_w), ("value", gdn_v_w), ("z", gdn_v_w)):
            add(p + "gdn/" + role, (n, h), inputs=(p + "attention_input",))
        for role in ("a_projection", "b_projection"):
            add(p + "gdn/" + role, (gdn_nv, h), inputs=(p + "attention_input",))
        add(p + "gdn/output", (h, gdn_v_w), inputs=(p + "gdn/gated_output",))
        add(p + "gdn/convolution", (4, 2 * gdn_k_w + gdn_v_w))
        add(p + "gdn/a_log", (gdn_nv,), direct="fp32")
        add(p + "gdn/dt_bias", (gdn_nv,), direct="fp32")
        add(p + "gdn/norm", (128,))
        model.packing_groups.append(tuple(p + "gdn/" + r for r in ("query", "key", "value", "z")))
        model.packing_groups.append((p + "gdn/a_projection", p + "gdn/b_projection"))

    def add_qsa(p, mtp=False):
        for role, n in (
            ("query", q_w),
            ("output_gate", q_w),
            ("key", kv_w),
            ("value", kv_w),
            ("index_query", iq_w),
            ("index_key", ik_w),
        ):
            add(p + "attention/" + role, (n, h), inputs=(p + "attention_input",))
        add(p + "attention/output", (h, q_w), inputs=(p + "attention/gated_output",))
        for role, n in (("query_norm", 256), ("key_norm", 256), ("index_query_norm", 128), ("index_key_norm", 128)):
            add(p + "attention/" + role, (n,))
        groups = (
            [("key", "value", "index_key", "query", "output_gate", "index_query")]
            if mtp
            else [("query", "output_gate"), ("key", "value", "index_query", "index_key")]
        )
        for grp in groups:
            model.packing_groups.append(tuple(p + "attention/" + r for r in grp))

    def add_moe(p):
        add(p + "moe/router", (e, h), inputs=(p + "moe_input",))
        add(p + "moe/shared_score", (1, h), inputs=(p + "moe_input",))
        add(p + "moe/shared/gate", (is_, h), inputs=(p + "moe_input",))
        add(p + "moe/shared/up", (is_, h), inputs=(p + "moe_input",))
        model.packing_groups.append(
            tuple(p + "moe/" + x for x in ("router", "shared_score", "shared/gate", "shared/up"))
        )
        add(p + "moe/shared/down", (h, is_), inputs=(p + "moe/shared/product",))
        for role in ("gate", "up", "down"):
            shape = (e, h, i) if role == "down" else (e, i, h)
            inp = p + "moe/experts/product" if role == "down" else p + "moe_input"
            add(p + "moe/experts/" + role, shape, inputs=(inp,))

    add("text/token_embedding", (vocab, h))
    add("text/output_head", (vocab, h), inputs=("text/final_hidden",))
    add_hc("text/final_hc/", inject=False)
    for l, kind in enumerate(layer_types):
        p = f"text/layers/{l}/"
        add_hc(p + "attention_hc/")
        add_hc(p + "moe_hc/")
        add_moe(p)
        if kind == "linear_attention":
            add_gdn(p)
        else:
            add_qsa(p)
        if l == 1:
            add(p + "ple/key", (h * hc_c, h), inputs=(p + "ple/embedding",))
            add(p + "ple/value", (h, h), inputs=(p + "ple/embedding",))
            model.packing_groups.append((p + "ple/key", p + "ple/value"))
            for r in ("norm_key", "norm_query", "norm_conv"):
                add(p + "ple/" + r, (h * hc_c,))
            add(p + "ple/convolution", (4, h * hc_c))
            add(p + "ple/table", (ple_shards * ple_rows, ple_k), residency="text")

    if include_vision:
        vh, vi, vk = 1152, 4304, 3 * 2 * 16 * 16
        add("vision/patch_embedding", (vh, vk), inputs=("vision/patch_input",))
        add("vision/patch_embedding_bias", (vh,))
        add("vision/position_embedding", (2304, vh))
        for l in range(27):
            p = f"vision/layers/{l}/"
            for norm in ("norm1", "norm2"):
                for kind in ("weight", "bias"):
                    add(p + norm + "_" + kind, (vh,))
            for r in ("query", "key", "value"):
                add(p + "attention/" + r, (vh, vh), inputs=(p + "attention_input",))
                add(p + "attention/" + r + "_bias", (vh,))
            model.packing_groups.append(tuple(p + "attention/" + r for r in ("query", "key", "value")))
            model.packing_groups.append(tuple(p + "attention/" + r + "_bias" for r in ("query", "key", "value")))
            for role, n, k, inp in (
                ("attention/output", vh, vh, "attention_output"),
                ("mlp/fc1", vi, vh, "mlp_input"),
                ("mlp/fc2", vh, vi, "mlp_activation"),
            ):
                add(p + role, (n, k), inputs=(p + inp,))
                add(p + role + "_bias", (n,))
        m = vh * 4
        add("vision/merger/norm_weight", (vh,))
        add("vision/merger/norm_bias", (vh,))
        add("vision/merger/fc1", (m, m), inputs=("vision/merger/input",))
        add("vision/merger/fc1_bias", (m,))
        add("vision/merger/fc2", (h, m), inputs=("vision/merger/activation",))
        add("vision/merger/fc2_bias", (h,))

    if include_mtp:
        add("mtp/token_embedding", (vocab, h))
        add("mtp/output_head", (vocab, h), inputs=("mtp/final_hidden",))
        add_hc("mtp/final_hc/", inject=False)
        add("mtp/pre_fc_embedding_norm", (h,))
        add("mtp/pre_fc_hidden_norm", (h * hc_c,))
        add("mtp/fc_embedding", (h, h), inputs=("mtp/normalized_embedding",))
        add("mtp/fc_hidden", (h, h), inputs=("mtp/normalized_hidden_streams",))
        add_hc("mtp/layers/0/attention_hc/")
        add_hc("mtp/layers/0/moe_hc/")
        add_qsa("mtp/layers/0/", mtp=True)
        add_moe("mtp/layers/0/")

    if include_dflash2:
        add("dflash2/token_embedding", (vocab, h))
        add("dflash2/output_head", (vocab, h), inputs=("dflash2/final_hidden",))
        add("dflash2/feature_projection", (h, 5 * h), inputs=("dflash2/target_hidden",))
        add("dflash2/candidate_selector/hidden_projection", (64, h), inputs=("dflash2/hidden",))
        add("dflash2/candidate_selector/predecessor_codebook", (vocab, 64))
        add("dflash2/candidate_selector/successor_codebook", (vocab, 64))
        for l in range(5):
            p = f"dflash2/layers/{l}/"
            for r, n in (("query", 2048), ("key", 256), ("value", 256), ("context_key", 256), ("context_value", 256)):
                add(p + "attention/" + r, (n, h), inputs=(p + "attention_input",))
            add(p + "attention/output", (h, 2048), inputs=(p + "attention_out",))
            add(p + "attention_conv/kernel_projection", (256, h), inputs=(p + "conv_in",))
            add(p + "mlp_conv/kernel_projection", (256, h), inputs=(p + "mlp_conv_in",))
            add(p + "mlp/gate", (6144, h), inputs=(p + "mlp_in",))
            add(p + "mlp/up", (6144, h), inputs=(p + "mlp_in",))
            add(p + "mlp/down", (h, 6144), inputs=(p + "mlp_act",))

    return model


@pytest.mark.parametrize(
    "recipe_name,expected_non_ple_gib_range,expected_total_gib_range",
    [
        ("qwen4_35b_a3b_pro6000_rco_balanced", (26.0, 27.0), (36.8, 38.0)),
        ("qwen4_35b_a3b_pro6000_rco_quality", (29.3, 30.5), (40.2, 41.5)),
        ("qwen4_35b_a3b_rtx5090_rco_asym", (21.4, 22.4), (32.3, 33.4)),
    ],
)
def test_40l_qwen4_rco_recipes_full_plan_and_loader_invariants(
    recipe_name, expected_non_ple_gib_range, expected_total_gib_range
):
    model = _build_40l_qwen4_metadata_model(include_vision=True, include_mtp=True, include_dflash2=True)
    recipe = Recipe(model)
    RECIPES[recipe_name](model, recipe, {})
    prepared = recipe.prepare(device="cpu")

    # Zero unhandled tensors: every logical parameter is bound.
    assert set(prepared.bindings) == set(model.parameters)

    jobs_by_id = {job.spec.id: job for job in prepared.weights}
    uses_by_key = {(u["parameter"], u["input"]): u for u in prepared.uses}

    def parent_ids(param: str) -> list[str]:
        b = prepared.bindings[param]
        if "object" in b:
            return [b["object"]]
        return [part["object"] for part in b["parts"]]

    def job_of(param: str):
        ids = set(parent_ids(param))
        assert len(ids) == 1, f"{param} unexpectedly spans multiple parents: {ids}"
        return jobs_by_id[next(iter(ids))]

    # 1. Spine: BF16 token_embedding, FP8_ROW_BF16 output_head (DFlash2 shortlist safe), shared by MTP & DFlash2.
    assert job_of("text/token_embedding").spec.format == "bf16"
    assert job_of("text/output_head").spec.format == FP8
    assert uses_by_key[("text/output_head", "text/final_hidden")]["activation_policy"] == "AllowA8"
    for comp in ("mtp", "dflash2"):
        assert prepared.bindings[f"{comp}/token_embedding"] == prepared.bindings["text/token_embedding"]
        assert prepared.bindings[f"{comp}/output_head"] == prepared.bindings["text/output_head"]

    # 2. HC invariants: text/final_hc BF16; all 80 text layer HCs FP8 down/up + separated BF16 inject.
    assert job_of("text/final_hc/down").spec.format == "bf16"
    assert job_of("text/final_hc/up").spec.format == "bf16"
    assert job_of("mtp/final_hc/down").spec.format == "bf16"
    for layer in range(40):
        for block in ("attention_hc/", "moe_hc/"):
            root = f"text/layers/{layer}/{block}"
            assert job_of(root + "down").spec.format == FP8
            assert job_of(root + "up").spec.format == FP8
            assert job_of(root + "inject").spec.format == "bf16"
            assert job_of(root + "norm").spec.format == "bf16"
            assert job_of(root + "down").spec.id != job_of(root + "inject").spec.id

    # 3. GDN and QSA invariants across all 40 layers.
    for layer in range(40):
        p = f"text/layers/{layer}/"
        if layer % 4 != 3:
            # GDN: in (12288x2048) MUST be Q8 or FP8_ROW_FP32 (never BF16!) and packed into one parent.
            in_jobs = {job_of(p + "gdn/" + r).spec.id for r in ("query", "key", "value", "z")}
            assert len(in_jobs) == 1
            gdn_in_job = job_of(p + "gdn/query")
            assert gdn_in_job.spec.shape == (12288, 2048)
            assert gdn_in_job.spec.format in (Q8, FP8_FP32)
            assert gdn_in_job.spec.format != "bf16"

            # GDN a/b BF16, a_log/dt_bias FP32.
            assert job_of(p + "gdn/a_projection").spec.format == "bf16"
            assert job_of(p + "gdn/b_projection").spec.format == "bf16"
            assert job_of(p + "gdn/a_log").spec.format == "fp32"
            assert job_of(p + "gdn/dt_bias").spec.format == "fp32"

            # GDN output (2048x4096) in {bf16, Q8, FP8_FP32}.
            gdn_out_job = job_of(p + "gdn/output")
            assert gdn_out_job.spec.shape == (2048, 4096)
            assert gdn_out_job.spec.format in ("bf16", Q8, FP8_FP32)

            if recipe_name == "qwen4_35b_a3b_pro6000_rco_balanced":
                assert gdn_in_job.spec.format == (Q8 if layer in _QWEN4_RCO_BALANCED_GDN_IN_Q8_LAYERS else FP8_FP32)
                expected_out = (
                    "bf16"
                    if layer in _QWEN4_RCO_BALANCED_GDN_OUT_BF16_LAYERS
                    else (Q8 if layer in _QWEN4_RCO_BALANCED_GDN_OUT_Q8_LAYERS else FP8_FP32)
                )
                assert gdn_out_job.spec.format == expected_out
            elif recipe_name == "qwen4_35b_a3b_pro6000_rco_quality":
                assert gdn_in_job.spec.format == Q8
                assert gdn_out_job.spec.format == "bf16"
            else:
                assert gdn_in_job.spec.format == (Q8 if layer in _QWEN4_RCO_ASYM_GDN_IN_Q8_LAYERS else FP8_FP32)
                assert gdn_out_job.spec.format == (
                    "bf16" if layer in _QWEN4_RCO_ASYM_GDN_OUT_BF16_LAYERS else FP8_FP32
                )
        else:
            # QSA: MUST satisfy PackedQsaProjectionProfile: qgkv [9216,2048] + separate BF16 index [640,2048].
            qgkv_ids = {job_of(p + "attention/" + r).spec.id for r in ("query", "output_gate", "key", "value")}
            idx_ids = {job_of(p + "attention/" + r).spec.id for r in ("index_query", "index_key")}
            assert len(qgkv_ids) == 1
            assert len(idx_ids) == 1
            assert qgkv_ids != idx_ids
            qgkv_job = job_of(p + "attention/query")
            idx_job = job_of(p + "attention/index_query")
            out_job = job_of(p + "attention/output")
            assert qgkv_job.spec.shape == (9216, 2048)
            assert idx_job.spec.shape == (640, 2048)
            assert idx_job.spec.format == "bf16"
            assert out_job.spec.shape == (2048, 4096)

            if recipe_name == "qwen4_35b_a3b_pro6000_rco_balanced":
                assert qgkv_job.spec.format == ("bf16" if layer in _QWEN4_RCO_BALANCED_QSA_QGKV_BF16_LAYERS else FP8_FP32)
                assert out_job.spec.format == ("bf16" if layer in _QWEN4_RCO_BALANCED_QSA_OUT_BF16_LAYERS else FP8_FP32)
            elif recipe_name == "qwen4_35b_a3b_pro6000_rco_quality":
                assert qgkv_job.spec.format == "bf16"
                assert out_job.spec.format == "bf16"
            else:
                assert qgkv_job.spec.format == ("bf16" if layer in _QWEN4_RCO_ASYM_QSA_QGKV_BF16_LAYERS else FP8_FP32)
                assert out_job.spec.format == ("bf16" if layer in _QWEN4_RCO_ASYM_QSA_OUT_BF16_LAYERS else FP8_FP32)

            # Policy must match format on QSA qgkv & index.
            expected_qgkv_pol = "A16Only" if qgkv_job.spec.format == "bf16" else "AllowA8"
            for r in ("query", "output_gate", "key", "value"):
                assert uses_by_key[(p + "attention/" + r, p + "attention_input")]["activation_policy"] == expected_qgkv_pol
            for r in ("index_query", "index_key"):
                assert uses_by_key[(p + "attention/" + r, p + "attention_input")]["activation_policy"] == "A16Only"

    # 4. MoE routed + shared-expert coupling invariants across all 40 text layers + MTP layer 0.
    moe_counts = {"fp8": 0, "nvfp4_a16": 0, "nvfp4_a4": 0, "q4_q6": 0}
    for prefix, is_text, layer in [(f"text/layers/{l}/moe/", True, l) for l in range(40)] + [
        ("mtp/layers/0/moe/", False, 0)
    ]:
        # Router + shared_score MUST share one BF16 (257, 2048) parent.
        router_job = job_of(prefix + "router")
        score_job = job_of(prefix + "shared_score")
        assert router_job.spec.id == score_job.spec.id
        assert router_job.spec.format == "bf16"
        assert router_job.spec.shape == (257, 2048)

        # Shared gate + up MUST share one (1024, 2048) parent matching shared down format.
        sg_job = job_of(prefix + "shared/gate")
        su_job = job_of(prefix + "shared/up")
        sd_job = job_of(prefix + "shared/down")
        assert sg_job.spec.id == su_job.spec.id
        assert sg_job.spec.shape == (1024, 2048)
        assert sg_job.spec.format == sd_job.spec.format

        # Routed gate & up share one parent; down has its own parent.
        gu_job = job_of(prefix + "experts/gate")
        assert gu_job.spec.id == job_of(prefix + "experts/up").spec.id
        dn_job = job_of(prefix + "experts/down")
        assert gu_job.spec.id != dn_job.spec.id

        gate_use = uses_by_key[(prefix + "experts/gate", prefix.replace("moe/", "moe_input"))]
        down_use = uses_by_key[(prefix + "experts/down", prefix + "experts/product")]

        if gu_job.spec.format == FP8_BLOCK128:
            assert dn_job.spec.format == FP8_BLOCK128
            assert gu_job.spec.shape == (256, 1024, 2048)
            assert dn_job.spec.shape == (256, 2048, 512)
            assert sg_job.spec.format == "bf16", "FP8 block MoE MUST pair with BF16 shared experts"
            assert gate_use["activation_policy"] == "AllowA8"
            assert down_use["activation_policy"] == "AllowA8"
            assert "auxiliaries" not in gate_use and "auxiliaries" not in down_use
            if is_text:
                moe_counts["fp8"] += 1
        elif gu_job.spec.format == "nvfp4":
            assert dn_job.spec.format == "nvfp4"
            assert gu_job.spec.layout == BATCHED_BLOCK_SCALE_K16_M128X4_V1.name
            assert dn_job.spec.layout == BATCHED_BLOCK_SCALE_K16_M128X4_V1.name
            assert gu_job.method_name == "nvfp4_batched_mse"
            assert dn_job.method_name == "nvfp4_batched_mse"
            assert sg_job.spec.format in ("bf16", FP8, FP8_FP32)
            assert gate_use["activation_policy"] == down_use["activation_policy"]
            if gate_use["activation_policy"] == "AllowA4":
                assert "activation_input_divisor" in gate_use.get("auxiliaries", {})
                assert "activation_input_divisor" in down_use.get("auxiliaries", {})
                if is_text:
                    moe_counts["nvfp4_a4"] += 1
            else:
                assert gate_use["activation_policy"] == "A16Only"
                assert "auxiliaries" not in gate_use and "auxiliaries" not in down_use
                if is_text:
                    moe_counts["nvfp4_a16"] += 1
        elif gu_job.spec.format == Q4:
            assert dn_job.spec.format == Q6
            assert gu_job.spec.shape == (256 * 1024, 2048)
            assert dn_job.spec.shape == (256 * 2048, 512)
            assert gu_job.spec.layout == "row_split_k128_v1"
            assert dn_job.spec.layout == "row_split_k128_v1"
            assert gu_job.method_name == "grouped_mse"
            assert dn_job.method_name == "grouped_mse"
            assert sg_job.spec.format == Q8, "Q4/Q6 MoE MUST pair with Q8_G32_FP16 shared experts"
            assert gate_use["activation_policy"] == "A16Only"
            assert down_use["activation_policy"] == "A16Only"
            assert "auxiliaries" not in gate_use and "auxiliaries" not in down_use
            if is_text:
                moe_counts["q4_q6"] += 1
        else:
            raise AssertionError(f"unexpected MoE format {gu_job.spec.format} at {prefix}")

    if recipe_name == "qwen4_35b_a3b_pro6000_rco_balanced":
        assert moe_counts == {"fp8": 16, "nvfp4_a16": 8, "nvfp4_a4": 16, "q4_q6": 0}
        assert len(_QWEN4_RCO_BALANCED_FP8_MOE_LAYERS) == 16
        assert len(_QWEN4_RCO_BALANCED_NVFP4_A16_LAYERS) == 8
    elif recipe_name == "qwen4_35b_a3b_pro6000_rco_quality":
        assert moe_counts == {"fp8": 24, "nvfp4_a16": 16, "nvfp4_a4": 0, "q4_q6": 0}
        assert len(_QWEN4_RCO_QUALITY_FP8_MOE_LAYERS) == 24
    else:
        assert moe_counts == {"fp8": 0, "nvfp4_a16": 0, "nvfp4_a4": 20, "q4_q6": 20}
        assert len(_QWEN4_RCO_ASYM_Q4_Q6_MOE_LAYERS) == 20

    # 5. PLE (128 NF4 shards), Vision (Q4/Q5/Q6/Q8), and DFlash2 bindings.
    ple_ids = parent_ids("text/layers/1/ple/table")
    assert len(ple_ids) == 128
    assert all(jobs_by_id[oid].spec.format == NF4 for oid in ple_ids)
    assert job_of("text/layers/1/ple/key").spec.format == "bf16"
    assert job_of("vision/patch_embedding").spec.format == Q6
    assert job_of("vision/layers/0/attention/query").spec.format == Q4
    assert job_of("vision/layers/0/attention/output").spec.format == Q5
    assert job_of("vision/merger/fc1").spec.format == Q8
    assert job_of("dflash2/layers/0/attention/query").spec.format == Q8
    assert job_of("dflash2/layers/0/attention_conv/kernel_projection").spec.format == "bf16"

    # 6. Verify expected VRAM footprint (excluding DFlash2 companion which is optional).
    total_bytes = 0
    ple_bytes = 0
    dflash_bytes = 0
    for job in prepared.weights:
        sz = encoded_size(job.spec.layout, job.spec.format, job.spec.shape, job.spec.layout_parameters)
        if all(p.startswith("dflash2/") for p in job.parameters):
            dflash_bytes += sz
            continue
        total_bytes += sz
        if any("ple/table" in p for p in job.parameters):
            ple_bytes += sz
    non_ple_gib = (total_bytes - ple_bytes) / (1024**3)
    total_gib = total_bytes / (1024**3)
    assert expected_non_ple_gib_range[0] <= non_ple_gib <= expected_non_ple_gib_range[1], (
        f"{recipe_name}: non-PLE {non_ple_gib:.2f} GiB outside {expected_non_ple_gib_range}"
    )
    assert expected_total_gib_range[0] <= total_gib <= expected_total_gib_range[1], (
        f"{recipe_name}: total {total_gib:.2f} GiB outside {expected_total_gib_range}"
    )


def test_40l_qwen4_rco_calibration_binds_only_allow_a4_layers(tmp_path):
    model = _build_40l_qwen4_metadata_model(include_vision=False, include_mtp=True, include_dflash2=False)
    sites = qwen4_expert_calibration_sites(40, include_mtp=True)
    maxima = {site: 3.0 + 0.25 * idx for idx, site in enumerate(sites)}
    doc = build_calibration_document(
        maxima, sites, model_id="synthetic-qwen4-40l", corpus="unit-test", tokens=256, provenance={}
    )
    cal_path = tmp_path / "cal40.json"
    cal_path.write_text(json.dumps(doc), encoding="utf-8")

    for recipe_name in ("qwen4_35b_a3b_pro6000_rco_balanced", "qwen4_35b_a3b_rtx5090_rco_asym"):
        recipe = Recipe(model)
        RECIPES[recipe_name](model, recipe, {"calibration": cal_path})
        prepared = recipe.prepare(device="cpu")
        aux_by_id = {spec.id: data for spec, data in prepared.auxiliaries}
        assert "auxiliary/shared/expert_activation_divisors" in aux_by_id
        assert "auxiliary/shared/mtp_expert_activation_divisors" in aux_by_id
        uses = {(u["parameter"], u["input"]): u for u in prepared.uses}
        for layer in range(40):
            u_gate = uses[(f"text/layers/{layer}/moe/experts/gate", f"text/layers/{layer}/moe_input")]
            u_down = uses[(f"text/layers/{layer}/moe/experts/down", f"text/layers/{layer}/moe/experts/product")]
            if u_gate["activation_policy"] == "AllowA4":
                ref_g = u_gate["auxiliaries"]["activation_input_divisor"]["parts"][0]
                ref_d = u_down["auxiliaries"]["activation_input_divisor"]["parts"][0]
                assert ref_g["object"] == "auxiliary/shared/expert_activation_divisors"
                assert ref_g["range"] == [2 * layer, 2 * layer + 1]
                assert ref_d["range"] == [2 * layer + 1, 2 * layer + 2]
                got_g = struct.unpack_from("<f", aux_by_id[ref_g["object"]], 2 * layer * 4)[0]
                assert got_g == cal_divisor(maxima[sites[2 * layer]])
            else:
                assert "auxiliaries" not in u_gate and "auxiliaries" not in u_down


def test_existing_turbo_recipe_preserves_nvfp4_batched_maxabs():
    model = _build_40l_qwen4_metadata_model(include_vision=False, include_mtp=False, include_dflash2=False)
    recipe = Recipe(model)
    RECIPES["qwen4_35b_a3b_pro6000_turbo_nvfp4"](model, recipe, {})
    prepared = recipe.prepare(device="cpu")
    nvfp4_methods = {job.method_name for job in prepared.weights if job.spec.format == "nvfp4"}
    assert nvfp4_methods == {"nvfp4_batched_maxabs"}


# ---------------------------------------------------------------------------
# 3. End-to-end mini artifact conversion on CPU for all 3 RCO recipes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "recipe_name",
    [
        "qwen4_35b_a3b_pro6000_rco_balanced",
        "qwen4_35b_a3b_pro6000_rco_quality",
        "qwen4_35b_a3b_rtx5090_rco_asym",
    ],
)
def test_qwen4_rco_recipes_end_to_end_cpu_convert(tmp_path, recipe_name):
    """Run real CPU artifact conversion on a compact synthetic Qwen4 checkpoint with
    Vision, MTP, and DFlash2 for all 3 official RCO recipes."""
    config = _qwen4_moe_source_config(nested=True)
    cfg = config["text_config"]
    # Align dimensions so every format (Q8, FP8_BLOCK128, NVFP4) satisfies tile rules.
    cfg["hidden_size"] = 128
    cfg["moe_intermediate_size"] = 128
    cfg["shared_expert_intermediate_size"] = 128
    cfg["linear_num_value_heads"] = 4
    cfg["linear_value_head_dim"] = 32
    cfg["num_attention_heads"] = 4
    cfg["head_dim"] = 32

    tensors = _official_tensors(cfg, nested=True, seed=53)
    source, _ = _checkpoint_compat(tmp_path / f"src_{recipe_name}", config, tensors)
    dflash_dir = _dflash2_companion(tmp_path / f"df_{recipe_name}", cfg)
    out_path = tmp_path / f"{recipe_name}.ninfer"

    with SafetensorsSource(source) as base, SafetensorsSource(dflash_dir) as df_src:
        model = qwen4_exp.build_model(
            base,
            components=("text", "vision", "mtp", "dflash2"),
            companions={"dflash2": df_src},
        )
        recipe = Recipe(model)
        RECIPES[recipe_name](model, recipe, {"base": base})
        report = convert(model, recipe, out_path, device="cpu", rows_per_chunk=32)

    assert report["formats"][NF4] == 2
    with Artifact(out_path) as artifact:
        def fmt_of(param: str) -> str:
            parts = binding_parts(artifact.directory.bindings[param], artifact.by_id, param)
            return artifact.object(parts[0][0]).format

        assert fmt_of("text/token_embedding") == "bf16"
        assert fmt_of("text/output_head") == FP8
        assert artifact.directory.bindings["mtp/output_head"] == artifact.directory.bindings["text/output_head"]
        assert artifact.directory.bindings["dflash2/output_head"] == artifact.directory.bindings["text/output_head"]
        assert fmt_of("text/layers/0/moe/experts/gate") == "nvfp4"
        assert fmt_of("text/layers/0/moe/shared/gate") == "bf16"
        if recipe_name == "qwen4_35b_a3b_pro6000_rco_quality":
            assert fmt_of("mtp/layers/0/moe/experts/gate") == FP8_BLOCK128
            assert fmt_of("mtp/layers/0/moe/shared/gate") == "bf16"
            assert fmt_of("text/layers/0/gdn/query") == Q8
            assert fmt_of("text/layers/0/gdn/output") == "bf16"
            assert fmt_of("text/layers/1/attention/query") == "bf16"
        else:
            assert fmt_of("mtp/layers/0/moe/experts/gate") == "nvfp4"
            assert fmt_of("text/layers/1/attention/index_query") == "bf16"


def test_qwen4_rco_all_four_moe_modes_end_to_end_cpu_convert(tmp_path):
    """Exercise all 4 RCO MoE modes (fp8_block128, nvfp4_a16, nvfp4_a4, q4_q6) and all
    dense mixer modes end-to-end on CPU through Artifact write + read-back."""
    config = _qwen4_moe_source_config(nested=True)
    cfg = config["text_config"]
    cfg["hidden_size"] = 128
    cfg["num_hidden_layers"] = 4
    cfg["layer_types"] = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    cfg["num_experts"] = 4
    cfg["moe_intermediate_size"] = 128
    cfg["shared_expert_intermediate_size"] = 128
    cfg["linear_num_value_heads"] = 4
    cfg["linear_value_head_dim"] = 32
    cfg["num_attention_heads"] = 4
    cfg["head_dim"] = 32
    cfg["ple_layer_ids"] = [2]  # maps to layer 1

    tensors = _official_tensors(cfg, nested=True, seed=71)
    source, _ = _checkpoint_compat(tmp_path / "src_all4", config, tensors)
    out_path = tmp_path / "all4.ninfer"

    modes = ("fp8_block128", "nvfp4_a16", "nvfp4_a4", "q4_q6")
    with SafetensorsSource(source) as base:
        model = qwen4_exp.build_model(base, components=("text", "mtp"))
        recipe = Recipe(model)
        _qwen4_35b_a3b_rco(
            model,
            recipe,
            {"base": base},
            mapping="test_all4_v1",
            moe_mode_for_layer=lambda l: modes[l],
            mtp_moe_mode="fp8_block128",
            qsa_qgkv_bf16_layers=frozenset({3}),
            qsa_out_bf16_layers=frozenset({3}),
            gdn_in_q8_layers=frozenset({0}),
            gdn_out_bf16_layers=frozenset({0}),
            gdn_out_q8_layers=frozenset({1}),
            mtp_bf16_dense=True,
        )
        convert(model, recipe, out_path, device="cpu", rows_per_chunk=32)

    with Artifact(out_path) as artifact:
        def fmt_of(param: str) -> str:
            parts = binding_parts(artifact.directory.bindings[param], artifact.by_id, param)
            return artifact.object(parts[0][0]).format

        assert fmt_of("text/layers/0/moe/experts/gate") == FP8_BLOCK128
        assert fmt_of("text/layers/0/moe/shared/gate") == "bf16"
        assert fmt_of("text/layers/1/moe/experts/gate") == "nvfp4"
        assert fmt_of("text/layers/1/moe/shared/gate") == "bf16"
        assert fmt_of("text/layers/2/moe/experts/gate") == "nvfp4"
        assert fmt_of("text/layers/2/moe/shared/gate") == "bf16"
        assert fmt_of("text/layers/3/moe/experts/gate") == Q4
        assert fmt_of("text/layers/3/moe/experts/down") == Q6
        assert fmt_of("text/layers/3/moe/shared/gate") == Q8
        assert fmt_of("text/layers/0/gdn/query") == Q8
        assert fmt_of("text/layers/0/gdn/output") == "bf16"
        assert fmt_of("text/layers/1/gdn/query") == FP8_FP32
        assert fmt_of("text/layers/1/gdn/output") == Q8
        assert fmt_of("text/layers/2/gdn/output") == FP8_FP32
        assert fmt_of("text/layers/3/attention/query") == "bf16"
        assert fmt_of("text/layers/3/attention/index_query") == "bf16"
        assert fmt_of("text/layers/3/attention/output") == "bf16"
