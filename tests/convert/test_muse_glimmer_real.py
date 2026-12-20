"""Verify the complete Muse NVFP4 artifact against the original encoded tensors.

Only the v3 reader is shared with the converter. Decode physical scale addresses
directly and compare codes, block scales, FP32 multipliers and vocabulary padding.
"""

from __future__ import annotations

import json
import os
import struct
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts


@cache
def _header(path):
    with path.open("rb") as file:
        (size,) = struct.unpack("<Q", file.read(8))
        return 8 + size, json.loads(file.read(size))


def _source_prefix(name):
    if name == "text/token_embedding":
        return "model.language_model.embed_tokens"
    if name == "text/output_head":
        return "lm_head"
    if name == "dflash2/feature_projection":
        return "fc"
    model, _, layer, block, role = name.split("/")
    if model == "vision":
        part = (
            "mlp." + role
            if block == "mlp"
            else "attn." + ("proj" if role == "o" else role + "_proj")
        )
        return f"model.vision_tower.layers.{layer}.{part}"
    role = {
        "query": "q",
        "key": "k",
        "value": "v",
        "output": "o",
        "context_key": "k",
        "context_value": "v",
    }.get(role, role)
    sublayer = "self_attn" if block == "attention" else "mlp"
    prefix = "model.language_model." if model == "text" else ""
    return f"{prefix}layers.{layer}.{sublayer}.{role}_proj"


def _verify_rows(artifact, obj, start, stop, codes, scales):
    n, k = obj.shape
    fp4 = obj.format == "nvfp4_mul"
    width = k // 2 if fp4 else k
    stride = k // 16 if fp4 else k // 32
    row0, rows = start // k, (stop - start) // k
    assert start % k == stop % k == 0
    assert row0 % 128 == rows % 128 == 0
    real, remainder = divmod(codes.size, width)
    assert not remainder and scales.size == real * stride
    assert real == rows or (real, rows) == (202048, 202112)

    # Bindings may start partway through a fused matrix. Read whole M128 tiles.
    for first in range(0, rows, 2048):
        count = min(rows - first, 2048)
        used = max(0, min(real - first, count))
        raw = artifact.read_range(obj.offset + (row0 + first) * width, count * width)
        stored = np.frombuffer(raw, np.uint8)
        assert np.array_equal(
            codes[first * width : (first + used) * width], stored[: used * width]
        )
        assert not stored[used * width :].any()
        raw = artifact.read_range(
            obj.offset + n * width + (row0 + first) * stride, count * stride
        )
        stored = np.frombuffer(raw, np.uint8)
        if fp4:
            # K64 tiles are ordered by row mod 32, row quartile and group within K64.
            logical = np.empty((count, stride), dtype=np.uint8)
            g = np.arange(stride)
            for r in range(128):
                idx = (g // 4) * 512 + (r % 32) * 16 + (r // 32) * 4 + g % 4
                logical[r::128] = stored.reshape(count // 128, -1)[:, idx]
            stored = logical.ravel()
        assert np.array_equal(
            scales[first * stride : (first + used) * stride], stored[: used * stride]
        )
        assert not stored[used * stride :].any()


def test_muse_glimmer_encoded_sources():
    inputs = [
        os.environ.get(f"NINFER_TEST_MUSE_GLIMMER_{key}")
        for key in ("ARTIFACT", "NVFP4", "ASSISTANT")
    ]
    if not all(inputs):
        pytest.skip("set paths to the full Muse artifact, NVFP4 target and assistant")
    path, target, assistant = map(Path, inputs)
    store = {}
    for root in (target, assistant):
        index = json.loads((root / "model.safetensors.index.json").read_bytes())
        for name, shard in index["weight_map"].items():
            store[root, name] = root / shard

    def source(root, key):
        file = store[root, key]
        header, meta = _header(file)
        start, end = meta[key]["data_offsets"]
        return np.memmap(
            file, mode="r", dtype=np.uint8, offset=header + start, shape=(end - start,)
        )

    bound = set()
    calibrated = set()
    with Artifact(path) as artifact:
        uses = {u["parameter"]: u for u in artifact.directory.uses}
        for name, binding in artifact.directory.bindings.items():
            parts = binding_parts(binding, artifact.by_id)
            key, start, stop = parts[0]
            obj = artifact.object(key)
            if obj.format not in ("nvfp4_mul", "mxfp8"):
                continue
            assert len(parts) == 1
            root = assistant if name.startswith("dflash2/") else target
            prefix = _source_prefix(name)
            fp4 = obj.format == "nvfp4_mul"
            codes = source(root, prefix + ".weight")
            scales = source(
                root, prefix + (".weight_scale" if fp4 else ".weight_scale_inv")
            )
            if fp4:
                scalar = artifact.read_range(obj.offset + obj.bytes - 4, 4)
                assert scalar == bytes(source(root, prefix + ".weight_scale_2")), name
            _verify_rows(artifact, obj, start, stop, codes, scales)
            if (root, prefix + ".input_scale") in store:
                use = uses[name]
                assert use["activation_policy"] == "AllowA4"
                multiplier = use["auxiliaries"]["activation_input_multiplier"]["object"]
                assert artifact.read_object(multiplier) == bytes(
                    source(root, prefix + ".input_scale")
                )
                calibrated.add((root, prefix))
            elif name in uses:
                assert uses[name]["activation_policy"] == "A16Only"
            bound.add((root, prefix))

    assert bound == {
        (d, k.rsplit(".", 1)[0])
        for d, k in store
        if k.endswith((".weight_scale_2", ".weight_scale_inv"))
    }
    assert calibrated == {
        (d, k.rsplit(".", 1)[0]) for d, k in store if k.endswith(".input_scale")
    }
