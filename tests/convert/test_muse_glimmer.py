"""Muse Glimmer source contracts, independent of checkpoint access."""

import struct

import pytest
import torch
from safetensors.torch import save_file

from tools.convert.muse_glimmer import _pad_vocab, text_config
from tools.convert.sources.modelopt import ModelOptSource
from tools.convert.sources.safetensors import SafetensorsSource


def test_muse_text_layout_and_nope():
    text = dict(
        model_type="muse_glimmer_text",
        hidden_size=6656,
        num_hidden_layers=52,
        intermediate_size=19968,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        sliding_window=2048,
        hidden_activation="silu",
        attention_bias=False,
        tie_word_embeddings=False,
        vocab_size=202048,
        bos_token_id=200000,
        eos_token_id=200001,
        pad_token_id=200018,
        rope_parameters={"rope_type": "default", "rope_theta": 500000},
        layer_types=(["sliding_attention"] * 3 + ["full_attention"]) * 13,
        layer_rope_theta=[500000, 500000, 500000, 0] * 13,
        qk_scale_factor=1.0,
        rms_norm_eps=1e-6,
        post_norm_eps=1e-6,
        final_logit_softcapping=30.0,
        output_multiplier=0.196116,
        max_position_embeddings=1048576,
    )
    source = dict(
        architectures=["MuseGlimmerForConditionalGeneration"],
        model_type="muse_glimmer",
        text_config=text,
    )
    cfg = text_config(source)
    assert cfg["vocab_size"] == 202112 and cfg["unpadded_vocab_size"] == 202048
    assert cfg["max_position_embeddings"] == 1048576
    text["layer_rope_theta"][3] = 500000
    with pytest.raises(ValueError, match="NoPE"):
        text_config(source)


def test_nvfp4_multiplier_and_partial_last_tile(tmp_path):
    file = tmp_path / "model.safetensors"
    save_file(
        {
            "embed.weight": torch.full((64, 16), 0xD2, dtype=torch.uint8),
            "embed.weight_scale": torch.tensor(
                [[2, 4]] * 64, dtype=torch.float8_e4m3fn
            ),
            "embed.weight_scale_2": torch.tensor([0.125]),
            "embed.input_scale": torch.tensor(0.0625),
        },
        file,
    )
    with SafetensorsSource(file) as store:
        source = _pad_vocab(ModelOptSource(store).matrix("embed", (64, 32)), 128)
        words = source.read_encoded(63, 128)
        assert words.weight_scale == struct.pack("<f", 0.125)
        assert source.activation_scale() == struct.pack("<f", 0.0625)
        assert words.codes[0].tolist() == [0xD2] * 16
        assert words.scales[0].tolist() == [0x40, 0x48]
        assert not words.codes[1:].any() and not words.scales[1:].any()
        # Little-nibble first. E2M1 0x2=1 and 0xd=-3, times E4M3 [2,4] and 1/8.
        assert source.values(63 * 32, 64 * 32 + 1).tolist() == (
            [0.25, -0.75] * 8 + [0.5, -1.5] * 8 + [0]
        )
        assert not source.read_encoded(64, 128).codes.any()
        assert not source.values(64 * 32).any()
        with pytest.raises(ValueError, match="padding"):
            _pad_vocab(source, 256)


def test_mxfp8_inverse_named_plane_is_e8m0(tmp_path):
    file = tmp_path / "vision.safetensors"
    tensors = {
        "q.weight": torch.full((2, 64), 1.5, dtype=torch.float8_e4m3fn),
        "q.weight_scale_inv": torch.tensor([[126, 127], [128, 129]], dtype=torch.uint8),
    }
    save_file(tensors, file)
    with SafetensorsSource(file) as store:
        source = ModelOptSource(store).matrix("q", (2, 64))
        assert source.encoding() == "mxfp8"
        assert source.read_encoded(1, 2).scales.tolist() == [[128, 129]]
        assert source.values(31, 97).tolist() == [0.75] + [1.5] * 32 + [3.0] * 32 + [
            6.0
        ]
    tensors["q.weight_scale"] = tensors["q.weight_scale_inv"].clone()
    save_file(tensors, file)
    with SafetensorsSource(file) as store, pytest.raises(ValueError, match="ambiguous"):
        ModelOptSource(store).matrix("q", (2, 64))


@pytest.mark.parametrize(
    "field,value",
    [
        ("weight_scale_2", [1.0, 1.0]),
        ("input_scale", [1.0]),
        ("weight_scale_2", [float("inf")]),
        ("weight_scale_2", [0.0]),
    ],
)
def test_invalid_modelopt_scalar(tmp_path, field, value):
    file = tmp_path / "invalid.safetensors"
    save_file({"m." + field: torch.tensor(value)}, file)
    with (
        SafetensorsSource(file) as store,
        pytest.raises(ValueError, match="multiplier"),
    ):
        ModelOptSource(store).scalar("m." + field)
