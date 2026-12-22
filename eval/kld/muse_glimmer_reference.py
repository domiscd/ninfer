"""Make an independent top-32 reference from local BF16 or NVFP4 Muse Glimmer 1.5 weights.

For qualification only. Stream one Transformers decoder layer at a time so the reference
also fits a Blackwell desktop alongside other services. Input is JSONL with id, domain and
tokens. All records are processed together, so use a focused corpus that fits the device.
"""

import argparse
import json
from pathlib import Path
import struct

import torch
import transformers
from safetensors import safe_open
from transformers.models.muse_glimmer import modeling_muse_glimmer as mg


class Nvfp4Projection(torch.nn.Module):
    """Evaluate stored E2M1 weights with FP32 accumulation and an optional A4 input."""

    def __init__(self, weight, multiplier, input_scale, lut):
        super().__init__()
        self.weight = weight
        self.input_scale = input_scale
        self.alpha = multiplier if input_scale is None else multiplier * input_scale
        self.lut = lut

    def forward(self, x):
        if self.input_scale is not None:
            # Divide by the calibrated multiplier before deriving each local scale.
            # Midpoint ties round towards the code with an even low bit.
            groups = x.float().reshape(-1, 16) / self.input_scale
            scale = (groups.abs().amax(-1, keepdim=True) / 6.0).clamp(max=448)
            scale = scale.to(torch.float8_e4m3fn).float()
            a = (groups / torch.where(scale == 0, 1.0, scale)).abs()
            codes = (
                (a > 0.25).byte()
                + (a >= 0.75)
                + (a > 1.25)
                + (a >= 1.75)
                + (a > 2.5)
                + (a >= 3.5)
                + (a > 5.0)
            )
            x = (
                (self.lut[codes.long()] * groups.sign() * scale)
                .view(x.shape)
                .bfloat16()
            )
        dots = torch.mm(x.flatten(0, -2), self.weight.t(), out_dtype=torch.float32)
        return (dots * self.alpha).bfloat16().view(*x.shape[:-1], len(self.weight))


class Source:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.index = json.loads((model / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.quantized = "lm_head.weight_scale_2" in self.index
        self.lut = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
            device=device,
        )

    def read(self, key):
        with safe_open(
            self.model / self.index[key], framework="pt", device="cpu"
        ) as source:
            return source.get_tensor(key).to(self.device)

    def bf16(self, key):
        value = self.read(key)
        if value.dtype != torch.bfloat16:
            raise ValueError(f"{key} is not BF16")
        return value

    def decode(self, key):
        packed = self.read(key)
        scale = self.read(key + "_scale")
        if packed.dtype != torch.uint8 or scale.dtype != torch.float8_e4m3fn:
            raise ValueError(f"{key} has invalid NVFP4 storage")
        # Limit transient index memory on the large vocabulary matrices. Only the
        # block-scaled values are cast here. The global factor follows the dot.
        pieces = []
        for codes, blocks in zip(packed.split(2048), scale.split(2048), strict=True):
            idx = torch.stack((codes & 15, codes >> 4), dim=-1).view(len(codes), -1, 16)
            pieces.append(
                (self.lut[idx.long()] * blocks.float()[:, :, None])
                .bfloat16()
                .flatten(1)
            )
        return torch.cat(pieces), self.read(key + "_scale_2").float()

    def projection(self, name):
        weight, multiplier = self.decode(name + ".weight")
        key = name + ".input_scale"
        scale = self.read(key).float() if key in self.index else None
        if (scale is not None) != (".mlp." in name):
            raise ValueError(f"Unexpected activation calibration for {name}")
        return Nvfp4Projection(weight, multiplier, scale, self.lut)

    def load(self, module, prefix):
        if self.quantized:
            for name, layer in list(module.named_modules()):
                if isinstance(layer, torch.nn.Linear):
                    module.set_submodule(name, self.projection(prefix + name))
        state = {k: self.bf16(prefix + k) for k in module.state_dict()}
        module.load_state_dict(state, assign=True)
        return module.eval()

    def embeddings(self, key, sequences):
        if self.quantized:
            rows, scale = self.decode(key)
            return [(rows[ids[:, :-1]].float() * scale).bfloat16() for ids in sequences]
        rows = self.bf16(key)
        return [rows[ids[:, :-1]] for ids in sequences]


@torch.inference_mode()
def build(model: Path, records: list[dict], output: Path, math_sdpa=False):
    config = mg.MuseGlimmerTextConfig(
        **json.loads((model / "config.json").read_text())["text_config"]
    )
    config._attn_implementation = "sdpa"
    device = torch.device("cuda:0")
    top_k = 32
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if math_sdpa:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    source = Source(model, device)
    precision = "nvfp4" if source.quantized else "bf16"

    sequences = [
        torch.tensor([r["tokens"]], device=device, dtype=torch.long) for r in records
    ]
    if not sequences or any(
        ids.numel() < 2 or ids.numel() > config.max_position_embeddings
        for ids in sequences
    ):
        raise ValueError(
            "Expected nonempty sequences within the configured position limit"
        )
    prefix = "model.language_model."
    normalize = mg.MuseGlimmerRMSNorm(eps=config.rms_norm_eps, with_scale=False)
    hidden = [
        normalize(row)
        for row in source.embeddings(prefix + "embed_tokens.weight", sequences)
    ]
    rotary = mg.MuseGlimmerTextRotaryEmbedding(config).to(device)
    positions = [torch.arange(h.size(1), device=device).unsqueeze(0) for h in hidden]
    rope = [rotary(h, p) for h, p in zip(hidden, positions)]
    masks = []
    for pos in positions:
        diff = pos[:, :, None] - pos[:, None, :]
        masks.append(((diff >= 0) & (diff < config.sliding_window)).unsqueeze(1))
    for i in range(config.num_hidden_layers):
        with torch.device("meta"):
            layer = mg.MuseGlimmerTextDecoderLayer(config, i)
        layer = source.load(layer, f"{prefix}layers.{i}.")
        local = config.layer_types[i] == "sliding_attention"
        for j, h in enumerate(hidden):
            hidden[j] = layer(
                h,
                position_embeddings=rope[j] if local else None,
                attention_mask=masks[j] if local else None,
                position_ids=positions[j],
                is_causal=not local,
            )
        del layer
        if (i + 1) % 4 == 0:
            torch.cuda.synchronize()
            print(f"layer {i + 1}/{config.num_hidden_layers}", flush=True)
    norm = source.load(
        mg.MuseGlimmerRMSNorm(config.hidden_size, eps=config.rms_norm_eps),
        prefix + "norm.",
    )
    if source.quantized:
        head = source.projection("lm_head")
    else:
        weights = source.bf16("lm_head.weight")

        def head(chunk):
            return torch.nn.functional.linear(chunk, weights)

    header = json.dumps(
        {
            "format": "ninfer-kld-reference-v1",
            "corpus_id": f"muse-glimmer-{precision}-{output.stem}",
            "model": {
                "name": model.name,
                "transformers": transformers.__version__,
                "torch": torch.__version__,
                "attn": "sdpa-math" if math_sdpa else "sdpa",
                "weights": precision,
            },
            "top_k": top_k,
            "sequences": [
                {"id": r["id"], "domain": r["domain"], "tokens": len(r["tokens"])}
                for r in records
            ],
        }
    ).encode()
    with output.open("wb") as file:
        file.write(b"NINFKLD1" + struct.pack("<Q", len(header)) + header)
        for ids, h in zip(sequences, hidden):
            ids[0].int().cpu().numpy().tofile(file)
            top_ids, top_lp, target_lp = [], [], []
            for start, chunk in enumerate(norm(h[0]).split(256)):
                cap = config.final_logit_softcapping
                logits = head(chunk)
                logits = torch.tanh((logits * config.output_multiplier) / cap) * cap
                logp = logits.float().log_softmax(-1)
                lp, idx = logp.topk(top_k, dim=-1)
                target = ids[0, 1 + start * 256 : 1 + start * 256 + len(chunk)]
                top_ids.append(idx.int().cpu())
                top_lp.append(lp.cpu())
                target_lp.append(logp.gather(1, target[:, None]).cpu())
            for part in (top_ids, top_lp, target_lp):
                torch.cat(part).numpy().tofile(file)
    print(f"wrote {output}, peak GPU bytes {torch.cuda.max_memory_allocated()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--math-sdpa",
        action="store_true",
        help="Force the PyTorch math attention backend for a sensitivity comparison",
    )
    args = parser.parse_args()
    build(
        args.model,
        [
            json.loads(row)
            for row in args.input.read_text(encoding="utf-8").splitlines()
        ],
        args.output,
        args.math_sdpa,
    )
