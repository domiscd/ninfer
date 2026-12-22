"""Qwen4 BF16 reference prep. This does not use the Qwen3.8 ``load_bf16`` path.

``--plan`` tokenizes the four in-repo streams that ``build_reference.py`` takes from
``ninfer-ppl-1m-v1`` (the ``00`` file of each domain, first 40,960 tokens, windows
of 4,096). It does not download the rest of ``kld-400k-v1`` and it does not load
weights.

``--load`` is refused while the checkpoint's recorded byte size exceeds free GPU
memory. The Qwen4-35B-A3B checkout is one BF16 file family for text, vision, and
MTP; a single 96 GiB GPU cannot hold it. This script will not call
``from_pretrained`` in that case.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

SEQUENCE_TOKENS = 4096
STREAM_TOKENS = 40960
STREAMS = (
    ("english_reference", "data/wikitext/00.txt", "wikitext"),
    ("english_long_form", "data/pg19/00.txt", "pg19"),
    ("chinese_reference", "data/zhwiki/00.txt", "zhwiki"),
    ("cpp_code", "data/ninfer/00.txt", "ninfer"),
)


def _windows(ids: list[int]) -> list[list[int]]:
    if len(ids) < STREAM_TOKENS:
        raise ValueError(f"stream has {len(ids)} tokens, fewer than {STREAM_TOKENS}")
    ids = ids[:STREAM_TOKENS]
    return [ids[start : start + SEQUENCE_TOKENS] for start in range(0, STREAM_TOKENS, SEQUENCE_TOKENS)]


def _tokenizer(model_dir: Path):
    package = types.ModuleType("qwen4ckpt")
    package.__path__ = [str(model_dir)]
    package.__package__ = "qwen4ckpt"
    sys.modules["qwen4ckpt"] = package
    spec = importlib.util.spec_from_file_location(
        "qwen4ckpt.tokenization_qwen4", model_dir / "tokenization_qwen4.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"no tokenizer module in {model_dir}")
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "qwen4ckpt"
    sys.modules["qwen4ckpt.tokenization_qwen4"] = module
    spec.loader.exec_module(module)
    return module.Qwen4Tokenizer.from_pretrained(model_dir, local_files_only=True)


def _checkpoint_bytes(model_dir: Path) -> int:
    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    size = index.get("metadata", {}).get("total_size")
    if isinstance(size, bool) or not isinstance(size, (int, float)) or size <= 0:
        raise RuntimeError("checkpoint index has no positive metadata.total_size")
    return int(size)


def _free_gpu_bytes() -> int | None:
    import subprocess

    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        return None
    return int(lines[0]) * 1024 * 1024


def placement(model_dir: Path) -> dict:
    """Describe a CPU PLE load. Does not allocate tensors or touch the GPU.

    The checkout stores one PLE table as 128 BF16 shards under
    ``model.language_model.layers.1``. ``Qwen4MoeForCausalLM`` expects
    ``model.layers.*`` and a single ``ngram_embedding.weight``. Vision and MTP
    keys belong to the conditional-generation checkpoint and are dropped.
    """
    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    shards = sorted(key for key in weight_map if ".ngram_embedding.shard_" in key)
    visual = [key for key in weight_map if key.startswith("model.visual.")]
    mtp = [key for key in weight_map if key.startswith("mtp.")]
    if not shards:
        raise RuntimeError("checkpoint has no PLE ngram shards")
    return {
        "class_name": "Qwen4MoeForCausalLM",
        "remap_prefix": {"model.language_model.": "model."},
        "drop_prefixes": ["model.visual.", "mtp."],
        "ple_module": "model.layers.1.ple.ple_embedding.ngram_embedding.weight",
        "ple_device": "cpu",
        "text_device": "cuda:0",
        "shard_count": len(shards),
        "visual_keys": len(visual),
        "mtp_keys": len(mtp),
        "checkpoint_bytes": int(index["metadata"]["total_size"]),
        "load": "held",
    }


def _assign(module, qualname: str, tensor) -> None:
    import torch

    obj = module
    parts = qualname.split(".")
    for part in parts[:-1]:
        obj = getattr(obj, part)
    name = parts[-1]
    if name in obj._parameters:
        obj._parameters[name] = torch.nn.Parameter(tensor, requires_grad=False)
        return
    if name in obj._buffers:
        obj._buffers[name] = tensor
        return
    raise KeyError(qualname)


def _materialize_rope(model) -> int:
    """Rebuild non-persistent RoPE buffers that a meta init leaves without data.

    ``inv_freq`` and ``original_inv_freq`` are not in the checkpoint. The text
    rope init reads ``rope_parameters`` and does not take a device argument, so
    the rebuild runs with CUDA as the default device.
    """
    import torch
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    fixed = 0
    for module in model.modules():
        inv = getattr(module, "_buffers", {}).get("inv_freq")
        if inv is None or inv.device.type != "meta":
            continue
        if not hasattr(module, "config") or not hasattr(module, "rope_type"):
            raise SystemExit(f"meta inv_freq on {type(module).__name__} has no rope init")
        rope_init_fn = module.compute_default_rope_parameters
        if module.rope_type != "default":
            rope_init_fn = ROPE_INIT_FUNCTIONS[module.rope_type]
        with torch.device("cuda"):
            inv_freq, attention_scaling = rope_init_fn(module.config)
        module.register_buffer("inv_freq", inv_freq, persistent=False)
        module.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)
        module.attention_scaling = attention_scaling
        fixed += 1
    return fixed


def load_text(model_dir: Path) -> None:
    """Load text weights onto one GPU and the PLE table onto CPU.

    Vision and MTP keys are skipped. The 128 PLE shards are concatenated, in
    shard order, into the one embedding the causal class owns. A two-token
    forward checks that the load is wired; it does not write a KLD reference.
    """
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, Qwen4MoeForCausalLM

    free = _free_gpu_bytes()
    needed = 72 * 1024**3
    if free is None or free < needed:
        free_text = "unknown" if free is None else str(free)
        raise SystemExit(f"refusing text load; free GPU bytes are {free_text}")

    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    shards = sorted(
        (key for key in weight_map if ".ngram_embedding.shard_" in key),
        key=lambda key: int(key.split("shard_")[1].split(".")[0]),
    )
    text = AutoConfig.from_pretrained(model_dir, local_files_only=True).text_config
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(text)

    by_file: dict[str, list[str]] = {}
    for key, filename in weight_map.items():
        by_file.setdefault(filename, []).append(key)

    def read_tensor(filename: str, key: str):
        with safe_open(model_dir / filename, framework="pt", device="cpu") as handle:
            return handle.get_tensor(key)

    first = read_tensor(weight_map[shards[0]], shards[0])
    rows = first.shape[0] * len(shards)
    table = torch.empty((rows, first.shape[1]), dtype=first.dtype)
    table[: first.shape[0]].copy_(first)
    cursor = first.shape[0]
    del first
    print("ple 0", flush=True)
    for key in shards[1:]:
        tensor = read_tensor(weight_map[key], key)
        if tensor.shape[1] != table.shape[1] or cursor + tensor.shape[0] > table.shape[0]:
            raise SystemExit(f"unexpected PLE shard shape {key} {tuple(tensor.shape)}")
        table[cursor : cursor + tensor.shape[0]].copy_(tensor)
        cursor += tensor.shape[0]
        del tensor
        print(f"ple {key.split('shard_')[1].split('.')[0]}", flush=True)
    if cursor != table.shape[0]:
        raise SystemExit(f"PLE table filled {cursor} rows of {table.shape[0]}")
    _assign(model, "model.layers.1.ple.ple_embedding.ngram_embedding.weight", table)
    del table

    loaded = 1
    for filename, keys in sorted(by_file.items()):
        with safe_open(model_dir / filename, framework="pt", device="cpu") as handle:
            for key in keys:
                if key.startswith("model.visual.") or key.startswith("mtp.") or ".ngram_embedding.shard_" in key:
                    continue
                qualname = "model." + key[len("model.language_model.") :] if key.startswith("model.language_model.") else key
                _assign(model, qualname, handle.get_tensor(key).to("cuda"))
                loaded += 1
        print(f"file {filename} loaded {loaded}", flush=True)

    meta = [name for name, tensor in model.state_dict().items() if tensor.device.type == "meta"]
    if meta:
        raise SystemExit(f"unloaded parameters: {meta[:8]}")
    rope = _materialize_rope(model)
    print(f"rope buffers {rope}", flush=True)
    leftover = [name for name, tensor in model.named_buffers() if tensor.device.type == "meta"]
    if leftover:
        raise SystemExit(f"meta buffers remain: {leftover[:8]}")
    model.eval()
    with torch.inference_mode():
        logits = model(torch.tensor([[1, 2]], device="cuda"), use_cache=False).logits
    print(f"LOAD_OK logits {tuple(logits.shape)} {logits.dtype} {logits.device}", flush=True)


def plan(model_dir: Path, corpus_root: Path) -> dict:
    tokenizer = _tokenizer(model_dir)
    sequences = []
    for domain, relative, label in STREAMS:
        text = (corpus_root / relative).read_text(encoding="utf-8")
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        windows = _windows(list(ids))
        for index, window in enumerate(windows):
            sequences.append({"id": f"{label}-{index:02d}", "domain": domain, "tokens": len(window)})
    return {
        "corpus_id": "qwen4-ppl-00-streams",
        "note": "four 00 streams only; not kld-400k-v1",
        "checkpoint_bytes": _checkpoint_bytes(model_dir),
        "sequences": len(sequences),
        "tokens": sum(item["tokens"] for item in sequences),
        "streams": [item["id"] for item in sequences],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--placement", action="store_true")
    parser.add_argument("--load", action="store_true")
    args = parser.parse_args(argv)
    selected = sum((args.plan, args.placement, args.load))
    if selected != 1:
        parser.error("pass exactly one of --plan, --placement, or --load")
    model_dir = args.model.resolve()
    if args.placement:
        print(json.dumps(placement(model_dir), indent=2))
        return
    if args.plan:
        if args.corpus_root is None:
            parser.error("--plan requires --corpus-root")
        print(json.dumps(plan(model_dir, args.corpus_root.resolve()), indent=2))
        return
    load_text(model_dir)


if __name__ == "__main__":
    main()
