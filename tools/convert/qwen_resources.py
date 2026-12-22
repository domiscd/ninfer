"""Qwen text and processor resource binding."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from .resources import TEXT_RESOURCES, load_resources

VISION_RESOURCES = ("preprocessor_config.json", "video_preprocessor_config.json")


def _resolve_tokenizer_compat_overrides(
    model_dir: Path, overrides: Mapping[str, str | Path] | None
) -> dict[str, str | Path | bytes]:
    resolved: dict[str, str | Path | bytes] = dict(overrides or {})
    compat_dir = model_dir / "tokenizer-compat"
    if not compat_dir.is_dir():
        return resolved
    compat_tokenizer = compat_dir / "tokenizer.json"
    used_compat_tokenizer = False
    if (
        "tokenizer.json" not in resolved
        and not (model_dir / "tokenizer.json").is_file()
        and compat_tokenizer.is_file()
    ):
        resolved["tokenizer.json"] = compat_tokenizer
        used_compat_tokenizer = True
    compat_config = compat_dir / "tokenizer_config.json"
    if "tokenizer_config.json" not in resolved and compat_config.is_file():
        if used_compat_tokenizer or not (model_dir / "tokenizer_config.json").is_file():
            resolved["tokenizer_config.json"] = compat_config
    compat_template = compat_dir / "chat_template.jinja"
    if (
        "chat_template.jinja" not in resolved
        and not (model_dir / "chat_template.jinja").is_file()
        and compat_template.is_file()
    ):
        resolved["chat_template.jinja"] = compat_template
    return resolved


def load_qwen_resources(
    model_dir: Path,
    *,
    vocab_size: int,
    vision_config: Mapping[str, int] | None,
    overrides: Mapping[str, str | Path] | None,
):
    roles = {"text": TEXT_RESOURCES}
    if vision_config is not None:
        roles["vision"] = VISION_RESOURCES
    resolved_overrides = _resolve_tokenizer_compat_overrides(model_dir, overrides)
    if vision_config is not None:
        # Transformers also publishes a combined processor_config.json. Explicit
        # overrides and standalone resources have priority over its nested configs.
        combined = model_dir / "processor_config.json"
        processors = None
        for role, key in zip(VISION_RESOURCES, ("image_processor", "video_processor")):
            if role in resolved_overrides or (model_dir / role).is_file() or not combined.is_file():
                continue
            if processors is None:
                processors = json.loads(combined.read_bytes())
            if not isinstance(processors, dict) or not isinstance(processors.get(key), dict):
                raise ValueError(f"processor_config.json: expected {key} object")
            resolved_overrides[role] = json.dumps(
                processors[key], sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
    result = load_resources(
        model_dir, vocab_size=vocab_size, roles=roles, overrides=resolved_overrides
    )
    references, payloads, _, _ = result
    if vision_config is not None:
        for role, object_id in references["vision"].items():
            value = json.loads(payloads[object_id])
            for field, config_field in (
                ("patch_size", "patch_size"),
                ("temporal_patch_size", "temporal_patch_size"),
                ("merge_size", "spatial_merge_size"),
            ):
                if type(value.get(field)) is not int or value[field] != vision_config[config_field]:
                    raise ValueError(f"{role}: {field} differs from Vision config")
    return result
