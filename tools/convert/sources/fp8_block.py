"""Import published E4M3FN matrices with BF16 or FP32 128-by-128 block multipliers."""

from __future__ import annotations

import torch

from .logical import EncodedRows, LogicalSource
from .safetensors import SafetensorsSource


def fp8_block_source(
    store: SafetensorsSource,
    prefix: str,
    shape: tuple[int, int],
    *,
    format: str = "fp8_e4m3fn_block128x128_bf16",
) -> LogicalSource:
    if format not in (
        "fp8_e4m3fn_block128x128_bf16",
        "fp8_e4m3fn_block128x128_fp32",
    ):
        raise ValueError(f"unsupported FP8 block format {format!r}")
    n, k = shape
    if n % 128 or k % 128:
        raise ValueError("FP8 block import requires N and K divisible by 128")
    weight_info = store.describe(prefix + ".weight")
    if weight_info.shape != shape or weight_info.dtype != "F8_E4M3":
        raise ValueError(f"{prefix}.weight: unexpected encoded geometry/type")
    scale_info = store.describe(prefix + ".weight_scale_inv")
    allowed_scale_dtypes = ("BF16", "F32") if format == "fp8_e4m3fn_block128x128_bf16" else ("F32",)
    if scale_info.shape != (n // 128, k // 128) or scale_info.dtype not in allowed_scale_dtypes:
        raise ValueError(f"{prefix}.weight_scale_inv: unexpected encoded geometry/type")

    def encoded(first: int, last: int) -> EncodedRows:
        if not 0 <= first < last <= n or first % 128 or last % 128:
            raise ValueError("FP8 encoded reads require complete 128-row blocks")
        codes = store.read_flat(prefix + ".weight", first * k, last * k)
        scales = store.read_flat(
            prefix + ".weight_scale_inv",
            first // 128 * (k // 128),
            last // 128 * (k // 128),
        )
        if format == "fp8_e4m3fn_block128x128_bf16" and scales.dtype != torch.bfloat16:
            scales = scales.to(torch.bfloat16)
        return EncodedRows(
            format,
            codes.view(torch.uint8).reshape(last - first, k),
            scales.reshape((last - first) // 128, k // 128),
        )

    def values(begin: int, end: int) -> torch.Tensor:
        if begin == end:
            return torch.empty(0, dtype=torch.float32)
        first = begin // (128 * k) * 128
        last = (end + 128 * k - 1) // (128 * k) * 128
        words = encoded(first, last)
        scales = (
            words.scales.float().repeat_interleave(128, 0).repeat_interleave(128, 1)
        )
        decoded = words.codes.view(torch.float8_e4m3fn).float() * scales
        return decoded.reshape(-1)[begin - first * k : end - first * k]

    return LogicalSource(
        shape,
        f"{store.path}:{prefix} (block FP8)",
        values,
        encoded,
        encoded_format=format,
    )
