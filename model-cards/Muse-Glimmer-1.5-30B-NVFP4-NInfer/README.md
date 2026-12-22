---
license: apache-2.0
library_name: ninfer
pipeline_tag: image-text-to-text
inference: false
base_model:
- meta-models/Muse-Glimmer-1.5-30B-NVFP4
- meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant
tags:
- ninfer
- muse_glimmer
- nvfp4
- mxfp8
- dflash2
- speculative-decoding
- blackwell
- multimodal
- conversational
---

# Muse Glimmer 1.5 30B NVFP4 for NInfer

This community conversion packages Meta Superintelligence Labs' Muse Glimmer 1.5 30B
for local inference on NVIDIA Blackwell. One NInfer v3 file contains the text model,
image and video encoder, tokenizer, chat template, generation settings and the matching
DFlash2 assistant. Text generation can run with or without Vision and speculation.

**Compatible runtime.** This file requires NInfer's C++/CUDA engine with native
`MuseGlimmerForConditionalGeneration` support. Use the
[tested source revision](https://github.com/igorls/ninfer/tree/22e8bb9cbd7fbe018413dc3cb080b3d08c0aa3e9)
from [igorls/ninfer PR #105](https://github.com/igorls/ninfer/pull/105).
See the [build instructions](https://github.com/igorls/ninfer/blob/22e8bb9cbd7fbe018413dc3cb080b3d08c0aa3e9/docs/maintainer/build-system.md)
and [Muse runtime guide](https://github.com/igorls/ninfer/blob/22e8bb9cbd7fbe018413dc3cb080b3d08c0aa3e9/docs/maintainer/muse-glimmer.md).
Binaries built from the earlier `58b5d9993` base lack this model.

## Download

```bash
hf download igorls/Muse-Glimmer-1.5-30B-NVFP4-NInfer \
  muse_glimmer_1_5_30b_nvfp4_dflash2.ninfer --local-dir out
```

| Property | Value |
| --- | --- |
| File size | 19,300,512,256 bytes (17.98 GiB) |
| SHA-256 | `3c6b1ee1b2bdb14cddc998946e7be0ca79f0e5b34433ffe9e56d46fa60fcb184` |
| Artifact ID | `cf2bb2bdc46c4de09fd97b7f03401011` |
| Format | NInfer v3, one file |
| Runtime dependencies | Compatible NInfer build, CUDA and a supported GPU |

The accompanying `.conversion.json` describes the stored objects. Its paths are
normalized to public model names and pinned sources. `SHA256SUMS` covers the
artifact, conversion report, license and usage policy. Only the `.ninfer` file
is required by the engine.

## Run locally

From a compatible NInfer build, start a loopback server with one active request,
a 4,096-token limit and a seven-token draft window.

```bash
build/apps/ninfer-serve out/muse_glimmer_1_5_30b_nvfp4_dflash2.ninfer \
  --model-id muse-glimmer --host 127.0.0.1 --port 18015 \
  --max-context 4096 --max-concurrency 1 --prefill-chunk 256 \
  --context-capacity 1GiB --desktop-reserve 8GiB --memory-headroom 512MiB \
  --kv-dtype bf16 --swa-kv-dtype bf16 --cuda-graph \
  --vision --vision-memory-budget 256MiB \
  --spec dflash2 --draft-tokens 7 --proposal-head full
```

On Windows, use `ninfer-serve.exe` and pass the same arguments. To reduce memory
use, omit the Vision flags for text-only input or omit the speculation flags for
target-only decoding. Keep both global and sliding KV in BF16, host context capacity
at zero, and the full proposal head when drafting.

```bash
curl http://127.0.0.1:18015/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer","messages":[{"role":"user","content":"Suggest three ways to organize a small workshop."}],"reasoning_effort":"medium","max_tokens":2048}'
```

The chat template supports `low`, `medium`, `high` and `xhigh` reasoning. Its
default `xhigh` can spend the entire output budget on reasoning. Start with
`medium` for interactive tasks. For direct responses use `"enable_thinking":false`
and omit the effort field. NInfer caps sampling top-k at 20, below the checkpoint
preset of 64. Check the finish reason and validate generated tool arguments.

## Provenance and changes

| Component | Source and immutable revision |
| --- | --- |
| Text, Vision and frontend | [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/tree/10be8b0abc62ea899ac715f7d9ad29517b203604) |
| DFlash2 assistant | [meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/tree/29586efd3008f8df8f0c6fd573ec283e3cd85e43) |

The `muse_glimmer_1_5_30b` converter recipe combines `text,vision,dflash2`. It
packs the trained quantized values and scales into NInfer layouts, fuses compatible
projections and adds 64 zero rows for vocabulary alignment. Sampling covers the
original 202,048 IDs. The target MLP uses calibrated NVFP4 activations. Vision
includes MXFP8, NVFP4 and BF16 matrices. No fine-tuning or recalibration was done.

## Validation and limitations

The conversion check matched the original codes, block scales and multipliers for
754 quantized matrices and 156 calibrated activation inputs. Tests on a 96 GB
RTX PRO 6000 Blackwell workstation running Windows with CUDA 13.3 covered generation,
scoring, tool use, structured output, images, video and speculative decoding.
The example configuration reported 17.9 GiB of weights and 1.27 GiB of runtime
storage, excluding other applications, driver overhead and startup headroom.

On a four-record compatibility check with 3,993 next-token predictions, the
NVFP4 engine agreed with an independent [BF16 reference](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa)
on 87.25% of top choices. Mean KL over the reference top 32 tokens plus a residual
bin was 0.07271 nats. The tool-template record was harder at 0.24716 nats.
The BF16 and NVFP4 models have different trained weights. These figures describe
distribution agreement on a small technical sample. They do not measure task accuracy.

Large images showed some low-similarity feature rows relative to the independently
decoded Vision reference. Check OCR, video answers and decisions before acting on
them. A 66,232-token retrieval prompt was exercised. The model configuration allows
1,048,576 positions, but usable context depends on the KV pool and concurrent requests.
The full context limit and RTX 5090 behavior have not been qualified here.

## License and intended use

The original checkpoints are by Meta Superintelligence Labs. This is an independent
format conversion by igorls. The source [Apache 2.0 license](https://huggingface.co/igorls/Muse-Glimmer-1.5-30B-NVFP4-NInfer/blob/main/LICENSE)
and [Muse Glimmer Usage Policy](https://huggingface.co/igorls/Muse-Glimmer-1.5-30B-NVFP4-NInfer/blob/main/USAGE_POLICY.md)
are included. Consult the [publisher's model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
for intended use, safety guidance and limitations.
