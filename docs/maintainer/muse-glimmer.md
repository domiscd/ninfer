# Muse Glimmer 1.5 30B

NInfer implements `MuseGlimmerForConditionalGeneration` in
[the Muse Glimmer package](../../src/models/muse_glimmer). Use the public Engine for
generation and CausalScoring. The [converter](../weight-conversion.md#muse-glimmer-15-30b)
builds the v3 artifact from local official checkpoints. See
[measured behavior](../performance.md#muse-glimmer-15-30b) for qualification on each route.

## Serving

For the [published v3 file](https://huggingface.co/igorls/Muse-Glimmer-1.5-30B-NVFP4-NInfer),
replace `out/muse-full.ninfer` in the example with
`out/muse_glimmer_1_5_30b_nvfp4_dflash2.ninfer`.

This example starts one resident NVFP4 model with images, video and seven-token drafts.

```bash
build/apps/ninfer-serve out/muse-full.ninfer \
  --model-id muse-glimmer --host 127.0.0.1 --port 18015 \
  --max-context 4096 --max-concurrency 1 --prefill-chunk 256 \
  --context-capacity 1GiB --desktop-reserve 8GiB --memory-headroom 512MiB \
  --kv-dtype bf16 --swa-kv-dtype bf16 --cuda-graph \
  --vision --vision-memory-budget 256MiB \
  --spec dflash2 --draft-tokens 7 --proposal-head full
```

Omit `--vision` and its budget to unload the encoder at startup. Omit the speculative
flags for target-only generation. The [one-request CLI](../cli.md#muse-glimmer-15-30b)
uses the same artifact. Offline CausalScoring selects text alone with one lane.

The implementation uses a device-resident context pool. Leave `--host-cache-capacity`
at zero. Each retained history competes with active states, writer copies and pages.
The 39 fixed windows hold 78 MiB per state, plus 40 MiB when using the assistant. The
13 global layers require 13,312 bytes of KV per token before packing and metadata.
The config permits 1,048,576 positions. Actual concurrency, media and context length
depend on available memory and the selected pool. Short-history tests do not qualify
the full advertised length. No YaRN, compressed KV, optimized proposal head, lookup
drafts, external draft artifact or host context backing is implemented for this model.

## Weight representation

- Text has 6,656 hidden values, a 19,968-wide gated MLP and 52 dense layers. The
  converter packs Q/K/V and the attention gate together, and packs the MLP gate with
  the up projection. Fused projections must agree on encoding and global scales.
- The NVFP4 checkpoint uses multiplier scales. Each group of 16 E2M1 values has an
  E4M3 scale and one tensor-wide FP32 multiplier. A present calibrated input multiplier
  enables A4 on the target MLP. The quantizer divides by that multiplier and uses the
  rounded E4M3 block scale to form E2M1 codes. Other text projections, embedding
  lookups, the output head and the assistant retain BF16 activation inputs.
  This holds at every launch width. An FP8-activation route exists for the packed attention
  and attention output projections, but only above 128 columns, so a token's result would
  depend on where its prompt was cut and on what shared the launch. `NINFER_MUSE_W4A8=1`
  enables it for experiments. It is off by default.
- For narrow NVFP4 projections with BF16 input, groups of one, two or four warps
  share one staged activation tile, depending on the output row count and alignment.
  The 19,968-wide MLP down projection uses 32-row tiles on its short A4 path.
- MXFP8 Vision matrices have 32-value E4M3 groups. The stored `weight_scale_inv`
  bytes are E8M0 exponents. The encoder MLP first projection uses NVFP4. The patch
  embedding, adapter and final projection use BF16.
- The tokenizer has 202,048 IDs. Padded vocabulary rows up to 202,112 have zero
  values and stay outside the probability domain and the proposal shortlist.

## Decoder and state

A weightless RMSNorm scales the token embedding. Image and video vectors replace their
placeholder rows after a separate perception RMSNorm. Each block has centered RMSNorm
gains (one plus the learned weight) before and after both sublayers. The input epsilon
is `1e-5`, the post-sublayer epsilon is `1e-8`, and each residual addition follows
its post-normalization. The final RMSNorm uses a direct learned gain. The final logit
is `20 * tanh(output_multiplier * projection / 20)`. Sampling, verification, prompt and
token logprobs and causal scores all see these capped logits.

Three sliding layers precede each global layer. There are 32 query heads, two KV heads
and 128 coordinates per head. Q/K have weightless per-head normalization. Queries are
scaled by 3.87 before attention with the usual inverse square-root head factor.
Sliding layers apply half-rotation RoPE with theta 500,000 and attend to a causal
2,048-position window. Global layers use no positional rotation and retain the entire
prefix in 64-token pages. Both use NInfer's BF16 KV layout (BF16 keys, FP16 values).

A prefill reads the old ring and current chunk before publishing the final window,
including for chunks longer than a ring. Eight warps can reuse a double-buffered
KV tile across consecutive queries from one sequence. Blocks spanning different
sequences or unsuitable alignments use independent loads while retaining the same
16-key reduction order per query. Verification keeps tentative sliding records
until settlement. Only the accepted target prefix enters the next continuation.
The session retains paged and cyclic state with the same media-aware prefix identity.
Under pressure a paused owner can resume from a retained prefix or replay its ledger.

## DFlash2

The five-layer assistant consumes the residual after zero-based target blocks 1, 13,
25, 37 and 49. It projects their concatenation into a context shared by its five
sliding attention layers, each with eight KV heads. A proposal starts with the raw
shared embedding of the anchor and 1 to 15 mask tokens (ID 201818). It uses two-tap
dynamic grouped convolutions, group width 16, and the full target head followed by
a rank-256 selector over 16 candidates. Target verification owns publication and
conditioning. Adaptive draft length and static lengths share this path.

## Vision

The processor chooses a 28-pixel grid under the checkpoint's token budget. Images
use antialiased Lanczos resizing, RGB normalization and a duplicated temporal pair.
Video sampling uses 2 fps with even frame counts where possible, capped at 600 frames.
Each visual unit contains one pair of frames, 14 by 14 native patches and 1,176
values per patch. The chat template places timestamps before video feature spans.
Per-frame ceilings and the configured Vision workspace limit are separate.

The encoder adds the half-pixel interpolated learned positional table, normalizes
and runs 50 layers with 16 heads of width 96. It packs 32 by 32 patch windows, uses
one-based axial rotation, and follows the checkpoint schedule for window versus full
attention. A 2 by 2 spatial shuffle restores feature order. The GELU adapter and
projection produce 6,656 values per merged token. Prefix reuse can skip an encoded
unit only when a retained checkpoint covers it.

## Frontend

The embedded tokenizer, chat template and generation resources govern rendering.
The system date defaults to the current day. Pin `current_date` through template
kwargs and preserve tool order for reproducible prompts. The tokenizer applies the
begin-of-text token once. End-of-text (200001) and end-of-turn (200008) stop
generation. End-of-message (200007) keeps the turn open.

- A fresh prompt ends at `<|start|>assistant`. The assistant selects `to=self`
  for reasoning, `to=commentary` for commentary, `to=user` for its answer or a
  tool name for a call. ATEM attributes are escaped. String values retain whitespace,
  while JSON-valued parameters preserve numbers, booleans, arrays and objects.
- The four strengths are `low` (8), `medium` (32), `high` (256) and `xhigh` (512,
  default). These are template strengths. `thinking_budget_tokens` counts generated
  reasoning tokens. Budget closure injects the transition to a new recipient.
- With thinking disabled and no tools, NInfer renders strength zero, removes
  `self` from the recipient list and supplies ` to=user<|message|>`. With tools it
  uses the trained medium header and completes an empty `self` block in the prompt.
  This costs six prompt tokens beyond the medium header. The output grammar still
  excludes reasoning and can select an answer or a tool under the requested policy.
  Automatic tool choice remains probabilistic. If an action requires live data,
  require the corresponding call and check its result before acting on the answer.
  Application scores such as System One and rerank need model-specific calibration.
  System One `Box` uses the single-pass 1,000-candidate `0..999` readout (`1000` splits as
  `["100", "0"]` with inline Pass 1 resolution or at most one continuation read per edge when
  `"100"` has mass >= 0.01). On the 231-item public JevBench sweep, Muse Glimmer 1.5 NVFP4
  (BF16 KV) scored `100.0%` easy, `93.1%` standard, `82.9%` hard (`ECE 0.0952` at `T=1.0`,
  `0.0867` at `T=1.4`, lowest hard NLL `0.7102` at `T=2.0`).
- Prompts with caller instructions or tool definitions keep a structural cache
  boundary after the leading system block. Bare user prompts skip that split.
  A replay boundary is added when continuing a final assistant message.
- The official sampling preset requests temperature 1, top-p 0.95 and top-k 64.
  NInfer limits top-k to 20. Use temperature zero for greedy generation.
- For `POST /v1/hidden_states`, layer `-2` is the first decoder input, `0..51` are
  residuals, and `-1` is the final normalized state. All taps use the same width.
  [Serving](../serving.md) documents the binary output and block-level taps.
  A reasoning-feature readout selects the final normalized row just before the
  new assistant chooses a recipient.
