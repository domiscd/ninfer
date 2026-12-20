# Muse Glimmer 1.5 30B qualification

Measured 2026-12-19 from local changes on `58b5d9993`. The Windows toolchain
used driver 621.14 and MSVC 14.52 with 14.44 headers. These are focused
compatibility checks with a fixed-token pilot. The workload differs from the
[standard serving campaign](methodology.md).

These are initial [native model](../maintainer/muse-glimmer.md) measurements on a
shared Windows workstation with one 96 GB RTX PRO 6000 Blackwell, CUDA 13.3.33,
MSVC 19.52, a Release build and BF16 KV. They cover local generation and offline
scoring. RTX 5090, Linux, million-token prompts, and benchmark accuracy from the
model card remain unqualified.

## Conversion and arithmetic

The [official recipe](../weight-conversion.md#muse-glimmer-15-30b) produced the following
v3 artifacts. Times are single CPU conversions with three threads and include output
writing. Sizes include the frontend and sum all numbered parts.

| Checkpoint and components | Source revision | Bytes | Seconds |
| --- | --- | ---: | ---: |
| NVFP4 text | `10be8b0abc62` | 15,699,306,500 | 935 |
| NVFP4 text, Vision, DFlash2 | same target and assistant `29586efd3008` | 19,300,512,256 | 937 |
| BF16 text | `4bc2b4050e6e` | 55,739,652,864 | 2,855 |

The [real-source check](../../tests/README.md#muse-glimmer-15) compared all packed
codes, recovered block scales, tensor multipliers and padding for 754 quantized
matrices and 156 calibrated inputs against the original safetensors. All matched.
Numerical Op tests used independent FP64 arithmetic on represented inputs. Sampled
output rows at full K across the new projection shapes had maximum relative L2
0.002341. Eight attention cases, including a 2,057-token chunk after 2,055 tokens,
partial verification and 8,191 tokens of paged history, had maximum relative L2
0.001627 and maximum absolute error 0.00390625. An initial test read V as BF16.
The corrected oracle reads the public layout's FP16 values.

## Text agreement

The [independent BF16 reference](../perplexity.md#muse-glimmer-reference) used
Transformers 5.19 and PyTorch 2.11 with SDPA, explicit causal window masks and the
checkpoint's final softcap. `ninfer-perplexity` scored identical IDs with context 4,096,
a 512-token prefill and a 1 GiB pool. Each row below uses 3,993 next-token positions,
weighted equally, across four records. KL is in nats from the reference to the
evaluated model over the reference top 32 plus the residual bin. The screening
limits were mean KL at most 0.03 and top-1 agreement at least 90% for BF16, and
0.20 and 70% for NVFP4. These are aggregate bring-up criteria.

| Artifact | Mean KL | Median | p99 | Maximum | Top-1 | Mean NLL change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 0.002286 | 0.000625 | 0.007159 | 2.3228 | 95.82% | +0.000449 |
| NVFP4 | 0.072708 | 0.022573 | 0.914692 | 11.2411 | 87.25% | +0.026494 |

| Record | Positions | BF16 mean KL | BF16 top-1 | NVFP4 mean KL | NVFP4 top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Engine source | 384 | 0.000386 | 98.18% | 0.016929 | 96.61% |
| README | 512 | 0.000746 | 97.27% | 0.034366 | 90.43% |
| Architecture guide | 2,304 | 0.000983 | 94.88% | 0.030483 | 87.37% |
| Chat template and tools | 793 | 0.007990 | 96.47% | 0.247156 | 80.33% |

Both passed overall. The tool record alone exceeds the NVFP4 mean limit. Repeated
example markup accounted for both maxima. The long record showed no corresponding
jump at the sliding boundary. The NVFP4 package has separate trained weights.
An earlier implementation varied reduction order with input width. Fixing it
changed NVFP4 mean KL from 0.072717 to 0.072708 and reduced top-1 agreement from
87.33% to 87.25%. The resulting 512- and 3,072-token prefill runs produced identical
per-position dumps. Between the initial and final BF16 runs, mean KL rose from
0.002205 to 0.002286 and maximum KL from 2.0307 to 2.3228. Top-1 increased from
95.74% to 95.82% and p99 fell from 0.007262 to 0.007159. The changes were
confined to documentation and the tool record. The worst positions in the latter
were 437 for BF16 and 423 for NVFP4 (zero-based).

A second reference used the NVFP4 source with independent E2M1 decoding,
E4M3 activation scale rounding, FP32 dot accumulation and PyTorch SDPA. Against
that reference NInfer reached mean KL 0.040397, p99 0.50018, maximum 4.77969
and 89.96% top-1. Keeping the same reference model and changing only its SDPA
backend to PyTorch math gave mean KL 0.039368, maximum 5.68427 and 90.23%
top-1 versus the first SDPA backend. Tool-history mean KL was 0.1205 and
0.1165 respectively. This sensitivity limits attribution of differences.

On the same 794-token tool prompt, the HTTP hidden-state route matched all
official template IDs. Embedding values matched the NVFP4 reference exactly.
Providing the native input at each of the 52 blocks gave worst relative L2
of 0.002207 at the attention output and 0.000186 at the MLP output when
compared separately. The largest whole-block error on a shared input was
0.01938. Over the entire cascade, the final normalized matrix had relative
L2 0.36968. Individual A4 rounding decisions can amplify small changes. The
test measures distribution agreement and does not certify interchangeable
hidden features.

## Media and state

Six lossless inputs covered aligned, padded and upscaled fixtures, a natural scene,
a 970 by 486 two-color image crossing local windows, and a chart. Native normalized
pixels matched the independent PIL inputs exactly in BF16. The comparison below
uses the decoder's injected media rows against Transformers with independently
decoded original FP4/FP8 weights, FP32 rotary frequencies and the final perception
normalization. An early reference omitted the normalization and rounded rotary
frequencies. Those results were invalid.

| Image | Rows | Mean cosine | Minimum cosine | Relative L2 | Rows below 0.9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aligned | 16 | 0.99670 | 0.98297 | 0.08128 | 0 |
| Padded | 6 | 0.99390 | 0.97572 | 0.11045 | 0 |
| Upscaled | 1 | 0.99975 | 0.99975 | 0.02230 | 0 |
| Natural scene | 486 | 0.98010 | 0.27133 | 0.19949 | 27 |
| Two colors | 578 | 0.96884 | 0.48978 | 0.24965 | 46 |
| Chart | 486 | 0.98427 | 0.48541 | 0.17735 | 21 |

There is accumulated drift, especially on larger images. In an instrumented
comparison before the last projection scheduling changes, feeding the same native
input to each reference block separately gave worst relative L2 0.003233 over 300
block outputs and 0.001029 for the projection. Reference bias rounding alone also
moved the final features. The new schedules raised the padded mean from 0.99310
but lowered its minimum from 0.98047. The upscaled mean rose from 0.99470. Other
cases were unchanged. The model described color order and chart shapes correctly
and distinguished forward and reversed two-color clips. The longer chart response
hit its output cap. These checks do not establish general OCR or video accuracy.

With graphs, DFlash2 and one lane, the full model reported 17.9 GiB of weights
and 1.27 GiB of runtime memory with a 1 GiB pool and a 256 MiB Vision budget.
Repeated video saved encoder work with a 1.5 GiB pool. With 768 MiB, a shorter
retained prefix forced re-encoding. Two independent histories under pressure
forced two preemptions in each mode. The 400 MiB target-only run replayed 20,616
tokens and the 600 MiB DFlash2 run replayed 29,696, retaining requested output
and prompt readout counts. A 352 MiB pool failed the target startup minimum.

One 66,232-token request at context 73,728, prefill 1,024, 2 GiB pool and
seven-token drafts retrieved all three planted words in order. Its prefill
took 25.006 s (2,649 tokens/s). In a separate eight-lane test with 15 drafts and
a 2,304 MiB pool, ten rounds filled all eight lanes. All 960 output IDs and
log probabilities matched solo runs. One request needed 406 proposals batched
and 409 solo for the same 91 accepted tokens. The [real Engine checks](../../tests/README.md#muse-glimmer-15)
also compared solo and paired requests, eager and graph execution, and prefill
widths 256 and 3,072 within target-only and fixed 1-, 7- and 15-token draft modes.

## Single-request decode

Compared target-only (A) and fixed seven-token DFlash2 with the full proposal
head (B) via non-streaming `POST /v1/chat/completions`. Both used the full
NVFP4 artifact, Vision off, one lane, graphs on, context 4,096, prefill 256,
a 1 GiB context pool, an 8 GiB desktop reserve and no prefix reuse. The engine
reported weights/runtime of 14.6/1.05 GiB for A and 16.3/1.07 GiB for B.
Other GPU work and a below-normal-priority build were active.

Order was A, B, B, A with a fresh process and a separate warmup prompt per run.
Every run used four prompts in forward then reverse order, temperature zero,
seed 192, thinking disabled and a fixed system date. Each request hit the
160-token cap, with zero cached tokens. The table gives the median and full
range across four requests per cell. Decode rate is 159 divided by server
decode seconds. Wall time includes request and response handling. Prompt time
is the server's `prompt_ms`, separate from decode. Acceptance is per request
and was constant across repetitions.

| Task (prompt tokens) | A decode tok/s | B decode tok/s | B accepted/proposed | A / B wall s |
| --- | ---: | ---: | ---: | ---: |
| Count to 60 (173) | 70.96 [70.72, 71.91] | 449.25 [445.89, 450.63] | 139/139 | 2.28 [2.28, 2.28] / 0.41 [0.39, 0.41] |
| Python BFS and DFS (183) | 70.47 [65.75, 71.91] | 228.06 [225.99, 230.28] | 120/267 | 2.30 [2.25, 2.47] / 0.77 [0.75, 0.77] |
| Fox story (187) | 71.44 [71.01, 72.03] | 108.76 [105.44, 110.08] | 77/564 | 2.27 [2.25, 2.31] / 1.51 [1.49, 1.56] |
| Apple-growing guide after padding (2,453) | 68.62 [68.21, 68.76] | 147.02 [145.11, 147.94] | 99/408 | 2.83 [2.81, 2.84] / 1.60 [1.59, 1.66] |

| Task | A prompt ms | B prompt ms |
| --- | ---: | ---: |
| Count | 39.19 [38.63, 40.00] | 40.80 [39.64, 44.40] |
| Python | 39.02 [38.14, 39.28] | 41.10 [39.94, 43.37] |
| Story | 39.65 [39.31, 40.41] | 41.48 [39.98, 47.10] |
| Guide | 503.88 [496.01, 508.29] | 513.53 [502.06, 551.38] |

Means and sample standard deviations for the same four requests per cell follow.
The ratio divides the two mean decode rates using the unrounded values.

| Task | A / B decode tok/s | B/A | A / B prompt ms | A / B wall s |
| --- | ---: | ---: | ---: | ---: |
| Count | 71.1 +/- 0.5 / 448.8 +/- 2.1 | 6.31x | 39.3 +/- 0.7 / 41.4 +/- 2.1 | 2.28 +/- 0.00 / 0.40 +/- 0.01 |
| Python | 69.7 +/- 2.7 / 228.1 +/- 2.0 | 3.27x | 38.9 +/- 0.5 / 41.4 +/- 1.5 | 2.33 +/- 0.10 / 0.76 +/- 0.01 |
| Story | 71.5 +/- 0.5 / 108.3 +/- 2.0 | 1.51x | 39.8 +/- 0.5 / 42.5 +/- 3.1 | 2.28 +/- 0.03 / 1.52 +/- 0.03 |
| Guide | 68.6 +/- 0.3 / 146.8 +/- 1.3 | 2.14x | 503.0 +/- 6.2 / 520.1 +/- 21.6 | 2.83 +/- 0.01 / 1.61 +/- 0.03 |

All 32 timed requests completed without transport or execution failures.
They generated 5,120 tokens, of which 5,088 followed prefill. No output was
discarded. The cap cut the list at 54, the code during BFS, the story mid-sentence
and the guide in step four. These are timing samples, with no claim of task
completion. There were no obvious repetition loops.

DFlash2 improved decode and total time on these capped workloads. It added
1.61 to 9.65 ms of median prompt time. Counting was unusually predictable.
The story accepted only 13.7% of proposals, and a separate short arithmetic
answer accepted zero of seven. All four texts repeated within and across the
two modes. An additional pair with top-five logprobs matched every emitted ID
and selected-token log probability over 640 positions. General equivalence for
other prompts or sampling settings has not been established.

An earlier projection schedule disagreed across batch sizes and split-K widths.
It gave about 58 tok/s target-only and 391/212/105/122 tok/s with drafts in
table order. Greedy outputs diverged between modes on three prompts. Stable
K order fixed the discrepancies. A subsequent run reached 42.25 to 43.14 tok/s
target-only and 286/144/69/94 tok/s with drafts. Retesting the earlier binary
under the new load gave 40.56 to 42.12 tok/s target-only and 273/165/73/88
tok/s with drafts. Thus the latter comparison also showed worse drafted code
and story rates for the intermediate build. Concurrent GPU activity and different
generated text prevent isolating an end-to-end effect from those runs.

Nsight Systems identified repeated scalar RMSNorm work. A fixed 6,656-wide
kernel preserves its accumulation order. In a separate 15-sample CUDA Graph prototype
microbenchmark, one-row median fell from 5.94 to 1.35 microseconds and 1,024
rows from 9.92 to 6.88. Vector alternatives changed some BF16 words. The table
uses the specialized scalar implementation. The mixed-load runs do not measure
the isolated end-to-end contribution of RMSNorm.

## Workstation kernel and prefill changes

A second comparison on 2026-12-20 used the same four task texts below. Here A
is the Muse implementation at `22e8bb9cb` and B adds shared KV tiles for prefill,
different narrow NVFP4 schedules and fewer structural prompt boundaries. Both used
the full NVFP4 file, Vision off, fixed seven-token DFlash2, one lane, graphs,
a 4,096-token context, a 3,072-token prefill chunk, 1 GiB context pool, 8.5 GiB
desktop reserve and no prefix reuse. Both reported 16.3 GiB weights and 1.80 GiB
runtime. The Windows GPU was shared with other work.

The first pilot above turned thinking off. This comparison uses
`reasoning_effort="medium"` to keep input tokens identical across changes to the
disabled-thinking template. Use the same fixed date, greedy settings, warmup,
A-B-B-A order and forward and reverse prompt order. All 32 timed requests hit
the 160-token cap including reasoning. The generated messages and draft counts
matched across repetitions and builds for each task. Values are medians with
the minimum and maximum of four requests per cell. Decode is 159 divided by
server decode time in seconds.

| Task (prompt tokens) | A decode tok/s | B decode tok/s | Median change | Accepted/proposed |
| --- | ---: | ---: | ---: | ---: |
| Count (170) | 216.65 [188.72, 265.80] | 201.86 [189.23, 268.66] | -6.8% | 135/161 |
| Code (180) | 90.97 [88.33, 93.31] | 97.31 [91.32, 102.63] | +7.0% | 109/341 |
| Story (184) | 84.18 [82.80, 85.28] | 87.71 [80.53, 122.25] | +4.2% | 105/364 |
| Guide (2450) | 106.44 [102.01, 108.92] | 101.89 [82.22, 105.52] | -4.3% | 114/308 |

| Task (prompt tokens) | A prompt ms | B prompt ms | A wall s | B wall s |
| --- | ---: | ---: | ---: | ---: |
| Count (170) | 95.27 [63.72, 101.30] | 88.17 [71.15, 97.53] | 0.837 [0.733, 0.951] | 0.907 [0.722, 1.269] |
| Code (180) | 77.51 [72.75, 91.56] | 74.36 [49.58, 82.33] | 1.857 [1.795, 1.913] | 1.757 [1.632, 1.847] |
| Story (184) | 78.66 [67.78, 89.96] | 73.97 [54.67, 82.80] | 1.998 [1.948, 2.055] | 1.909 [1.381, 2.090] |
| Guide (2450) | 737.54 [723.33, 761.72] | 659.66 [629.80, 697.27] | 2.262 [2.241, 2.314] | 2.257 [2.178, 2.619] |

Median prompt time fell by 4.1–10.6% across the four tasks. Decode improved on
code and story but fell on counting and the padded guide. Median wall time rose
8.4% on counting and fell 5.4%, 4.5% and 0.2% on code, story and guide. The
ranges overlap on most measures, especially for story decode. These observations
cannot isolate individual kernel contributions or establish a general decode gain.

The full artifact reproduced the original NVFP4 per-position scores byte for byte
on all 3,993 positions at prefill widths 512 and 3,072. The GPU checks included a
ragged prefill block spanning sequences with different histories for both sliding
and global attention. Real generation, cache reuse, scoring and media checks passed
with graphs and seven drafts and in eager mode with fifteen drafts.

## Reproduction

Build the [full artifact](../weight-conversion.md#muse-glimmer-15-30b) and
use the [model server command](../maintainer/muse-glimmer.md#serving) with
the same model ID. Omit `--vision` and its budget. Add `--no-prefix-reuse`.
For A replace the speculation flags with `--spec none`. For B add
`--spec-length-policy fixed`. The client sent one user message at a time to
localhost. Set `chat_template_kwargs` to
`{"enable_thinking":false,"current_date":"2026-12-19"}`. Warm up with
`What is the capital of France? Respond with a short sentence.` at
`max_tokens=30`, then use the following text at `max_tokens=160`.

```python
prompts = [
    "List the integers from 1 to 60, separated by a comma and a space.",
    "Write Python functions for breadth first search and depth first search of a directed graph. Include an example and explain how the two traversals differ.",
    "Write a 250 word scene about a fox in the snow at sunset, a worried farmer and a strange letter. Tell the story from the fox\u2019s perspective.",
    "The following row is padding. " * 380
    + "Write a short guide to growing apples from seeds. Use at least ten clearly explained steps.",
]
```

Local report directory `.agent-tmp/muse-glimmer-20261219/` contains the measured
`rms-{a1,b1,b2,a2}-runs.jsonl` files, additional `rms-log-{a,b}-runs.jsonl`,
and the earlier `speed-`, `final-` and `oldmatch-` runs in chronological order.
The host, toolchain and other workloads affect timings. Reuse the same token IDs
in `kl-records.jsonl` for the scoring comparisons. These raw reports are local.
