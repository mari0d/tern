# Drafting that matches ordinary decoding

Qwen4 ships a multi-token-prediction (MTP) head. With `bin/tern serve --speculative`, the worker uses
it to propose the next token, then runs the main model on two positions at once (the last
accepted token and the proposal) to verify it. If the main model agrees, two tokens are committed
for roughly the cost of one step.

In greedy mode the goal is strict: drafting must produce **exactly** the scores and tokens ordinary
one-token-at-a-time decoding produces. Speed must not change the answer. That turned out to need
three fixes below the model code, in how MLX picks GPU kernels for a two-row batch.

## Why two rows can differ from one

Floating-point addition is not associative. A matrix product summed in a different order can round
the last bit differently. MLX chooses kernels by shape, so a product over two rows can use a different
kernel, and a different summation order, than the same product over one row. Most of the time the
BF16 result still rounds the same. Occasionally it doesn't, and one changed value can flip a
near-tie between two candidate tokens many steps later.

All three fixes force the verification pass to reduce each row exactly as a single-row decode does.
They apply only while the worker is verifying drafts. Prompt prefill and ordinary decoding are
untouched, and their outputs are bit-identical with and without the patches.

## The three mismatches

**1. Wide matrix-vector kernels (`patches/release-dispatch.patch`).** On a 682-token coding prompt,
drafting first changed a greedy token at position 164: ` drain` instead of ` yield`, an exact tie in
ordinary decoding. Layer-by-layer probes found the first difference in layer 3. BF16 projections took
MLX's wide `gemv` route, and MXFP8 projections took `qmv_wide`, both of which share weight reads
across rows and sum in a different order. The patch routes two-row BF16 products through batched
single-row `gemv` and skips `qmv_wide` for MXFP8. Afterwards all 180 tokens and all retained scores
matched. Two-row MXFP8 products now go through a dedicated kernel that keeps the single-row order
while reading each weight once ([below](#what-exactness-costs-and-getting-most-of-it-back)).

**2. The dense/sparse attention switch (`patches/release-boundary.patch`).** The model attends
densely while a forward pass holds at most `indexer_budget` keys (2,048), and sparsely above that.
A two-row verification round uses the algorithm of its last row, so a round that straddles 2,048
keys ran its first row with sparse attention where ordinary decoding used dense. This failed at
exactly 2,047 input tokens. The patch shortens any round that would straddle the switch. At width
two, that means one plain step. The boundary is read from the model's config.

**3. One-column BF16 products.** A 384-token run on a 32,686-token prompt still changed one token
(` metadata` instead of ` prose`), first visible as a one-step difference in a score at position 49.
Replaying that position with probes on every intermediate value showed everything matched except
the shared-expert gate in layer 1: a `Linear(2048 → 1)` in BF16. MLX computes a one-row, one-column
product with `dot_product` and a two-row one with `gemv_wide`. Fix 1 only covered products with more
than one output column. The patch now reduces each row of such a product with the `dot_product`
kernel and its constants. Earlier checks on prompts up to 8K tokens had not hit this, because the
two orders usually round identically.

## What has been validated

`checks/release_check.py` runs each prompt cold with drafting, then ordinary and drafted on a
private cache hit, and drafted on a shared hit where one exists. Prompt, first-token score and
output hashes must match across all of them. `--trace` builds a temporary worker that logs every
score vector and requires those to match too.

| Check | Result |
|---|---|
| 682-token merge prompt | All 180 tokens and the first-token score match the original ordinary answer, cold and cached |
| 2,045–2,049 input tokens | Identical output in every mode. The boundary step fires once at 2,046 and 2,047 |
| 8K, 32K and 128K tool-use prompts | Identical output in every mode. Each requests the expected `read_file` call |
| Traced 384-token runs at 8,139, 32,686, 65,458 and 131,024 input tokens | All 1,532 retained score vectors match ordinary decoding, cold and cached |
| Full window: 255,887 input + 6,257 generated = 262,144 tokens | Identical tokens in every mode. All 6,256 retained score vectors match ordinary decoding, cold and cached, before and after the two-row MXFP8 kernel |
| Disconnect mid-request | The worker stops within about half a second and keeps its caches |

The synthetic long prompts are fictional room-record conversations, frozen in
`checks/fixtures/histories.json.gz`. They exercise long contexts and tool calls. They are not a
measure of answer quality.

## Speed

`checks/decode_scaling.py` times 384 greedy tokens on cache hits, three runs per mode in
alternating order:

| Input tokens | Ordinary | Drafting | Change | Drafts accepted |
|---|---:|---:|---:|---:|
| 8,139 | 23.7 ms/token | 16.3 ms/token | −31% | 173 of 210 |
| 32,686 | 24.1 ms/token | 16.2 ms/token | −33% | 179 of 204 |
| 65,458 | 24.6 ms/token | 16.8 ms/token | −32% | 182 of 200 |
| 131,024 | 25.2 ms/token | 17.7 ms/token | −30% | 181 of 202 |

Each mode produced identical output at every length. These timings include the two-row MXFP8 kernel
described below; before it, drafting was 24–26% faster than ordinary decoding.

At the full window (`checks/window_check.py`, before the two-row MXFP8 kernel), the worker decoded 6,257 tokens after a 255,887-token
prompt at 26.9 ms/token ordinary and 19.6 ms/token drafted on a cache hit, 27% faster. That prompt
asks the model to copy text back, so drafting accepted 3,109 of 3,146 proposals; real work accepts
fewer (about 88% in agent sessions). The cold prefill took 528 s, and MLX memory peaked at 38.3 GiB.

In 30 pairs of real coding-agent sessions (Qwen Code, ten tasks, three seeds, temperature 0.3),
drafting cut Tern's median session from 26.5 s to 20.2 s and was faster in 24 pairs. It accepted 87.6%
of proposals with no fallback. It passed 24 tasks against 26, a difference well within chance; pooled
with an earlier 30-pair study, both modes passed 50 of 60.

## What exactness costs, and getting most of it back

`checks/kernel_cost.py` builds a temporary worker whose corrections can be switched per request,
prefills each prompt once, and times 384-token drafted decodes on cache hits for each combination,
three rounds in shuffled order. Time per verification round (decode time over tokens minus accepted
drafts) separates kernel speed from changes in acceptance, which shift whenever output changes.

The first measurement found that keeping exactness cost 13–17% per round, almost all of it from
the MXFP8 correction. Keeping two-row MXFP8 products off `qmv_wide` meant running the single-row
kernel once per row, so every weight was read twice.

The release patch now adds a fourth piece: a two-row MXFP8 kernel compiled at runtime from MLX's own
headers. It keeps the single-row kernel's thread layout, block loop, `qdot` and `simd_sum` for each
row, but each thread carries both input rows, so every weight is read once.
`checks/pair_kernel_check.py` proves it bit for bit. Across all 385 MXFP8 projections in the model,
with 8 random input pairs each, none of 24.3 million output values differed from single-row decoding.
As a positive control, stock `qmv_wide` differed in 1,359 values across 284 projections, so the test
does detect a change in summation order.

| Per verification round | 8,139 tokens | 32,686 tokens | 131,024 tokens |
|---|---:|---:|---:|
| Exact, single-row kernel per row | 32.5 ms | 33.2 ms | 36.7 ms |
| Exact, with the two-row MXFP8 kernel | 29.6 ms | 30.4 ms | 34.1 ms |
| Stock MLX kernels, not exact | 27.7 ms | 28.6 ms | 32.5 ms |
| Cost of exactness | 17% → 7% | 16% → 6% | 13% → 5% |

Most of what remains is still MXFP8 (about 5%): the new kernel keeps the single-row layout, which
uses memory bandwidth less efficiently than `qmv_wide`. The BF16 gemv redirect and the one-column fix
cost about 1% each.

## Limits

- Exactness is checked, not proven. Another shape-dependent kernel choice could still exist. The
  traced check is the way to look for one: `checks/release_check.py <dir> <cases> --trace`.
- With sampling (temperature above zero and top-k above one), each mode is reproducible with a seed,
  but drafting and ordinary decoding consume randomness differently, so their text can differ.
- The Ollama-compatible sampler supports greedy drafting only.
