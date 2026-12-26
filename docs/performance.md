# Where decode time goes

Notes from measuring why Tern decoded more slowly than Ollama on the same Mac (M4 Pro, 48 GiB).
All timings are 384 greedy tokens on prompt-cache hits, at 8K to 131K input tokens.

## Exactness corrections: the largest cost, mostly recovered

Making drafting match ordinary decoding bit for bit originally cost 13–17% per verification round,
almost all of it because two-row MXFP8 products ran the single-row kernel once per row. A two-row
kernel that keeps each row's summation order while reading every weight once brought the cost down
to 5–7%. Drafting now decodes in 16–18 ms per token, 30–33% faster than ordinary decoding. Details
are in [drafting.md](drafting.md#what-exactness-costs-and-getting-most-of-it-back).

## Idle GPU time between steps: small

`checks/overlap_check.py` builds a temporary worker that times each ordinary decode step, and adds a
pipelined loop that launches step n+1 before reading token n.

| Ordinary decode step | 8,139 tokens | 32,686 tokens | 131,024 tokens |
|---|---:|---:|---:|
| Total | 23.6 ms | 24.0 ms | 25.3 ms |
| Building the graph (CPU) | 1.7 ms | 1.7 ms | 1.7 ms |
| Encoding and launching (wall) | 17.8 ms | 18.3 ms | 19.9 ms |
| CPU time while encoding | 15.5 ms | 15.3 ms | 15.9 ms |
| Waiting for the last results | 4.1 ms | 4.1 ms | 3.7 ms |
| Pipelined loop | −1.3% | −1.2% | −1.1% |

MLX spends about 15 ms of CPU per step encoding several thousand GPU commands, but it commits them in
small command buffers that the GPU runs while encoding continues. macOS reported the GPU 92–93% busy
during both ordinary and drafted decoding at 8K and 128K, against 4% when idle. Decode is GPU-bound.
Pipelining gains little because MLX lets the CPU run at most 10 command buffers ahead of the GPU,
and there is little idle GPU time to fill. The pipelined loop produced identical tokens, but Tern
does not use it: a 1% gain does not justify the extra complexity around cancellation and stopping.

## What is left

- About 5% of the MXFP8 cost of exactness remains. The two-row kernel keeps the single-row thread
  layout, which uses memory bandwidth less efficiently than MLX's `qmv_wide`.
- Tern drafts one token per verification round, and deeper drafts look unlikely to pay on this
  hardware. Ollama 0.40.21 drafts with the same model and adjusts its depth as it runs. Across 3,218
  of my replies (951,036 rounds) it averaged 1.05 drafted tokens per round. It tried two or more in
  half of the replies and kept returning to one. I have not measured deeper drafts in Tern itself.
- The n-gram embedding tables are memory-mapped from disk instead of resident, to fit long contexts
  in 48 GiB. Their lookup cost per step has not been measured.
