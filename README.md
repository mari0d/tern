# Tern

Tern is a local inference server for one specific Qwen4 checkpoint on Apple silicon. A small Python
HTTP server speaks a subset of the OpenAI Chat Completions API and renders prompts. A Swift worker
runs the model with [MLX](https://github.com/ml-explore/mlx) on the GPU. Tern reads the weights in
place from a local [Ollama](https://ollama.com) model store. Ollama itself does not need to be running.

> **Scope.** Tern is tuned for, and has only been validated with, one model:
> the MLX safetensors build of `qwen4:35b-a3b`, manifest
> `sha256:8669a5d169d3bcf633bb3b7fa6e2cfde3ec41d81468e213e4a1738958d256d91`. The server checks this
> digest, the tensor layout and sampled weight values at startup and refuses to run anything else.
> Testing used an M4 Pro with 48 GiB of unified memory on macOS 27, with pinned revisions of MLX
> and mlx-swift-lm. Other models, Macs and library versions are untested.

## Where Tern sits

```mermaid
flowchart LR
    subgraph clients["Clients"]
        qc["Coding agent<br/>(e.g. Qwen Code)"]
        sdk["OpenAI SDK, curl,<br/>scripts"]
    end

    subgraph tern["Tern (this repository)"]
        server["<b>server.py</b><br/>OpenAI-style HTTP API<br/>chat template, tokenizer,<br/>tool-call parsing, streaming"]
        worker["<b>Swift worker</b><br/>MLX on Metal<br/>prefill, prompt caches,<br/>sampling, MTP drafting"]
    end

    store[("Ollama model store<br/>~/.ollama/models/blobs<br/>pinned Qwen4 weights")]
    ollama["Ollama daemon<br/>(optional)"]

    qc -- "HTTP + bearer key<br/>127.0.0.1:11541" --> server
    sdk -- "HTTP + bearer key" --> server
    server -- "token IDs as JSON lines<br/>over a private pipe" --> worker
    worker -- "read-only, through<br/>temporary symlinks" --> store
    ollama -. "pulls the weights;<br/>must have no model loaded<br/>while Tern runs" .-> store
```

- **Clients** talk to Tern exactly as they would to any OpenAI-compatible endpoint on localhost.
  Tern runs no tools. A client such as a coding agent runs the tool calls Tern returns and sends
  the results back.
- **`server.py`** validates each request, renders the Qwen4 chat template, tokenizes it, parses
  tool calls out of the output, and streams server-sent events. It runs one generation at a time.
- **The worker** is a separate process started on the first request and unloaded after an hour
  idle, or sooner if memory pressure lasts. It owns the GPU, the KV and recurrent caches, the sampler and the optional draft head.
- **The weights** stay in Ollama's content-addressed store. Tern never copies or modifies them.
  It also refuses to start a request while Ollama has a model loaded, so the two never compete for
  memory, and it stops when macOS memory pressure stays elevated.

## Why not just use Ollama?

For most people, Ollama is the better choice. It supports many models, it's easy to install, and in
my own end-to-end coding-agent sessions it was **faster**: across 30 sessions of ten engineering
tasks, Ollama's median session took 13.6 s against 20.2 s for Tern with drafting and 26.5 s for Tern
without it. Answers are generated at nearly the same speed (63 tokens/s against 58 for Tern with
drafting). Much of the remaining gap is prompt reuse: Ollama also reuses user text across sessions,
which Tern deliberately does not, and the benchmark repeats each task three times. All three passed a
similar number of tasks (26, 24 and 26 of 30).

I built Tern because I wanted properties for one model that a general-purpose runner doesn't aim for:

- **Reproducible output.** With a fixed seed, Tern gives the same tokens for the same request and
  cache history. In a rerun of 60 recorded agent sessions, every Tern session matched its earlier
  run, including tool calls and token counts. Under the same protocol, 14 of 27 Ollama sessions
  that completed in both runs matched. Repeatability makes it possible to debug an agent, compare
  changes and rerun an evaluation.
- **Prompt reuse you can see and control.** In my Ollama usage logs, long waits came almost
  entirely from requests whose prompt was not reused: a median of 228 s to the first token with at
  most 20% of the input cached, against 1.6 s with at least 95% cached. Tern makes reuse explicit.
  A client names a cache session. Each response reports whether it hit the session's private
  checkpoint, a shared system-and-tools prefix, or nothing, and how many tokens it reused.
- **Drafting checked against ordinary decoding.** Tern's multi-token-prediction drafting
  produces exactly the same scores and tokens as ordinary greedy decoding on every case I have
  traced, up to the full 262K window. Getting there meant fixing kernel choices that summed in a
  different order for two rows than for one ([details](docs/drafting.md)).
- **A second implementation over the same weights.** Tern reads the very files Ollama serves. When
  an answer looks wrong, running it through an independent runtime helps separate model behavior
  from runner behavior. Tern can also use Ollama's seeded sampling algorithm for side-by-side runs.
- **Stricter handling of untrusted text.** Strings such as `<|im_end|>` or `<tool_call>` inside
  messages, tool results or tool definitions are tokenized as plain text, so a file an agent reads
  cannot open or close a chat turn. Ollama tokenizes those strings as control tokens.

Use Ollama if you want speed, other models, vision, or a maintained product. Tern is a focused,
experimental server for one model and one kind of workload.

## Requirements

- Apple silicon Mac with enough unified memory: the worker peaked at about 25 GiB with a 32K-token
  prompt, 30 GiB at 128K and 38 GiB with drafting at the full 262K window, excluding memory-mapped
  weights. Development used 48 GiB. Close large applications before filling the window.
- macOS 27 on arm64. The pinned Metal shader library is built for it.
- Swift 6.3, Python 3.12 and [uv](https://docs.astral.sh/uv/).
- The pinned weights in the local Ollama store:

  ```sh
  ollama pull qwen4:35b-a3b
  ```

  Tern finds the MLX manifest by digest under `~/.ollama/models`, or under `$OLLAMA_MODELS` if set.

## Build

```sh
git clone <this repository> tern && cd tern
uv venv --python 3.12 .runtime/venv
uv pip install --python .runtime/venv/bin/python -r requirements.txt
./build.sh            # release worker, the default; ./build.sh --debug for a debug worker
```

The first build clones mlx-swift-lm at a pinned commit, applies `probe/loader.patch`, fetches the
version-matched `mlx.metallib` from PyPI by hash, and builds with SwiftPM. Release builds then apply
the two patches in `patches/` and link a worker with the corrected verification kernels. Every
patched source is checked against a pinned SHA-256 first, so an upstream change stops the build
rather than producing an unvalidated worker. Everything generated goes in the ignored `.runtime/`
directory.

## Run

```sh
bin/tern serve                  # 127.0.0.1:11541, with drafting
bin/tern serve --no-speculative # ordinary decoding, slower but uses less memory
bin/tern status                 # phase, cache result and metrics of the last request
bin/tern clear                  # unload the worker and drop both prompt caches
```

The bearer key is in `.runtime/key-<port>` and stays the same across restarts. Delete the file while
Tern is stopped to replace it. Use it with any OpenAI-compatible client:

```python
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11541/v1",
                api_key=Path(".runtime/key-11541").read_text())
reply = client.chat.completions.create(
    model="qwen4-swift",
    messages=[{"role": "user", "content": "What is 37 * 19 - 27? Reply with just the number."}],
    reasoning_effort="low",
    extra_body={"tern_cache": "0123456789abcdef0123456789abcdef"},
)
print(reply.choices[0].message.content, reply.usage.prompt_tokens_details.cached_tokens)
```

```sh
curl -s http://127.0.0.1:11541/v1/chat/completions \
  -H "Authorization: Bearer $(cat .runtime/key-11541)" -H "Content-Type: application/json" \
  -d '{"model": "qwen4-swift", "messages": [{"role": "user", "content": "Say hi"}], "reasoning_effort": "none"}'
```

Requests from browsers (any `Origin` header) are rejected.

## API

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat completion, streaming or not, with function calling |
| `GET /v1/models` | The single model, `qwen4-swift`, with its 262,144-token window |
| `GET /health` | Phase (`unloaded`, `waiting` for memory pressure to clear, `loading`, `prefill`, `decode`, `idle`), progress and the last request's metrics |
| `POST /cache/clear` | Unload the worker, drop both prompt caches and delete any saved on disk |

Supported request fields: `messages` (system, developer, user, assistant, tool; text only), `tools`
with `tool_choice` `auto`, `none`, `required` or one named function, `stream` and `stream_options.include_usage`, `max_tokens` or
`max_completion_tokens` (at most 16,384, and prompt plus output within 262,144), `temperature`
(0–2, default 0.3), `top_k` (1–256, default 20), `top_p` (must be 1), `seed`, and
`reasoning_effort` (`none`/`off`, `low`, `medium`/`high`, `max`/`xhigh`; default `high`).
`stop`, `logprobs`, `response_format`, penalties, `logit_bias` and `n > 1` are rejected.

The effort level guides the model but does not guarantee thinking: even at `high` it can answer or call a
tool with almost none. Thinking counts toward the output limit, so a long stretch of it can leave
little room for the answer. `thinking_budget` limits it: after that many thinking tokens Tern ends the
thinking with a short fixed sentence and the model answers from what it has. The budget is at most half of the
output limit, `0` turns thinking off, and there is no limit by default. The rest of that reply is generated
without drafting. `thinking_capped` in the request metrics shows when this happened.

Tern-specific fields:

| Field | Effect |
|---|---|
| `tern_cache` | A 32-character lowercase hex session ID. Enables the private and shared prompt caches for this request. Omit it to run without caching. |
| `tern_shared_prefix` | `true`/`false` overrides the server default for sharing system instructions and tool definitions across sessions. |
| `tern_speculative` | `true`/`false` overrides the listener default for drafting. `true` is rejected under `serve --no-speculative`. |
| `tern_sampler` | `native` (default) or `ollama`, Ollama's seeded sampling algorithm. |
| `tern_thinking_budget` | The same as `thinking_budget`, and used instead of it when both are present. |
| `tern_verify` | Records a SHA-256 of the full first-token score vector in the request metrics. |

Responses report reused tokens in `usage.prompt_tokens_details.cached_tokens` and reasoning tokens
in `usage.completion_tokens_details.reasoning_tokens`. Reasoning text is not returned.

## Prompt caching

With a `tern_cache` ID, the worker keeps one **private checkpoint**, for the most recent session,
at the last 512-token boundary before the end of the prompt. A follow-up request in that session
whose prompt extends the checkpoint restores it, including recurrent state, and recomputes only
the remainder. Prompts of 512 tokens or fewer always run fresh. A **shared
snapshot** holds up to 3,584 tokens of leading system instructions and tool definitions. It stops
before the first user, assistant or tool message, and a new session with the same prefix forks it.
Generated tokens are never added to a checkpoint.

By default nothing is written to disk, so an unload or a second conversation discards the checkpoint.
Two conversations with the same session ID replace each other too. With `serve --disk-cache`, Tern saves
the checkpoint first, under `~/Library/Caches/tern`, and loads it when the
conversation continues. It tells conversations apart by their tokens, so they can share a session ID. A 131K-token checkpoint took 5.2 GB and 1.6 seconds to save. Resuming it after
a full unload took 14 seconds including the model load, with the same scores and tokens as one kept in
memory. **These files reveal the conversation's text.** They are not encrypted, only
your account can read them, and `bin/tern clear` deletes them. Tern keeps up to eight, or 30 GB, for
up to seven days, and skips saving when less than 20 GB of disk would stay free. A rebuilt worker or a
different model ignores and removes older files.

Sharing is on by default. Turn it off with `serve --no-shared-prefix` unless every local client is
trusted with the others' system prompts and tool definitions. `bin/tern status` shows
`last.cache_result` (`hit`, `disk`, `shared`, `miss`, `short` or `off`) and the token counts behind it.

## Drafting

Tern drafts by default, with the checkpoint's own multi-token-prediction head. Turn it off for the
listener with `serve --no-speculative`, or for one request with `"tern_speculative": false`. The worker
proposes one token per step and verifies it alongside the previous one. Only the release
worker can draft, because the debug worker lacks the corrected kernels. Requests that sample with
`"tern_sampler": "ollama"` use ordinary decoding.

On cache hits with 384 generated tokens, drafting cut decode time per token by 30–33% between
8K and 131K input tokens. In greedy mode its scores matched ordinary decoding exactly at every
traced position. With sampling, each mode is reproducible on its own, but the two modes consume
randomness differently and can produce different text. At the full 262,144-token window, drafted
and ordinary runs produced identical tokens and score vectors, and drafting decoded 27% faster on a
highly predictable copy task. [docs/drafting.md](docs/drafting.md) has the measurements, the bugs found along the way,
and how each build was checked.

## Behavior and limits

- **Localhost only**, one active generation at a time. Up to eight more requests wait their turn, for at
  most 15 minutes. Any beyond that get HTTP 429.
- **Forced tool calls** (`tool_choice` `required` or a named function). Tern writes the opening of the call
  itself, turns thinking off, and ignores text after the call. The arguments are not constrained while
  they are generated, only checked afterwards, so a bad call is still an error. Forced calls of up to
  16,384 tokens use a small cache of their own and leave the main conversation in memory. Coding agents use
  these for quick permission checks.
- **Cancellation.** If a client disconnects or stops reading, the release worker stops at the next
  prefill chunk or decode step and stays loaded with its caches (`last.finish` is `cancel`).
- **Tool calls** are buffered and checked before they are returned: the function must be declared,
  parameter names must be known, required parameters present and declared primitive types right. If the model produces a malformed call, the request fails with an error, but the worker
  and its caches stay loaded.
- **Low memory.** Tern checks memory pressure before each request and every few seconds during it. If
  macOS reports elevated pressure for more than 30 seconds without a break, or critical pressure at any
  time, Tern stops the request, unloads the model and returns an error saying so. A request that
  arrives under pressure waits up to 30 seconds for it to clear. It tries to warn you first, with a macOS notification, when a prompt
  looks too large for the memory left or when memory runs low during a reply. The thresholds were
  measured on a 48 GiB Mac. Turn notifications off with `serve --no-notify`. `bin/tern status` shows the
  warning under `memory_warning`, and the last failure under `error` until a request succeeds.
- **Logs** contain counts, timings and Tern's own error messages only. The server never stores prompts or responses, except for
  prompt checkpoints with `--disk-cache`.
- **Long prompts are slow to start.** A cold 131K-token prompt took about 4 minutes to prefill, and a
  full 256K window about 9 minutes. The prompt caches exist to avoid repeating that work.
- No vision input, constrained JSON output, custom stop sequences or log probabilities.

## Validation

Unit tests need no GPU, only the pinned tokenizer from the Ollama store:

```sh
.runtime/venv/bin/python -B -m unittest discover -s tests -t .
```

The release checks run the real worker on the GPU and take minutes. They need the regular listener
idle and normal memory pressure, and they write to new output directories under `.runtime/`:

```sh
.runtime/venv/bin/python -B checks/release_check.py .runtime/checks/release           # all modes agree, 682 to 131K tokens
.runtime/venv/bin/python -B checks/release_check.py .runtime/checks/scores 2047 8k --trace   # compare every score vector
.runtime/venv/bin/python -B checks/http_check.py      # end-to-end API on port 11542
.runtime/venv/bin/python -B checks/cancel_check.py    # disconnects keep the worker loaded
.runtime/venv/bin/python -B checks/disk_check.py .runtime/checks/disk                 # a conversation resumed from disk matches one kept in memory
.runtime/venv/bin/python -B checks/side_check.py .runtime/checks/side                 # forced tool calls leave the main cache alone
.runtime/venv/bin/python -B checks/decode_scaling.py .runtime/checks/speed            # drafting speed by prompt length
.runtime/venv/bin/python -B checks/window_check.py .runtime/checks/window --speed     # drafting to the full 262K window (~1 hour)
.runtime/venv/bin/python -B checks/pair_kernel_check.py .runtime/checks/pair-kernel   # two-row MXFP8 kernel, bit for bit
.runtime/venv/bin/python -B checks/kernel_cost.py .runtime/checks/kernel-cost         # speed cost of each exactness correction
.runtime/venv/bin/python -B checks/overlap_check.py .runtime/checks/overlap           # CPU, GPU and pipelining per decode step
```

CI runs the unit tests, Python syntax checks and the patch pin checks on every push. It cannot run
the GPU checks.

## Repository layout

| Path | Contents |
|---|---|
| `server.py`, `chat.py`, `api.py`, `model.py`, `memory.py`, `diskcache.py` | HTTP server, Qwen4 chat template and tool-call parser, client helper, pinned model staging, low-memory warning, saved conversation caches |
| `Worker.swift` | Request loop, prompt caches, samplers and drafting in the worker |
| `probe/` | Model loader entry point, n-gram table mapping, loader patch and build pins |
| `patches/` | Release-only changes to MLX's verification kernels and the mlx-swift-lm draft iterator |
| `build.sh`, `build_release.py` | Build scripts |
| `checks/` | GPU release checks and their synthetic fixtures |
| `tests/` | Unit tests |
| `docs/` | Drafting correctness and validation history, and where decode time goes |

## Credits and license

Tern is released under the [MIT License](LICENSE).

It builds on [MLX](https://github.com/ml-explore/mlx), [MLX Swift](https://github.com/ml-explore/mlx-swift)
and [mlx-swift-lm](https://github.com/ml-explore/mlx-swift-lm), all MIT-licensed. The files in
`patches/` and `probe/loader.patch` modify those projects; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The Qwen4 weights are not part of this repository
and remain under their own license, which Ollama stores with the model.

## Learn how models like this work

Curious what is happening inside the model Tern runs? [Mechanistic interpretability from Algebra I](https://mari0d.github.io/mechinterp/)
([source](https://github.com/mari0d/mechinterp)) is a free, self-paced course that starts from
signed arithmetic and works up to dot products, attention, probabilities and patching experiments
on a small trained transformer. The lessons are interactive and run in the browser without
installation.
