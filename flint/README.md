# Flint inference engine for Apple Silicon

## What it is

- Inference engine for Flint (`RecursiveSI/flint-int4`, revision `3b93f9053b530488405ae9fca51d4900d6ce21f0`) written in AArch64 assembly for Apple Silicon (clang, Mach-O).
- Weights are read in place from the MLX safetensors shards through `mmap`; nothing is converted.
- Prompt processing runs on the GPU through Metal compute kernels driven from an assembly host; decode runs on the CPU.
- `server/server.mjs` is an OpenAI-compatible HTTP server in Node with constrained decoding. No Python.
- State: intermediate; the GPU path covers prefill only.

## Links

- Model: https://huggingface.co/RecursiveSI/flint-int4
- Pinned config: https://huggingface.co/RecursiveSI/flint-int4/blob/3b93f9053b530488405ae9fca51d4900d6ce21f0/config.json
- Model announcement: https://recursive.com/updates/introducing-recursive-flint
- Vendor runtime `rec`: https://github.com/recursive-oss/rec
- Experiment records: [docs/experiments-cpu.md](docs/experiments-cpu.md), [docs/experiments-gpu.md](docs/experiments-gpu.md)
- Known failure modes: [RISKS.md](RISKS.md)

## Quick start

```sh
cd flint
scripts/prepare.sh --serve
```

- Checks the machine (one `ok` or `MISSING` line per item), downloads the model when it is missing, runs `make` and `make tok`, then starts the server on `http://127.0.0.1:11600/v1` (`PORT` overrides the port).
- Without `--serve` it stops after the build and prints the next command.
- `--from-rec` is passed to `scripts/download.sh` and clones the weights from an installed `rec` runtime instead of downloading them.

## Requirements and model files

- Apple Silicon Mac with FEAT_DotProd, FEAT_FP16 and FEAT_I8MM, macOS, Command Line Tools (`clang`, `make`), `curl`, `node` 20 or later (v26 used), 32 GB of memory or more.
- `models/flint/`: Hugging Face `RecursiveSI/flint-int4` at the revision above, 22.6 GB. `scripts/download.sh` fetches it; the `rec` model directory `~/.local/share/rec/models/<hash>/` holds the same files.
- `scripts/download.sh`: downloads every file with `curl -L -C -` (resumes partial files), checks the sha256 of each file against values hard-coded from `flint-int4.json` (`checkpoint_files`), skips files already present and correct. `--from-rec` clones the files from the `rec` copy with `cp -c` (APFS clone, no extra disk space). When a `rec` copy exists and a file is missing, it stops and suggests `--from-rec` instead of downloading.
- Files used: `config.json`, `model-00000.safetensors` .. `model-00004.safetensors`, `tokenizer.json`, `chat_template.jinja`.
- `make tok` runs `node tools/tokidx.mjs models/flint` and writes `models/flint/tokenizer.bin` (token byte strings, byte-to-token table, merge hash table, added-token table), the file `src/tokenizer.S` maps at startup.
- The engine and `rec serve` hold about 21 GB of weights each; do not run both at once.

## Build and run

- `make` or `make all`: builds `build/asm-llm` (links Metal, Foundation, `-lobjc`).
- `make debug`: rebuilds `build/asm-llm` with `-g` and without stripping.
- `make tok`: builds `models/flint/tokenizer.bin`.
- `make unicode`: regenerates `src/unicode_tables.S` with `tools/gen_unicode.mjs`.
- `make serve`: builds the engine and the tokenizer index, then runs `node server/server.mjs`.
- `make check`, `make test`, `make loadtest`, `make toktest`, `make pretoktest`, `make forwardtest`, `make servetest`, `make gputest`: see Checks.
- `make bench`: runs `scripts/bench.sh`.
- `make clean`: removes `build/`.
- `scripts/run.sh`: runs `make`, then `build/asm-llm -m "${MODEL:-models/flint}" -p "${PROMPT:-Hello!}" -n "${N:-256}"`, plus `-t "$T"` when `T` is set, plus any extra arguments.
- `scripts/serve.sh`: runs `make`, then `node server/server.mjs`.
- `scripts/prepare.sh [--serve] [--from-rec]`: checks, model, `make`, `make tok`, optionally the server; see Quick start.
- `scripts/download.sh [--from-rec]`: model download and sha256 verification; see Requirements.

```sh
make tok && make
PROMPT='Explain RoPE in two sentences.' N=128 scripts/run.sh --temp 0
scripts/serve.sh
```

```sh
curl -s http://127.0.0.1:11600/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
  "tools": [{"type": "function", "function": {"name": "get_weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
  "temperature": 0
}'
```

## Engine flags

From the usage text of `src/main.S`:

- `-m <dir>`: model directory, default `models/flint`.
- `-p <prompt>`: prompt text, default `Hello!`.
- `-n <count>`: max generated tokens, default 256.
- `-t <threads>`: thread count, at most 64, default the number of P-cores (`hw.perflevel0.physicalcpu`).
- `-c <tokens>`: context length, at most 262144, default 32768.
- `--raw`: do not wrap the prompt in `<|user|>...<|assistant|>`.
- `--tokens <csv>`: pass exact comma-separated token ids.
- `--temp <float>`: temperature, 0 is greedy, default 1.0.
- `--topp <float>`: top-p, default 0.95.
- `--topk <int>`: top-k, default 20.
- `--seed <uint>`: sampling seed, default 42.
- `--print-tokens`: print `PROMPT_TOKENS:` and `GEN_TOKENS:` to stderr.
- `--dump-logits <path>`: write the fp32 logits after the prompt to a file.
- `--serve-stdio`: serve requests on stdin/stdout.
- `--profile`: print time per operation for prefill and decode to stderr.
- `--no-gpu`: run prompt processing on the CPU only.
- `-h`, `--help`: show the help.

Output: generated text on stdout; `[asm-llm] prefill: ...` and `[asm-llm] decode : ...` timing lines on stderr. Generation stops at a stop id (150001, 150003, 150005, 150018), at `-n`, or at the context end.

## How it works

### Model

- 49 layers, hidden size 2048, vocabulary 150144; constants in `src/defs.h`, source of truth `models/flint/config.json`.
- Attention: 32 query heads, 4 key/value heads, head size 128, per-head q/k RMSNorm, a learned softmax sink per head (`softmax_offset`).
- 14 full-attention layers without RoPE (0, 1, 5, 9, ..., 45, 48; `FULL_LAYER_MASK`), 35 sliding-window layers of 513 positions with RoPE (theta 10000, half-split).
- Layers 0 and 1: dense MLP of width 6144. Layers 2..48: MoE with 256 experts of width 512, 6 per token, sigmoid router with normalized top-6 weights, plus a shared expert of width 1024.
- Weights: MLX affine quantization, group size 64 along the input, `w = q * scale + bias` with BF16 scales and biases; 4-bit for projections, experts and `lm_head`, 8-bit for `embed_tokens`; norms and router BF16.
- Chat format: `<|system|>`, `<|developer|>`, `<|user|>`, `<|assistant|>`, `<|observation|><tool_response>...</tool_response>`, no separators; reasoning in `<think>...</think>`; tool calls as `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`.

### CPU path

- `src/load.S` maps the 5 shards read-only, resolves 1751 tensors by name in the JSON headers, checks every byte length, expands norms and RoPE frequencies to fp32, and carves one anonymous arena (activations, caches, per-thread scratch).
- `src/matmul4.S`: `matmul4_prep` quantizes an activation vector to int8 per group of 64; `matmul4_rows` and `matmul4_rows_batch` multiply 4-bit rows with `usdot` (i8mm); `embed_row8`, `dot_bf16_rows`, `f32_to_f16`.
- `src/attn.S`: `attn_block` works on one key/value head with its 8 query heads over a key range of the fp16 cache; `attn_merge` combines the partial softmax results.
- `src/math.S`: RMSNorm, SiLU-multiply, sigmoid, RoPE, `top6`; `src/sample.S`: `sample_token`, `apply_penalties`, `apply_mask`, `top_logprobs`.
- `src/threads.S`: pool of `pthread` workers at QoS user-interactive; `pool_run` hands out chunks, workers spin then sleep on `os_sync_wait_on_address`.
- `src/model.S`: the prompt is processed in blocks (`model_block_len`); a CPU block holds `MAX_BLOCK` 8 tokens, 4..7 when fewer remain, single tokens below `MIN_BLOCK` 4.
- Caches are fp16. Full layers: `[layer][kv_head][ctx][128]` for keys and values. Sliding layers: a ring of `SLIDE_SLOTS` 1026 slots per head; position `pos` is written to slots `pos % 513` and `pos % 513 + 513`, so the 513-position window is always contiguous.

### GPU path

- `src/gpu.S` calls Metal through the Objective-C runtime (`sel_registerName`, `objc_msgSend`, `objc_getClass`): `MTLCreateSystemDefaultDevice`, a command queue, an `MTLResidencySet` holding every wrapped buffer.
- `src/gpu.metal` is embedded with `.incbin` and compiled at startup with `newLibraryWithSource:options:error:`; four pipelines:
  - `mm`: 4-bit matrix times a block of tokens, tiles of 64 rows by 32 tokens with `simdgroup_matrix` multiply-accumulate;
  - `mv`: 4-bit matrix times one vector, used when a dispatch has one token (`MV_MAX_BATCH` 1);
  - `attn`: attention of a block over the cached prefix plus the block itself, full or sliding window, with the sink;
  - `rt`: BF16 router scores for 256 experts.
- Zero copy: the 5 shards and the arena range from the full-layer key cache to the end of the arena (all caches) are wrapped with `newBufferWithBytesNoCopy:length:options:deallocator:`; `gpu_alloc` maps one page-aligned region for the block activations, sized for `GPU_MAX_BLOCK` tokens, and wraps it too. `model_gpu_init` then touches every page of the shards.
- Each stage is one command buffer with a concurrent encoder (`gpu_begin`), then `gpu_commit_wait` (commit, `waitUntilCompleted`, error check).
- A prompt block goes to the GPU when at least `GPU_MIN_BLOCK` 32 tokens remain; it holds up to `GPU_MAX_BLOCK` 2048 tokens.
- Per layer on the GPU: Q/K/V projections; attention; O projection; dense gate/up and down; router scores; expert gate/up and down per expert over the tokens routed to it; shared expert gate/up and down.
- Per layer on the CPU (thread pool): RMSNorms; q/k norm and RoPE; fp16 cache stores; residual adds; top-6 selection; grouping and gathering tokens by expert; SiLU-multiply; weighted expert sum. Embedding, final norm and `lm_head` also run on the CPU.
- Fallback: when `gpu_init` fails (no device, compile or pipeline error, a buffer that cannot be wrapped) it prints `gpu: ...` to stderr and prefill stays on the CPU. `--no-gpu` skips GPU setup.
- Decode (one token per step) always runs on the CPU path.

## Serve protocol

`src/serve.S`, used by `server/server.mjs` with `--serve-stdio -m <model dir>`.

- Startup: the engine loads the model and writes `R`.
- Request: `G <prompt_bytes> <max_tokens> <temp> <top_p> <top_k> <seed> <presence> <frequency> <logprobs> <masked>` then `prompt_bytes` bytes of prompt text; `logprobs` is -1 (off) or 0..20; `masked` is 0 or 1.
- `P <prompt_tokens> <cached_tokens>` after tokenization.
- With `masked` 1, before every sampling step: `N`; the reply is `M <n>` followed by `n` bytes (`n` 18768, bit `id % 8` of byte `id / 8` set when allowed; `n` 0 repeats the previous mask), or any other line such as `C`, which cancels.
- `T <id> <n> <logprob>` then `n` bytes per generated token that is not a stop id; with `logprobs` k above 0, k lines `A <id> <n> <logprob>` plus bytes follow, in descending logprob order.
- `E <stop_id> <prompt_tokens> <cached_tokens> <gen_tokens> <prefill_ms> <decode_ms>`; `stop_id` is 0 at `max_tokens` or the context end, -1 after a cancel.
- `X <message>` on an error: `bad request line`, `prompt does not fit the context`, `empty prompt`.
- Sampling step order: logits, presence and frequency penalties over this request's tokens, mask, log-softmax for logprobs, `sample_token`.
- Cancel: `SIGUSR1`; checked between prefill blocks and between decode steps.
- Prefix reuse: the engine keeps the last token list, the caches and a copy of the 35 sliding caches taken at the end of the prompt; a new prompt continues from the kept list, restores the sliding copy when it only shares the kept prompt, or starts at position 0.
- EOF on stdin ends the engine.

## HTTP server

- Node standard library only; listens on `127.0.0.1`, port `PORT` or 11600; one engine child (`ENGINE` or `build/asm-llm`, model `MODEL` or `models/flint`); requests run one at a time.
- `GET /v1/models`: one model `flint`.
- `POST /v1/chat/completions`: `messages`, `tools`, `tool_choice` (`auto`, `none`, `required`, a named function), `response_format` (`text`, `json_object`, `json_schema`), `stream`, `stream_options.include_usage`, `max_tokens` or `max_completion_tokens` (default 4096), `n` (1..128), `temperature`, `top_p`, `top_k`, `seed`, `presence_penalty`, `frequency_penalty`, `stop` (a string or up to 4), `logprobs`, `top_logprobs` (0..20).
- `POST /v1/completions`: raw `prompt`, never masked; same sampling fields, `stop`, `stream`, `n`.
- Output: `reasoning_content` from `<think>`, `tool_calls` with `id` `call_...` and JSON-string `arguments`, `content` for the rest; `finish_reason` `tool_calls`, `length` or `stop`; `usage` with `prompt_tokens_details.cached_tokens`; SSE chunks end with `data: [DONE]`.
- Cancel on client disconnect or a `stop` match: `SIGUSR1` to the engine and `C` to a pending `N`.
- Errors: 400 with an OpenAI error object for bad input, 404 for an unknown route.
- Constrained decoding (`server/grammar.mjs`, `loadVocab`, `createMatcher`): every chat completion is masked token by token. One assistant turn is optional `<think>` text, then text or JSON (`response_format`), then a stop token or one or more tool calls ending with `<|observation|>`, per `tool_choice`. Tool names and unused argument keys must spell exactly; tools with `strict: true` get JSON values checked against the property schema and `</tool_call>` only after all `required` keys. Schema keywords: `type`, `properties`, `required`, `items`, `enum`, `const`, `anyOf`, `description`, `title`, `additionalProperties`. Masks are memoized per automaton state.
- `GRAMMAR=off`: chat completions are sent unmasked; `tool_choice` `required` or a named function and `response_format` other than `text` return 400.

## Checks

- `make check` (`scripts/check.sh`) runs 13 steps, each reported as `ok` or `FAIL`: `make test`, `make loadtest`, `make toktest`, `make pretoktest`, `node server/grammar-test.mjs`, `node server/server-test.mjs`, `make servetest`, `make gputest`, `build/forward_driver` on fixtures 01 and 02, `long-5000` and `long-2050` (a prompt of that many tokens with and without the GPU, same argmax and logit cosine at least 0.9999), and `tests/e2e_test.mjs` against a live server on a free port.
- `make test`: `tests/test_matmul4.c`, `tests/test_math.c` (kernels against C references).
- `make loadtest`: `tests/load_driver.c`, loads all tensors.
- `make toktest`: `tests/tok_driver.c` on every `tests/fixtures/tok/*.txt`, output compared with the `.ids` file.
- `make pretoktest`: `tests/pretok_test.sh`, `src/pretok.S` against `tools/pretok_ref.mjs`.
- `make forwardtest`: `tests/forward_driver.c` on fixture 01; prints relative L2 error per layer tap, logit cosine and argmax, and the GPU stage split.
- `make servetest`: `tests/serve_test.mjs` through `tests/serve_driver.c` (greedy output, prefix restore and extend, mask stop and repeat, logprobs).
- `make gputest`: `tests/gpu_driver.c`, each Metal kernel against the CPU kernels and exact results.
- `server/server-test.mjs` runs the server with `server/fake-engine.mjs` and `GRAMMAR=off`.
- `tests/fixtures/` (produced from the `rec` runtime with fp32 activations and an unquantized cache):
  - `tok/`: 20 texts and their token ids;
  - `render/`: 6 chat requests and their rendered prompts;
  - `gen/`: prompts of 14, 300 and 2000 tokens with ids, fp32 logits at the last prompt position, greedy ids and text;
  - `layers/`: residual stream at the last prompt position of `gen/02` and `gen/03` after the embedding, layers 0, 1, 2, 5, 48 and the final norm;
  - `tools/`: one request with 2 tools, its rendered prompt and ids, the greedy completion ids and text (reasoning, content, one `get_weather` call).

## Use with opencode

- Copy `opencode.jsonc` next to the project opencode should work on, or use it in place; `<path>` is where the copy lives.
- Start the server first (`scripts/prepare.sh --serve`), then:

```sh
OPENCODE_CONFIG=<path>/flint/opencode.jsonc opencode -m asm/flint
```

- `providers.asm`: an OpenAI-compatible provider named `asm` with `baseURL` `http://127.0.0.1:11600/v1`; `apiKey` is a placeholder, the server does not check it. Change the port in `baseURL` when `PORT` is not 11600.
- `models.flint`: the model `flint`, selected as `asm/flint`; `limit.context` 32768 (the engine's default context, which the server uses), `limit.output` 8192, `body.max_completion_tokens` 8192 sent with every request, `capabilities.tools` true (tool calls go through the constrained decoder).
- Checked with opencode v2.1.4 on one file-reading task only.

## Measured numbers

Apple M4 Pro, 48 GB, High Power mode, 10 threads, measured 2026-12-02.

- Engine prefill, 300-token prompt: 569-577 ms (527 tok/s).
- Engine prefill, 2000-token prompt: 2.39 s (838 tok/s).
- Engine decode: 114.2-114.5 tok/s.
- CPU only (`--no-gpu`): prefill 141.6 tok/s, decode 111.8 tok/s.
- Low Power mode: about 40 tok/s decode, CPU only (measured 2026-12-01).
- `make check`: 13 of 13 steps ok.

Over HTTP, this server against the vendor runtime `rec serve`, one `make bench` run:

- 300-token chat: first token 829 vs 625 ms, decode 114.7 vs 141.3 tok/s, total 1937 vs 1523 ms.
- 2000-token chat: first token 2630 vs 2489 ms, decode 103.6 vs 133.5 tok/s, total 3856 vs 3440 ms.
- Tool call: first token 729 vs 543 ms, decode 109.7 vs 151.2 tok/s; 79 vs 65 generated tokens, the least comparable case.
- The engine prefills 300 tokens in 579 ms but the first token over HTTP arrives after 829 ms: about 250 ms is server-side.
- `rec serve` numbers vary between days: 300-token first token 915 ms on 2026-12-01, 625 ms on 2026-12-02.

## Limits and not tested

- Cancel inside a GPU prompt block is checked once per layer (26 ms measured on an 1828-token prompt).
- Prompts above one GPU block of 2048 tokens run as several blocks; logits drift slightly more after a GPU-to-GPU block boundary (1 - cosine 4.4e-7 at 2048 tokens, 1.8e-5 at 4096), cause not explained.
- GPU path checked at context sizes 65536, 131072 and 262144 (it stays on); output quality at those sizes not checked.
- GPU path in Low Power mode.
- Expert-routing tie margin checked on two reference prompts only.
- Output quality checked on three reference prompts and one tool-call fixture.
- An all-zero constraint mask makes the engine sample token 0.

## Open work

- Decode: the CPU path is at its ceiling near 115 tok/s; reaching `rec serve` needs a fused GPU decode pass, not started. See [docs/experiments-cpu.md](docs/experiments-cpu.md) and [docs/experiments-gpu.md](docs/experiments-gpu.md).
- About 250 ms of server-side time before the first token over HTTP.
- An error instead of token 0 on an empty mask.
- GPU kernels that poll CPU-written flags or loop without a bound are forbidden; see `RISKS.md` section GPU.

## Directory layout

- `Makefile`: build, test and run targets.
- `RISKS.md`: known failure modes. `docs/`: experiment records. `opencode.jsonc`: opencode provider config.
- `models/flint/`: model files and `tokenizer.bin` (not in the repository).
- `build/`: objects, `asm-llm`, test binaries.
- `src/defs.h`: model constants, `g_ctx` and layer record offsets, block sizes.
- `src/main.S`: command line, prompt mode, timing lines.
- `src/load.S`: shard mapping, tensor lookup, arena.
- `src/model.S`: forward pass, CPU block path, GPU block driver `gpu_layers`, `model_gpu_init`.
- `src/matmul4.S`: 4-bit and 8-bit matrix kernels, activation quantization.
- `src/attn.S`: CPU attention over the fp16 cache.
- `src/math.S`: vector math, RoPE, `top6`.
- `src/sample.S`: sampling, penalties, mask, top logprobs.
- `src/threads.S`: worker pool.
- `src/prof.S`: `--profile` timers.
- `src/gpu.S`: Metal host through the Objective-C runtime.
- `src/gpu.metal`: kernels `mm`, `mv`, `attn`, `rt`.
- `src/serve.S`: stdin/stdout serve protocol.
- `src/tokenizer.S`: BPE encoder over `tokenizer.bin`.
- `src/pretok.S`: pre-tokenizer splits.
- `src/unicode_tables.S`: generated Unicode class ranges.
- `server/`: `server.mjs` (HTTP), `grammar.mjs` (constraints), `grammar-test.mjs`, `server-test.mjs`, `fake-engine.mjs`.
- `scripts/`: `prepare.sh`, `download.sh`, `run.sh`, `serve.sh`, `check.sh`, `bench.sh`.
- `tests/`: C drivers and Node tests listed under Checks, `logitcmp.c`, `fixtures/`.
- `tools/`: `tokidx.mjs` (tokenizer index), `gen_unicode.mjs` (Unicode tables), `pretok_ref.mjs` (reference pre-tokenizer).
