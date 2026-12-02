# llm.asm-macos

Native AArch64 assembly LLM inference engines for Apple Silicon macOS: Qwen3-0.6B Q8_0 and Flint int4 MoE.

The repository holds two engines:

- Qwen3-0.6B Q8_0: at the repository root, described in the rest of this README.
- Flint: under [`flint/`](flint/README.md).
  - Inference engine and OpenAI-compatible server for Flint ([`RecursiveSI/flint-int4`](https://huggingface.co/RecursiveSI/flint-int4), 49-layer MoE, 22.6 GB of 4-bit MLX weights read in place).
  - Assembly CPU path for decode, Metal kernels driven from assembly for prompt processing, Node server with constrained decoding for tool calls and JSON.
  - Apple M4 Pro, High Power: prefill 527 tok/s on 300 tokens and 838 tok/s on 2000 tokens, decode about 114 tok/s.

# Qwen3-0.6B in native AArch64 assembly on macOS

Native macOS port of Phase 01 of [llm.asm](https://github.com/alesha-pro/llm.asm) (`01-qwen3-inference`).

`build/asm-llm` is a Qwen3-0.6B Q8_0 inference engine written in AArch64 assembly, a native Mach-O arm64 binary for Apple Silicon. It is multi-threaded, processes the prompt in blocks of up to 64 tokens, decodes greedy or with temperature sampling, has `--think`, an interactive `--chat` with a kept KV cache, and a per-operation profiler (`--profile`).

## Requirements

- Apple Silicon Mac, native arm64 shell, CPU features FEAT_DotProd, FEAT_FP16, FEAT_I8MM
- `clang`, `make`, `lldb` (Command Line Tools) and `curl`
- `models/Qwen3-0.6B-Q8_0.gguf`, 639,446,688 bytes, from `Qwen/Qwen3-0.6B-GGUF`
- `uv`, only for the llama.cpp comparison

## Quick start

- `scripts/prepare.sh --download` checks the machine, downloads the GGUF and converts it.
- `make` builds `build/asm-llm`.
- `scripts/run.sh` answers one prompt, `scripts/run.sh chat` starts the chat.

## Scripts

- `scripts/prepare.sh`: prints one `ok` or `MISSING` line per item (macOS, arm64, CPU features, tools, GGUF, converted `.asmbin`) and exits non-zero when anything is missing. With `--download` it downloads the GGUF when it is missing or has the wrong size. When the `.asmbin` is missing and the GGUF is present, it runs `make convert`.
- `scripts/run.sh`: answers one prompt and exits. Defaults: the prompt `Explain how a CPU cache works in 3 concise sentences.`, 128 new tokens, one thread per P-core.
- `scripts/run.sh chat`: interactive chat (`--chat`) with `-n 4096`, so an answer is limited only by the context.
- Both forms of `run.sh` read `MODEL`, `N` and `T` from the environment (the one-shot form also `PROMPT`) and pass every further argument to the engine: `PROMPT="Hi" N=16 scripts/run.sh --temp 0.7 --seed 7`, `T=4 scripts/run.sh chat --think -c 4096`.
- `scripts/speed_test.sh`: builds and runs the memory bandwidth probe `build/bwprobe` (`tools/bwprobe.c`), saves the output to `build/speed_test.txt` and prints the decode ceiling in tok/s (peak GB/s divided by the `.asmbin` size). It takes about 20 seconds. `make bwprobe` runs the probe without the summary.
- `scripts/bench.sh` or `make bench`: runs the bandwidth probe once, then runs the engine `RUNS` times per thread count in rotation and prints median decode and prefill tok/s, the GB/s of weights and the share of the probe and of the ceiling. Variables: `THREADS` (default `1 4 14`), `RUNS` (5), `N` (256), `PROMPT`, `MODEL`, `CEILING_GBS` (244.46).
- `scripts/compare_llamacpp.sh`: runs `build/asm-llm` and llama.cpp CPU on a short prompt and on `tests/long_prompt.txt` and prints median prefill and decode tok/s per thread count. Variables: `THREADS` (default `1 4 14`), `RUNS` (3), `N` (128).
- `scripts/llamacpp_baseline.py`: the llama.cpp side, `llama-cpp-python` through `uv run`: same chat template, greedy, one warm-up run. Flags: `--model`, `--prompt`, `-n`, `--configs` (for example `cpu:1,cpu:4,cpu:14`; `metal:10` runs on the GPU).

## Convert the model

- `make convert` builds `build/gguf2asmbin` from `tools/gguf2asmbin.c` and writes `models/qwen3-0.6b-q8_0.asmbin` (643,469,504 bytes) from `models/Qwen3-0.6B-Q8_0.gguf`. It takes about 3 seconds.
- The weights are not quantized again: every Q8_0 block of the GGUF (fp16 scale, 32 int8) is copied, only regrouped per row as all int8 values followed by all scales.
- After writing, the converter reads the new file back and compares it with the GGUF: every Q8_0 row dequantized bit-exact, every norm vector, the tokenizer section and the header byte-exact. On a mismatch it deletes the file and exits non-zero.
- `build/gguf2asmbin --verify models/Qwen3-0.6B-Q8_0.gguf models/qwen3-0.6b-q8_0.asmbin` repeats the comparison on an existing file.
- It accepts only this model family: GGUF v3, architecture `qwen3`, tied embeddings, GPT-2 style BPE tokenizer, the expected tensor names, types and shapes.

## Build

- `make` builds `build/asm-llm` from `src/main.S`, `src/model.S`, `src/attn.S`, `src/threads.S`, `src/tokenizer.S`, `src/matmul.S`, `src/math.S`, `src/sample.S` and `src/prof.S`; clang is the assembler and the linker. The binary is stripped.
- libSystem is used only outside the hot loops: files and `mmap`, pthreads, `os_sync_wait_on_address`, `strtol`, `strtof`, `getline`, `dprintf`, and `pow`, `cos`, `sin` for the RoPE table.
- `make debug` rebuilds with `-g` and without stripping; `make -B` goes back to the stripped build.
- `make clean` removes `build/`.
- Without the script: `build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin -p "Hi" -n 16`.

## Flags

- `-m <model.asmbin>`: model file, required.
- `-p <prompt>`: prompt text, default `Hello!`. With `--chat` it is answered as the first turn.
- `-n <count>`: at most this many new tokens per answer, default 128.
- `-t <threads>`: default `hw.perflevel0.physicalcpu` (10 here), at most 64.
- `-c <tokens>`: context length, which is the size of the KV cache; default 2048, at most the 4096 of the model.
- `--chat`: multi-turn chat on stdin.
- `--think`: leaves the empty think block out of the template, so the model writes its reasoning between `<think>` and `</think>` before the answer.
- `--raw`: no chat template, the prompt is encoded as it is.
- `--tokens <csv>`: exact token ids instead of a prompt; one-shot only, ignored with `--chat`.
- `--temp <float>`: temperature; 0 (default) or less means greedy.
- `--topp <float>`: cut-off for sampling, default 0.95; used only when `--temp` is above 0.
- `--seed <uint>`: seed of the random generator, default 42; 0 is replaced by 1.
- `--print-tokens`: `PROMPT_TOKENS:` and `GEN_TOKENS:` as csv on stderr.
- `--dump-logits <path>`: the fp32 logits after prefill (151,936 values); with `--chat` the file is rewritten every turn.
- `--profile`: time per operation for prefill and decode on stderr.
- `--prefill-block <n>`: prompt tokens per forward pass, 1 to 64, default 64. The text, the token ids and the logits are the same for every value.
- `-h`, `--help`: the usage text.

## Output and template

- The answer goes to stdout, token by token. On stderr: `[asm-llm] prefill: N tok in X ms (Y tok/s)` and `[asm-llm] decode : N tok in X ms (Y tok/s, threads=T)`. The decode rate is the number of forward passes after the first generated token divided by their time.
- Exit code 1 with `error: ...` or the usage text on a bad argument, model or prompt.
- Template: `<|im_start|>user\n`, the text, `<|im_end|>\n<|im_start|>assistant\n`, then the empty think block `<think>\n\n</think>\n\n`. `--think` leaves the think block out.
- Generation stops at `<|im_end|>`, `<|endoftext|>`, `-n` or the context length.

## Sampling

- Greedy decoding (the default) takes the first largest logit.
- With `--temp` above 0 (`src/sample.S`): logits times 1/temp, softmax, one uniform number u with 24 bits from xorshift64* (shifts 12, 25, 27, multiplier 0x2545F4914F6CDD1D). Tokens with a probability below `max probability * (1 - topp)` are dropped, and the first token at which the running sum of the kept probabilities reaches `u * kept sum` is returned. With `1 - topp` at or below 1e-5 nothing is dropped.
- So `--topp` is a cut relative to the most likely token, not a nucleus over sorted probabilities.
- The sampler runs on the main thread in index order, so one seed gives the same text for every `-t`.
- Cost: 0.18 ms per token. At `-t 4`, 128 tokens, `--temp 0.7 --topp 0.9` decodes at 283.86 tok/s against 298.19 tok/s for greedy.

## Chat

- Every line on stdin is one user turn (any length; blanks at both ends are removed, empty lines are skipped). The prompt `asm-llm> ` and all status lines go to stderr, only the answers go to stdout.
- A turn is wrapped in the template and its tokens are appended at the current position of the KV cache, so earlier turns are not computed again.
- Commands: `/clear`, `/new`, `/reset` forget the history (`[chat] history cleared (ctx=0/N)`); `/think` and `/nothink` switch the think mode for the next turns (`[mode] think=1`); `/quit`, `/exit`, `exit` or the end of input (Ctrl-D) leave with exit code 0.
- After each answer the decode line ends with `ctx=X/N`: X positions of the KV cache are used, N is `-c`.
- Full context: when the used positions plus the new turn plus 64 tokens of room reach N, the engine prints `[chat] context full, resetting KV-cache` and answers the turn with an empty history. A single turn with more tokens than the context prints `error: the prompt has more tokens than the context (-c)` and is skipped.
- While it waits for a line the process uses 0.0 % CPU: the main thread is blocked in `read`, the workers sleep.
- Checked: the 16 tokens of turn 2 of a two-turn chat are equal to those of one pass over the 75 tokens of the whole conversation given with `--tokens`.

## Debug

- `make debug`, then `lldb build/asm-llm -- -m models/qwen3-0.6b-q8_0.asmbin -p Hi -n 2 -t 1 --temp 0.7` stops on symbols and shows `.S` lines; `-t 1` keeps all work on the main thread.
- Useful lldb commands: `breakpoint set -n model_forward` (or `sample_top_p`, `run_tokens`, `tok_build_prompt`, `matmul_q8_rows`), `breakpoint set -f main.S -l 300` for a place without a symbol (labels that start with `L` are not symbols), `register read x0 x1 x2 s0`, `register read -f float32[] v0`, `memory read -f f32 -c 16 $x0`, `bt`, `si`.
- Numbers instead of a debugger: `--print-tokens` shows the token ids, `--dump-logits a.bin` writes the logits, `build/logitcmp a.bin b.bin` compares two dumps, `tests/parity.sh "<prompt>"` compares the engine with the C reference.
- A call tree of a long run: `sample asm-llm 5 -file build/sample.txt` while `N=1500 scripts/run.sh` runs in another terminal; it works on the stripped build and shows `model_forward`, `pool_run` and `matmul_q8_rows`.

## Profile

- `scripts/run.sh --profile` or `scripts/run.sh chat --profile` prints one block for prefill and one for decode per run or per chat turn: total time, then per operation the time, its share, the number of calls, the time the main thread waited for the pool, and GB/s for the matmuls.
- Time comes from `cntvct_el0` (1 GHz here); `prof_lap` in `src/prof.S` gives the time since the previous lap to one operation. GB/s of a matmul is its weight bytes divided by its whole time, activation quantization and waiting included.
- When the flag is off the cost is not measurable: 289.87 tok/s without the profiler code and 289.77 tok/s with it at `-t 10`.

Decode of 256 tokens at `-t 4`, prompt of 30 tokens:

```
[asm-llm] profile decode: 894.76 ms, of it 39.14 ms main thread waiting for the pool after its own share
  embed              0.07 ms,  0.01 %, 255 calls, pool wait 0.00 ms
  rope table         0.14 ms,  0.02 %, 255 calls, pool wait 0.00 ms
  rmsnorm            4.06 ms,  0.45 %, 14280 calls, pool wait 0.00 ms
  qkv              151.64 ms, 16.95 %, 7140 calls, pool wait 9.53 ms, 209.84 GB/s
  qk-norm+rope       4.49 ms,  0.50 %, 7140 calls, pool wait 0.00 ms
  kv store          10.89 ms,  1.22 %, 7140 calls, pool wait 0.00 ms
  attention         90.62 ms, 10.13 %, 7140 calls, pool wait 5.81 ms
  o_proj            82.70 ms,  9.24 %, 7140 calls, pool wait 6.41 ms, 192.39 GB/s
  residual           2.24 ms,  0.25 %, 14280 calls, pool wait 0.00 ms
  gate+up          222.58 ms, 24.88 %, 7140 calls, pool wait 8.15 ms, 214.44 GB/s
  silu              10.66 ms,  1.19 %, 7140 calls, pool wait 0.00 ms
  down             123.95 ms, 13.85 %, 7140 calls, pool wait 8.52 ms, 192.54 GB/s
  final norm         0.08 ms,  0.01 %, 255 calls, pool wait 0.00 ms
  lm_head          187.65 ms, 20.97 %, 255 calls, pool wait 0.72 ms, 224.63 GB/s
  sampling           1.69 ms,  0.19 %, 256 calls, pool wait 0.00 ms
  output             1.30 ms,  0.15 %, 256 calls, pool wait 0.00 ms
```

- Decode: the five matmuls are 86 % of the time, attention about 10 %.
- Prefill of a 238-token prompt at `-t 4`: the four layer matmuls are 83 % of the time and read the weights at 7.5 GB/s, attention is 12 %; the block prefill is limited by computation, not by memory.

## Tests

### make test

- Assembles the kernels, builds `build/test_kernels` from `tests/test_kernels.c` and runs it: 18 `ok` lines, exit code non-zero when any check fails.
- Every kernel is compared with a double-precision C reference on random data (fixed seed) and on zeros, all-equal, huge (1e15), tiny (1e-20) and negative inputs.
- Max error against the bound: exp 2.1e-7, softmax 6.5e-7, silu 3.0e-7, rmsnorm 2.0e-7, rope 1.1e-7, vec_add 6.0e-8, saxpy 5.9e-8, dot 2.9e-8 (bound 1e-6); matmul 1.4e-7 (bound 1e-5); dequant 0; quantize bit-exact with the C rule; matmul output bit-identical for 480 random splits of the row range.
- `matmul_q8_tokens`: 924 (K, token count, token) cases with K from 128 to 3072 and 2 to 64 tokens, max error 1.449e-07 (bound 1e-5), all bit-identical to `matmul_q8_rows`; 216 random splits of rows and pairs bit-identical.
- `sample_top_p`: 960 draws against a scalar C model of the rule: token, generator state and the whole probability buffer bit-identical.
- Size contract: `matmul_q8_tokens` and `pack_q8_pairs` need K as a multiple of 128 and take the tokens in pairs; `quantize_x_q8`, `matmul_q8_rows`, `dequant_row_q8` need K as a multiple of 32; `rmsnorm_f32`, `vec_add_f32`, `dot_f32`, `saxpy_f32` need n as a multiple of 16; `silu_mul_f32` a multiple of 4; `rope_apply_f32` a head_dim that is a multiple of 8; `softmax_f32` and `exp_f32` take any n.
- `matmul_q8_rows` on one thread over 256 MiB of weights: 83.7 GB/s at K=1024, 80.8 GB/s at K=2048, 73.2 GB/s at K=3072; a plain 128-bit read of the same buffer in the same run gave 97.6 GB/s.
- Other kernels, ns per call: quantize K=1024 98, dequant K=1024 54, rmsnorm n=1024 100, RoPE 16 heads x 128 99, vec_add n=1024 46, dot n=128 5.5, saxpy n=128 5.9, silu_mul n=3072 1303, softmax n=1024 482, exp n=1024 271.

### make parity

- `make ref` builds `build/ref` from `tests/ref.c`: one scalar, single-threaded C file that reads the same `.asmbin`, with the tokenizer, the chat template, the full forward pass with KV cache and greedy decoding. Flags: `-m`, `-p`, `-n`, `--act fp32|q8`, `--raw`, `--tokens <csv>`, `--print-tokens`, `--dump-logits <path>`.
- `--act q8` (default) quantizes activations per 32 values to int8 before each matmul, like the engine; `--act fp32` keeps activations in fp32.
- The float operations of `ref` have the order of the NEON kernels, so `ref` in q8 mode and `asm-llm` give bit-identical logits.
- `tests/parity.sh [prompt]` runs `ref` in q8 mode and `build/asm-llm --prefill-block 1` with the same prompt and 64 greedy tokens, then reports prompt-token equality, how many leading greedy tokens match, and max abs diff, mean abs diff and cosine of the last prefill logits (`tests/logitcmp.c`). It exits non-zero on any token difference, a logits max abs diff of 1e-3 or more, or a cosine of 0.9999 or less.
- `tests/parity.sh --block [prompt]` compares `build/asm-llm --prefill-block 1` with `build/asm-llm --prefill-block 64` in the same way and with the same limits.
- `make parity` runs both forms on the default prompt.
- Result on the default prompt and on `Hi`, both forms: prompt tokens equal (25 and 13), all greedy tokens equal (55 and 9), logits max abs diff 0, `parity: OK`.

### Determinism

- Text, token ids and dumped logits are byte-identical (`cmp`) for `-t 1`, `4` and `14`, and for `--prefill-block` 1, 2, 3, 5, 7, 8, 9, 63 and 64 (238-token prompt).
- `--temp 0.7 --topp 0.9 --seed 42`, 128 tokens: two runs byte-identical, `-t 1` and `-t 10` byte-identical.

## How it works

### Forward pass

- One code path: `model_forward` takes n token ids (1 to 64), the first position and n. Prompt tokens go through in blocks of up to 64 (`--prefill-block`), generated tokens one at a time.
- Per token: one embedding row, then per layer (28 layers) RMSNorm, one fused q+k+v matmul (4096 rows), QK-norm per head, RoPE, KV store into a `[layer][kv_head][position][128]` fp32 cache, attention, o_proj, RMSNorm, one fused gate+up matmul (6144 rows), SiLU, down; then the final norm and the LM head on the tied embedding (151,936 rows).
- Activations are quantized to int8 once per matmul. The matmul kernel `matmul_q8_rows` takes 2 weight rows per pass and 128 bytes per row per step.
- Attention takes 4 cached positions per pass.

### Threads

- The main thread is worker 0, `-t` minus 1 pthreads are created once, all with QoS user-interactive.
- A job is a function plus a number of units (matmul rows, attention heads or tokens). The units are split into one contiguous range per thread, so each thread reads one sequential stream of weights.
- A thread takes its range in 4 chunks (at most 1024 rows each); when its range is empty it takes chunks from the ranges of the other threads, so a slow or preempted core does not hold up the job.
- An idle worker polls the wake word 65,536 times with `yield`, then sleeps in `os_sync_wait_on_address`; the main thread calls `os_sync_wake_by_address_all` only when a worker sleeps.
- Every row and head is computed by one thread in a fixed order, so the output is byte-identical for any `-t`.

### Batched prefill

- Per layer the weights are read once for the whole block. Each token row is quantized with `quantize_x_q8`, then `pack_q8_pairs` writes two tokens side by side.
- `matmul_q8_tokens` (`src/matmul.S`): for 2 weight rows and 2 tokens one `smmla` (FEAT_I8MM) multiplies 16 weight bytes by 16 activation bytes into the 4 int32 sums.
- A pass over a chunk of rows takes 4 token pairs (8 tokens) with 16 fp32 accumulators in registers, so a block of 64 tokens is 8 passes over a chunk of rows.
- Every (row, token) result has the float operations of `matmul_q8_rows` in the same order, so the logits do not depend on `--prefill-block`.
- RMSNorm, quantization and packing, QK-norm with RoPE, the KV store, SiLU and the residual additions are pool jobs with one unit per token. Attention is one pool job with n times 16 units, one per (head, token).
- The final norm and the LM head run only for the last token of the last block.
- The model shape check wants dim, hidden and head_dim as multiples of 128; this model has 1024, 3072 and 128.

## Measured numbers

Apple M4 Pro, 10 P-cores + 4 E-cores, 48 GB, macOS 26.5.2, 2026-11-30, High Power mode (`pmset -g`: `powermode 2`).

### Memory bandwidth

`scripts/speed_test.sh`: the threads together read 32 GiB from a 1 GiB buffer with 128-bit loads, best of 3 runs, 1 GB = 1e9 bytes:

```
threads  1:   88.92 GB/s
threads  2:  161.34 GB/s
threads  3:  193.28 GB/s
threads  4:  227.30 GB/s
threads  5:  227.60 GB/s
threads  6:  236.13 GB/s
threads  7:  236.41 GB/s
threads  8:  237.50 GB/s
threads  9:  237.13 GB/s
threads 10:  238.43 GB/s
threads 11:  243.20 GB/s
threads 12:  244.41 GB/s
threads 13:  244.46 GB/s
threads 14:  242.89 GB/s
peak: 244.46 GB/s at 13 threads
decode ceiling, 643469504 bytes per token: 379.9 tok/s at peak, 138.2 tok/s on 1 thread
```

- The decode ceiling assumes one pass over all weights per token and nothing else, so it is an upper bound.

### Decode

`make bench`, 256 new tokens, median of 5 runs in rotation:

- `-t 1`: 98.19 tok/s = 63.2 GB/s of weights, 73 % of the probe in the same run (87.08 GB/s), 26 % of the ceiling
- `-t 4`: 275.32 tok/s = 177.2 GB/s of weights, 78 % of the probe (228.04 GB/s), 72 % of the ceiling
- `-t 14`: 253.77 tok/s = 163.3 GB/s of weights, 68 % of the probe (240.87 GB/s), 67 % of the ceiling

Other thread counts, 256 new tokens, median of 5 runs in rotation:

- `-t 5`: 280.68 tok/s
- `-t 6`: 302.01 tok/s
- `-t 7`: 292.71 tok/s
- `-t 8`: 311.70 tok/s
- `-t 9`: 298.32 tok/s
- `-t 10`: 308.71 tok/s, 81 % of the ceiling
- `-t 11`: 281.68 tok/s
- `-t 12`: 274.84 tok/s
- `-t 14`: 260.24 tok/s

- The E-cores make decode slower, so the default thread count is the number of P-cores.

### Prefill

238-token prompt, median of 5 runs in rotation, tok/s with `--prefill-block 64` and with `--prefill-block 1`:

- `-t 1`: 252.36 and 133.19
- `-t 4`: 925.19 and 370.07
- `-t 14`: 1786.08 and 303.68

### Compared with llama.cpp

`scripts/compare_llamacpp.sh`: same Q8_0 weights, same prompt tokens, greedy, 128 new tokens, median of 3 runs, llama.cpp CPU through `llama-cpp-python` 0.3.38, quiet machine. The short prompt is 25 tokens, the long prompt 238 tokens.

```
== short prompt, 128 new tokens, median of 3 runs
asm-llm   -t 1   prefill   198.74 tok/s  decode  103.97 tok/s  (25 prompt tokens)
llama.cpp -t 1   prefill   209.37 tok/s  decode   83.37 tok/s
asm-llm   -t 4   prefill   591.67 tok/s  decode  269.63 tok/s  (25 prompt tokens)
llama.cpp -t 4   prefill   716.32 tok/s  decode  168.05 tok/s
asm-llm   -t 14  prefill   966.46 tok/s  decode  272.76 tok/s  (25 prompt tokens)
llama.cpp -t 14  prefill   615.93 tok/s  decode  132.31 tok/s
== long prompt, 128 new tokens, median of 3 runs
asm-llm   -t 1   prefill   252.39 tok/s  decode   95.80 tok/s  (238 prompt tokens)
llama.cpp -t 1   prefill   219.00 tok/s  decode   73.74 tok/s
asm-llm   -t 4   prefill   930.36 tok/s  decode  267.85 tok/s  (238 prompt tokens)
llama.cpp -t 4   prefill   818.49 tok/s  decode  155.75 tok/s
asm-llm   -t 14  prefill  1819.92 tok/s  decode  253.72 tok/s  (238 prompt tokens)
llama.cpp -t 14  prefill  1019.17 tok/s  decode  102.49 tok/s
```

- Decode: asm-llm is 1.25x llama.cpp on 1 thread, 1.6 to 1.7x on 4 threads, 2.1 to 2.5x on 14 threads.
- Prefill on 238 tokens: 1.15x on 1 thread, 1.14x on 4, 1.79x on 14.
- Prefill on 25 tokens: llama.cpp is ahead on 1 and 4 threads (0.95x and 0.83x); one 64-token block is only partly filled.
