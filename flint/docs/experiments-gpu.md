# GPU experiments

Record of what was tried on the GPU (Metal) path, with numbers, and whether it was kept.

Unless noted: Apple M4 Pro, 48 GB, High Power mode, 10 CPU threads. The GPU runs prompt processing only; decode stays on the CPU.

## Current state (2026-12-02)

- Engine prefill: 300-token prompt 569-577 ms (527 tok/s); 2000-token prompt 2.39 s (838 tok/s).
- Engine decode (CPU): 114.2-114.5 tok/s.
- `rec serve` decodes at 133.5-151.2 tok/s over HTTP; its approach is summarized at the end.

## Memory bandwidth

Streaming the output-head matrix:

- CPU alone: 214 GB/s.
- GPU alone: 226 GB/s; 135 GB/s as one un-amortized dispatch.
- CPU and GPU together: 256 GB/s.
- Conclusion: one shared memory-bandwidth budget; running CPU and GPU products side by side does not add their rates.

## Metal host costs

- Metal accepts the read-only file-backed mmap of a weight shard through `newBufferWithBytesNoCopy`: a 4.75 GB shard wrapped in 0.16 ms, no copy.
- Shader compile: 85 ms.
- One command buffer commit and wait: about 105 us; extra dispatches inside one command buffer: about 1 us each.
- 300 separate committed buffers: 6.8 ms; with a wait after each: 32 ms.
- Consequence: one command buffer per stage, many dispatches per buffer.

## Probe kernels

ns per (row x input), in_dim 2048:

- 1 input: 38.8 on the GPU vs 5.3 on the CPU; decode stays on the CPU.
- 16 inputs: 4.50.
- 64 inputs: 1.52.
- 256 inputs: 1.07, with half-precision tiles (error 2e-4, overflow above 65504).
- Routed experts: 5.0-5.5 at 64-256 inputs.

## Assembly Metal host

- `src/gpu.S` drives Metal through `objc_msgSend`; the shader source `src/gpu.metal` is embedded with `.incbin` and compiled at run time.
- Float tiles: 2.44 ns at 64 inputs, 1.58 at 256.
- Init: 113.8 ms on the first run, 17.1 ms with a warm shader cache.

## GPU prefill, matrix products only

- Prefill 141.7 -> 304.8 tok/s on 300 tokens; 149.9 -> 424.0 on 2000.
- Required:
  - Weights mapped `MAP_SHARED`. With `MAP_PRIVATE` each layer's first GPU stage cost about 190 ms and startup took 6-10 s.
  - A Metal residency set holding every wrapped buffer: -270 ms.
  - Touching every weight page at startup; otherwise decode fell to 86 tok/s after a GPU prefill.
- Minimum block 32 tokens (`GPU_MIN_BLOCK`). GPU vs CPU tok/s: 88 vs 81 at 24 tokens, 130 vs 96 at 32, 143 vs 103 at 48, 166 vs 111 at 64.
- Maximum block 2048 tokens (`GPU_MAX_BLOCK`): 2048 beat 1024 (423 vs 385 tok/s).

## Attention on the GPU

- One threadgroup per 8 tokens x key/value head, 64-key fp16 tiles, online softmax (kernel `attn`).
- Attention stage 1106 -> 280 ms at 2000 tokens.
- Prefill 424 -> 518 tok/s. Kept.

## Matrix kernel rewrite

- The tile holds raw 4-bit values minus 8 as half (exact); scale and bias are applied once per group; inputs and accumulators are float; 64x32 tiles; empty sub-tiles are skipped (kernel `mm`).
- 0.909 ns per (row x input) at 256 inputs.
- Matrix stages 2892 -> 1818 ms.
- Prefill 517.9 -> 718.1 tok/s on 2000 tokens; 314.1 -> 470.8 on 300. Kept.
- Rejected:
  - Half-precision inputs: 0.1 s faster, but layer-5 error 2.84e-3, above the 2e-3 limit.
  - A hi+lo half split of the inputs.
  - 128x64 tiles.
  - One dispatch for all 256 experts: 831 vs 781 ms.

## Router product on the GPU

- Router scores for 256 experts on the GPU (kernel `rt`): stage 519 -> 97 ms.
- Prefill 719 -> 838 tok/s.
- Where the 6th and 7th router scores are closer than 2^-8 (3.3-4.0% of tokens), the token is recomputed on the CPU so expert selections match the CPU path exactly.

## Hardening

- Cancel inside a GPU block: checked after every layer; stops within one layer (26 ms measured on an 1828-token prompt).
- 5000-token prompt with and without the GPU: logits cosine 0.99998, same top token; 6.4 s vs 34.2 s. `make check` runs this as `long-5000` and `long-2050`.
- GPU path stays on at context sizes 65536, 131072 and 262144.
- Logits drift slightly more after a GPU-to-GPU block boundary: 1 - cosine 4.4e-7 at 2048 tokens, 1.8e-5 at 4096. Cause not explained.

## Failed and forbidden: persistent polling kernel

- Tried: a long-running kernel polling a job flag in shared memory, fed by the CPU.
- The kernel never observed values the CPU wrote after the dispatch started and never received its stop signal. It survived `kill -9` of its process, held the GPU at 100% and required a reboot.
- No throughput number was obtained.
- Rule: every kernel loop has a fixed bound; no kernel waits on CPU-written memory. See [../RISKS.md](../RISKS.md), section GPU.

## How the vendor runtime gets its speed

From reading the `rec` source; ideas only, its package carries no license.

- Decode is one persistent GPU kernel that runs all layers, the output head and sampling, 8 tokens per launch.
- Thread groups coordinate through spin barriers in device memory.
- About 199 GB/s effective, 88% of GPU peak.
- It reads the same bytes per token as this engine.
- Prefill runs in 2048-token chunks with tokens sorted by expert.
