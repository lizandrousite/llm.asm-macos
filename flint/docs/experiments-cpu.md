# CPU experiments

Record of what was tried on the CPU path, with numbers, and whether it was kept.

Unless noted: Apple M4 Pro, 48 GB, High Power mode, 10 threads. Decode is one token per step on the CPU; prefill figures marked "CPU" are with `--no-gpu`.

## Current state (2026-12-02)

- Decode: 114.2-114.5 tok/s.
- CPU-only prefill: 141.6 tok/s; CPU-only decode: 111.8 tok/s.
- Conclusion: CPU decode is at its ceiling near 115 tok/s. The remaining gap to `rec serve` (133-151 tok/s decode) is a GPU decode question; see [experiments-gpu.md](experiments-gpu.md).

## Reference kernel

- Exact fp32 4-bit kernel: nibbles expanded to floats, then fp32 multiply-add.
- Logits cosine against an fp32 MLX reference: 1.000000 on the 14-token prompt, 0.999992 on 300 tokens, 0.999975 on 2000 tokens.
- Speed: 12-20 tok/s, measured in Low Power mode.
- Kept as the correctness reference; replaced by the integer kernel for speed.

## Cache precision

- fp16 key/value cache: layer-48 residual error 1.9e-2 against the fp32 reference.
- Rounding q to fp16 as well moves that error by 3.0e-2.
- Accepted: logits and greedy tokens match the reference.

## Integer kernel

- Tried: activations quantized to one int8 per group of 64, and per group of 32. Both kept logits cosine about 0.99998, but greedy output diverged at the 2nd token. Dropped.
- Kept: two int8 parts per input, the rounded value and the rounding residual scaled by 254 (about 15 bits of precision); 8 `usdot` (i8mm) per row per group. Code: `matmul4_prep`, `matmul4_rows` in `src/matmul4.S`.
- Single thread: 3.3 -> 20.8 GB/s.
- Decode: 19.1 -> 31.8 tok/s (Low Power mode, noisy).
- A later pass reached 31.5 GB/s single thread (details not recorded).

## Power mode and thread count

- Same binary: Low Power mode about 40 tok/s decode, High Power mode about 100 tok/s.
- `-t 10` (the P-core count) is best; `-t 11` and `-t 12` give 73-83 tok/s because work lands on efficiency cores.
- The engine default is `hw.perflevel0.physicalcpu`; `scripts/prepare.sh` warns when the power mode is not High Power.

## Decode profile at about 100 tok/s

10.5 ms per token:

- Expert gate+up products: 27%.
- q/k/v projections: 15%.
- Expert down products: 15%.
- o_proj: 14%.
- Attention: 12%.
- Output head: 7%.
- Router: 5%.
- Serial rest: 5%.
- Matrix products ran at 140-170 GB/s.

## Matrix job size

- Job chunk 4: no change. Dropped.
- Job chunk 64: slower. Dropped.

## fp16 attention

- `fmlal` (fp16 multiply, fp32 accumulate) attention: fails the 1e-5 test tolerance. Dropped.

## Thread pool tail scheduling

- Each grab takes a quarter of the remaining range, whether by the owner or a thief (`src/threads.S`).
- Decode 102.6 -> 106.9 tok/s; prefill 99.7 -> 104.0 tok/s; pool wait 0.84 -> 0.45 ms per token.
- An eighth instead of a quarter: slower (104.0 tok/s). Kept the quarter.

## Skip the output head for prompt tokens

- Final norm and output head run only for the last prompt token.
- Prefill 102.7 -> 110.7 tok/s. Kept.

## Attention split

- One pass handles the 8 query heads of a key/value head; the key range is split into min(10, ceil(n/64)) blocks; partial softmax results are merged online (`attn_block`, `attn_merge` in `src/attn.S`).
- Decode 106.1 -> 110.1 tok/s at 300 tokens of context; 106.6 -> 117.6 tok/s at 2000.
- Attention time 1.07 -> 0.64 ms per token.
- Layer-48 error 1.93e-2 -> 2.23e-2; it moves between 1.95e-2 and 3.4e-2 with summation order alone. Kept.
- 64-key tiles: cosine dropped to 0.999971. Rejected.

## Batched kernel

One weight row applied to several inputs (`matmul4_rows_batch`). 10 threads, ns per (row x input):

- in_dim 2048: 5.28 / 3.61 / 3.34 / 3.33 / 3.50 for 1 / 4 / 8 / 16 / 32 inputs.
- in_dim 512: 1.27 / 1.04 / 0.90 / 0.88 / 0.89 for the same input counts.
- One thread: 32.0 -> 28.6 at 8 inputs.
- 2 inputs: slower than two single calls.
- `usmmla`: half the rate of `usdot`. Not used.

## Batched CPU prefill

- Prompt processed in blocks of 8 tokens (`MAX_BLOCK` in `src/defs.h`), dense products batched; output bit-identical to token-by-token processing.
- Prefill 113.7 -> 141.5 tok/s on 300 tokens; 117.3 -> 150.0 tok/s on 2000.
- Blocks of 16: slower (138.8 vs 143.5 tok/s). Kept 8.

## Decode tuning (2026-12-02)

- Router product: 0.464 -> 0.372 ms per token with job chunk 8 -> 2 and four accumulators. Kept. Alternatives, all worse: a 4-row kernel sharing input loads (0.52 ms), prefetch (0.46-0.55 ms).
- Decode 113.9 -> 114.8 tok/s, within noise.
- Activation quantization moved onto the thread pool: reverted (111.0 vs 114.7 tok/s; the product stages grew by the same amount).
- Removing a pool round trip: not attempted; measured cost 0.45 us each, at most 0.25% of a token.
- Conclusion: CPU decode is at its ceiling near 115 tok/s.
