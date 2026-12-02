# Places where an agent can stall

Each entry: where, symptom, check, way out.

## Weights and loader

- 4-bit nibble order. Symptom: logits look random from layer 0. Check: `embed_row8` output of row 0 against `layers/00.x`; for 4-bit, element `2j` is the low nibble.
- Bias term. Symptom: values off by a per-group constant. Check: `w = q * scale + bias`, the bias multiplies the sum of the 64 inputs of the group.
- BF16. Symptom: scales are denormal or huge. Check: the 16 bits are shifted left by 16 into an fp32 pattern; they are not IEEE half floats. The key/value cache is IEEE fp16, a different format.
- Tensor name collisions. Symptom: wrong tensor resolved. Check: the search string starts with `"` and ends with `":{`; `model.layers.1.` is not a prefix match of `model.layers.10.` because of the dot; `mlp.down_proj` exists only in layers 0 and 1, `mlp.switch_mlp.down_proj` and `mlp.shared_expert.down_proj` only in layers 2..48.
- Tensor in another shard. Symptom: lookup fails. Check: all 5 headers are searched.
- Offsets. Symptom: data shifted. Check: `data_offsets` are relative to the end of the header, `8 + N`; values exceed 32 bits, use `strtoull`.
- Expert slices. Symptom: MoE layers wrong, dense layers right. Check: expert `e` of `gate_proj` starts at `e * 512 * 1024` bytes, of `down_proj` at `e * 2048 * 256` bytes; scales and biases at `e * rows * groups * 2` bytes.
- Memory. Symptom: the machine swaps or the engine is killed. Check: `rec serve` is not running; `-c` is 32768 or less during bring-up.
- Cold start. Symptom: the first tokens take tens of seconds. Check: the shards are being paged in; a second run is fast. Not a hang.

## Forward pass

- Order in attention. Check: projection, per-head RMSNorm, RoPE, cache write, scale, scores.
- RoPE on full layers. Symptom: long prompts degrade, short ones work. Check: layers 0, 1, 5, 9, ..., 45, 48 get no RoPE; the other 35 do.
- RoPE layout. Check: pairs are `(i, i + 64)`, not `(2i, 2i + 1)`.
- Head mapping. Check: query head `h` reads key/value head `h / 8`.
- Sink. Symptom: attention output too large in norm. Check: `softmax_offset[h]` is one extra logit in the denominator and adds no value vector.
- Sliding window. Symptom: correct up to 513 tokens, wrong after. Check: 513 keys including the current one; both slots are written; the run ends at slot `pos % 513 + 513`.
- Router. Check: sigmoid, not softmax; weights divided by the sum of the 6 selected scores; the shared expert is added without a gate.
- Dense layers. Check: layers 0 and 1 have no router and other tensor names.
- `lm_head`. Check: separate matrix, not the embedding; 150144 rows.
- No BOS. Symptom: first-token logits differ from the fixture. Check: the prompt starts with the first template token.
- Localizing a wrong layer. Way out: dump the residual stream after the embedding and after layers 0, 1, 2, 5, 48 and compare with `tests/fixtures/layers/`; the first mismatch names the block type: 0 full attention + dense, 2 sliding + RoPE + MoE, 5 full attention + MoE.
- Fixture tolerance. The fixtures come from MLX on the GPU; logits match by cosine and argmax, not bit for bit; a greedy sequence can split at a step with a small top-2 margin.

## Tokenizer

- `\s`. Check: the Unicode `White_Space` property (includes U+0085, excludes U+FEFF), not the JavaScript `\s`.
- Unicode version. Symptom: a rare code point is classed differently. Check: only code points assigned in recent Unicode versions; not a blocker.
- Split independence. Check: each split runs on every piece of the previous split as a whole string; a lookahead `(?!\S)` at the end of a piece succeeds.
- Backtracking in the first two alternatives. Check: `Lm`, `Lo`, `M` belong to both classes; a run of only `Lo` characters matches the first alternative entirely; the optional leading character is dropped when the match fails with it.
- Whitespace before a word. Check: `"  word"` gives `" "` and `" word"`.
- Digits. Check: `"12345"` gives `"123"` and `"45"`; a space before digits is its own piece.
- Contractions. Check: case-insensitive, straight apostrophe only.
- Added tokens. Check: all 144 are matched in text before any split, the 12 non-special ones (`<think>`, `<tool_call>`, ...) too.
- Byte-level alphabet. Check: `tokidx.mjs` maps the 256 alphabet characters back to bytes; all 256 single-byte tokens exist.
- Merge ranks. Check: rank is the index in `merges`; the lowest rank is merged first, leftmost on a tie.

## Assembly on macOS

- Variadic calls (`dprintf`, `snprintf`): variadic arguments go on the stack on Apple arm64. Way out: the call pattern in the Qwen3 engine, `../src/main.S`.
- `x18` is reserved; the stack stays 16-byte aligned; data addresses need `@PAGE` and `@PAGEOFF`.
- Thread pool. Check: a job writes only its own row range; `scratch` is per thread.
- `exp` range in `softmax` and `sigmoid`. Check: clamps of the reused `exp_f32`.

## Serve mode and server

- Prefix reuse after a dropped reasoning block. Check: the second reuse case restores the sliding copy; without it the sliding layers hold entries of the old continuation.
- Framing. Check: token bytes can contain `\n` and any byte; the server reads exactly `n` bytes after a `T` line.
- JSON in the prompt. Check: separators `", "` and `": "`; `JSON.stringify` output differs.
- Template whitespace. Check: `render` fixtures byte for byte, the newline after `</tool_call>` in the tools block included.
- Argument types. Check: a string argument is not JSON-decoded when the schema accepts `string`.
- UTF-8 across tokens. Check: a multi-byte character can be split over two `T` chunks.
- Cancel. Check: without `SIGUSR1` an aborted request generates until `max_tokens`.

- Tools block. Check: the tool JSON objects follow `<tools>` and each other with no separator; `render/03.txt`.
- Mask exchange. Symptom: the engine or the server hangs. Check: exactly one `M` or `C` per `N`; the server never sends a mask that was not asked for; a stray line would be read as the next request.
- Cancel while waiting for a mask. Check: the server answers the pending `N` with `C`; `SIGUSR1` alone does not wake a blocked read.
- Logprobs and penalties order. Check: penalties, mask, logprobs, sampling; the count table is cleared per request.

## Constraints

- Token crossing a boundary. Symptom: valid output is rejected or the model is forced into odd tokens. Check: a token is tested byte by byte through the automaton, so `"},` or `e"` can close a string and continue; only marker tokens switch between grammar elements.
- Number end. Check: a number has no closing byte; the state after a complete number accepts both more digits and the bytes that may follow the value.
- Tool names with a common prefix (`add`, `add_all`). Check: after the bytes `add` both `<arg_key>`, `</tool_call>` and the byte `_` are allowed.
- Used keys. Check: the set of used property names is part of the matcher state and of the memo key; so is the JSON stack.
- Call without arguments. Check: `</tool_call>` directly after the name is allowed unless a `strict` tool has `required` properties.
- String values. Check: a string argument is raw text up to `</arg_value>`, not a JSON string; a JSON string applies only inside `json`.
- Mask cost. Symptom: tokens per second drop under constraints. Check: masks are built by walking the byte trie once per automaton state and memoized; the `text` state has one precomputed mask.
- UTF-8. Check: bytes 0x80 and above are accepted inside JSON strings without validation.
- Stop tokens. Check: 150005 is allowed only after a call, 150018 never; the engine still stops on all four stop ids.

## Kernels

- Integer kernel. Symptom: greedy output splits earlier than with the exact fp32 kernel. Check: activations quantized to a single int8 per group split at the 2nd token; the kept kernel uses two int8 parts per input (about 15 bits); see [docs/experiments-cpu.md](docs/experiments-cpu.md).

## Agent process

- Long commands. Way out: run the engine in the background with a time limit; never start two engine processes or the engine next to `rec serve`.
- Shared tree. Way out: an agent edits only the files of its task; `Makefile` stays unchanged.

## GPU

- Persistent kernel polling shared memory. Symptom: the kernel never sees a flag the CPU writes after the dispatch started, spins forever, survives `kill -9` of its process (state `E`), and holds the GPU at 100% until logout or reboot. Check: `ioreg -r -d 1 -c IOAccelerator | grep 'Device Utilization'`. Way out: every kernel loop has an iteration limit; never rely on a CPU-written stop flag.
