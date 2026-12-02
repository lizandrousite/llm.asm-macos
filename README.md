# llm.asm-macos

A native macOS assembly runtime for running LLMs on Apple Silicon: an AArch64 assembly engine with a Metal GPU path.
The two experiments below are steps toward that runtime.

## Goal

A working assembly and GPU engine that runs models at a low level, without spending resources on layers that are not needed: no runtime, no Python, no build that pulls in a large number of libraries.

## Experiments

### Experiment 1: Qwen3-0.6B Q8_0, CPU only

- What: Qwen3-0.6B with Q8_0 weights on the CPU, in native AArch64 assembly; code at the repository root (`src/`, `Makefile`, `scripts/`, `tests/`, `tools/`).
- Built: a stripped Mach-O binary with multi-threaded decode, batched prefill on `smmla` (I8MM), chat with a kept KV cache, a profiler, and parity tests against a scalar C reference.
- Result (Apple M4 Pro 48 GB, High Power): decode 308.71 tok/s on 10 threads (81 % of the memory bandwidth ceiling), prefill 1786.08 tok/s on a 238-token prompt with 14 threads.
- Against llama.cpp CPU on the same weights: decode 1.25x on 1 thread and 2.1x to 2.5x on 14 threads, prefill 1.79x on 14 threads (238 tokens).
- Status: working; llama.cpp is still ahead on prefill of short prompts (25 tokens) on 1 and 4 threads.
- Details: [docs/qwen3.md](docs/qwen3.md).

### Experiment 2: Flint, 40B MoE with 4-bit weights, CPU and GPU

- What: Flint ([`RecursiveSI/flint-int4`](https://huggingface.co/RecursiveSI/flint-int4)), a 40B-parameter MoE with 4-bit weights; code under `flint/`.
- Built: an assembly engine plus a Metal GPU path driven from an assembly host, and a Node OpenAI-compatible server with constrained decoding.
- Result (Apple M4 Pro 48 GB, High Power, 2026-12-02): prefill 569 to 577 ms for a 300-token prompt and 2.39 s for a 2000-token prompt, decode about 114 tok/s.
- Over HTTP against the vendor GPU runtime `rec serve`: first token 829 vs 625 ms (300 tokens) and 2630 vs 2489 ms (2000 tokens), decode 104 to 115 vs 134 to 151 tok/s.
- Before the GPU path the first token of a 2000-token prompt took 20.1 s.
- Status: prefill close to the vendor runtime, decode behind it.
- Details: [flint/README.md](flint/README.md), [CPU experiments](flint/docs/experiments-cpu.md), [GPU experiments](flint/docs/experiments-gpu.md).

## Start here

- Run Flint: `cd flint && scripts/prepare.sh --serve`.
- Run Qwen3: `scripts/prepare.sh --download && make && scripts/run.sh`.
- Use Flint with opencode: [flint/README.md](flint/README.md), section "Use with opencode".
- Known risks of Flint: [flint/RISKS.md](flint/RISKS.md).

## License

MIT, see [LICENSE](LICENSE).
