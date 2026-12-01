#!/usr/bin/env bash
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
M=models/qwen3-0.6b-q8_0.asmbin
N="${N:-128}"
RUNS="${RUNS:-3}"
THREADS="${THREADS:-1 4 14}"
SHORT="Explain how a CPU cache works in 3 concise sentences."
LONG="$(cat tests/long_prompt.txt)"
make -s build/asm-llm

med() { sort -n | awk '{a[NR] = $1} END {print a[int((NR + 1) / 2)]}'; }
rate() { sed -nE "s/.*$1.*\(([0-9.]+) tok\/s.*/\1/p"; }
configs="$(for t in $THREADS; do printf 'cpu:%s,' "$t"; done)"

for name in short long; do
  [ "$name" = short ] && P="$SHORT" || P="$LONG"
  echo "== $name prompt, $N new tokens, median of $RUNS runs"
  llama="$(for r in $(seq "$RUNS"); do uv run -q scripts/llamacpp_baseline.py --prompt "$P" -n "$N" --configs "${configs%,}" 2>/dev/null; done)"
  for t in $THREADS; do
    asm="$(for r in $(seq "$RUNS"); do build/asm-llm -m "$M" -p "$P" -n "$N" -t "$t" 2>&1 >/dev/null; done)"
    lc="$(printf '%s\n' "$llama" | awk -v t="$t" '/^== /{on = ($0 ~ "threads=" t " ")} on')"
    ptok="$(printf '%s\n' "$asm" | sed -nE 's/.*prefill: ([0-9]+) tok.*/\1/p' | head -1)"
    printf 'asm-llm   -t %-2s  prefill %8s tok/s  decode %7s tok/s  (%s prompt tokens)\n' "$t" \
      "$(printf '%s\n' "$asm" | rate prefill | med)" "$(printf '%s\n' "$asm" | rate decode | med)" "$ptok"
    printf 'llama.cpp -t %-2s  prefill %8s tok/s  decode %7s tok/s\n' "$t" \
      "$(printf '%s\n' "$lc" | rate prefill | med)" "$(printf '%s\n' "$lc" | rate decode | med)"
  done
done
