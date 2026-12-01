#!/usr/bin/env bash
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
MODEL="${MODEL:-models/qwen3-0.6b-q8_0.asmbin}"
PROMPT="${PROMPT:-Write a detailed essay about the history of computers, at least 500 words.}"
N="${N:-256}"
RUNS="${RUNS:-5}"
THREADS="${THREADS:-1 4 14}"
CEILING_GBS="${CEILING_GBS:-244.46}"
make -s build/asm-llm build/bwprobe
[ -f "$MODEL" ] || { echo "missing $MODEL, run: scripts/prepare.sh" >&2; exit 1; }
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
bytes="$(stat -f %z "$MODEL")"
echo "bandwidth probe (build/bwprobe), GB/s:"
build/bwprobe >"$TMP/probe"
for t in $THREADS; do
    awk -v t="$t" '$1 == "threads" && $2 == t ":" { printf "  threads %d: %s\n", t, $3 }' "$TMP/probe"
done
echo "engine, median of $RUNS runs in rotation over the thread counts, $N new tokens:"
for r in $(seq "$RUNS"); do
    for t in $THREADS; do
        build/asm-llm -m "$MODEL" -p "$PROMPT" -n "$N" -t "$t" 2>"$TMP/err" >/dev/null
        sed -n 's/.*prefill: .*(\([0-9.]*\) tok\/s.*/\1/p' "$TMP/err" >>"$TMP/prefill.$t"
        sed -n 's/.*decode *: .*(\([0-9.]*\) tok\/s.*/\1/p' "$TMP/err" >>"$TMP/decode.$t"
    done
done
median() {
    sort -n "$1" | awk '{ v[NR] = $1 } END { print v[int((NR + 1) / 2)] }'
}
for t in $THREADS; do
    probe="$(awk -v t="$t" '$1 == "threads" && $2 == t ":" { print $3 }' "$TMP/probe")"
    awk -v t="$t" -v d="$(median "$TMP/decode.$t")" -v p="$(median "$TMP/prefill.$t")" -v b="$bytes" -v probe="$probe" -v c="$CEILING_GBS" 'BEGIN {
        g = d * b / 1e9
        printf "  -t %d: decode %.2f tok/s = %.1f GB/s of weights, %.0f %% of the probe now (%.2f GB/s), %.0f %% of the %.2f GB/s ceiling (%.1f tok/s); prefill %.2f tok/s\n",
            t, d, g, 100 * g / probe, probe, 100 * g / c, c, c * 1e9 / b, p
    }'
done
