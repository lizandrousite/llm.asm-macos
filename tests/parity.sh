#!/usr/bin/env bash
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
MODEL="${MODEL:-models/qwen3-0.6b-q8_0.asmbin}"
MODE=ref
[ "${1:-}" = --block ] && { MODE=block; shift; }
PROMPT="${1:-Explain how a CPU cache works in 3 concise sentences.}"
N=64
OUT=build/parity

make -s build/ref build/logitcmp
[ -f "$MODEL" ] || { echo "missing $MODEL, run: scripts/prepare.sh" >&2; exit 1; }
mkdir -p "$OUT"

run() {
    local tag="$1"
    shift
    "$@" -m "$MODEL" -p "$PROMPT" -n "$N" --print-tokens --dump-logits "$OUT/$tag.logits" >"$OUT/$tag.txt" 2>"$OUT/$tag.err" ||
        { echo "$tag failed:" >&2; cat "$OUT/$tag.err" >&2; exit 1; }
}

if [ "$MODE" = block ]; then
    A="asm-llm --prefill-block 1"
    B="asm-llm --prefill-block 64"
    run a build/asm-llm --prefill-block 1
    run b build/asm-llm --prefill-block 64
elif [ -x build/asm-llm ]; then
    A="ref q8"
    B="asm-llm --prefill-block 1"
    run a build/ref --act q8
    run b build/asm-llm --prefill-block 1
else
    A="ref q8"
    B="ref fp32"
    echo "build/asm-llm is not built: comparing ref q8 with ref fp32 only"
    run a build/ref --act q8
    run b build/ref --act fp32
fi

PA="$(sed -n 's/^PROMPT_TOKENS://p' "$OUT/a.err")"
PB="$(sed -n 's/^PROMPT_TOKENS://p' "$OUT/b.err")"
GA="$(sed -n 's/^GEN_TOKENS://p' "$OUT/a.err")"
GB="$(sed -n 's/^GEN_TOKENS://p' "$OUT/b.err")"
FAIL=0

echo "prompt: $PROMPT"
echo "compare: $A vs $B, $N greedy tokens"
if [ -n "$PA" ] && [ "$PA" = "$PB" ]; then
    echo "prompt tokens: equal ($(echo "$PA" | tr ',' '\n' | wc -l | tr -d ' ') tokens)"
else
    echo "prompt tokens: DIFFERENT"
    echo "  $A: $PA"
    echo "  $B: $PB"
    FAIL=1
fi

SAME="$(awk -v a="$GA" -v b="$GB" 'BEGIN { na = split(a, x, ","); nb = split(b, y, ","); n = 0; while (n < na && n < nb && x[n + 1] == y[n + 1]) n++; printf "%d %d %d", n, na, nb }')"
set -- $SAME
echo "greedy tokens: first $1 of $N match ($A generated $2, $B generated $3)"
if [ "$1" != "$2" ] || [ "$2" != "$3" ]; then
    echo "  $A: $GA"
    echo "  $B: $GB"
    [ "$B" != "ref fp32" ] && FAIL=1
fi

STATS="$(build/logitcmp "$OUT/a.logits" "$OUT/b.logits")"
echo "prefill logits: $STATS"
if [ "$B" != "ref fp32" ]; then
    echo "$STATS" | awk '{ split($2, m, "="); split($5, c, "="); exit !(m[2] < 1e-3 && c[2] > 0.9999) }' ||
        { echo "logits max abs diff is not below 1e-3 or cosine is not above 0.9999"; FAIL=1; }
fi

echo "speed, $A then $B:"
grep -h 'prefill\|decode' "$OUT/a.err" "$OUT/b.err" | sed 's/^/  /'
[ "$FAIL" = 0 ] && echo "parity: OK" || echo "parity: FAILED"
exit "$FAIL"
