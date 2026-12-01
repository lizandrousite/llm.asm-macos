#!/usr/bin/env bash
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/build/asm-llm"
MODEL="${MODEL:-$ROOT/models/qwen3-0.6b-q8_0.asmbin}"
T="${T:-$(sysctl -n hw.perflevel0.physicalcpu)}"

[ -x "$BIN" ] || { echo "missing $BIN, build it: make -C $ROOT" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "missing $MODEL, run: $ROOT/scripts/prepare.sh" >&2; exit 1; }
if [ "${1:-}" = chat ]; then
    shift
    exec "$BIN" -m "$MODEL" --chat -n "${N:-4096}" -t "$T" "$@"
fi
PROMPT="${PROMPT:-Explain how a CPU cache works in 3 concise sentences.}"
exec "$BIN" -m "$MODEL" -p "$PROMPT" -n "${N:-128}" -t "$T" "$@"
