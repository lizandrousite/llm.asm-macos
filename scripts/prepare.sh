#!/usr/bin/env bash
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GGUF="$ROOT/models/Qwen3-0.6B-Q8_0.gguf"
GGUF_URL="https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf"
GGUF_SIZE=639446688
ASMBIN="$ROOT/models/qwen3-0.6b-q8_0.asmbin"
ASMBIN_SIZE=643469504
CONVERTER_SRC="$ROOT/tools/gguf2asmbin.c"

download=0
[ "${1:-}" = "--download" ] && download=1
fail=0
ok()  { printf 'ok       %s\n' "$*"; }
bad() { printf 'MISSING  %s\n' "$*"; fail=1; }
size() { stat -f %z "$1" 2>/dev/null || echo 0; }
asmbin_ok() { [ "$(od -An -tx1 -N8 "$ASMBIN" 2>/dev/null | tr -d ' \n')" = 41534d4c02000000 ]; }

[ "$(uname -s)" = Darwin ] && ok "macOS $(sw_vers -productVersion)" || bad "macOS (got $(uname -s))"
[ "$(uname -m)" = arm64 ] && ok "arm64, $(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.perflevel0.physicalcpu) P-cores" || bad "native arm64 shell (got $(uname -m))"
for f in FEAT_DotProd FEAT_FP16 FEAT_I8MM; do
  [ "$(sysctl -n hw.optional.arm.$f 2>/dev/null)" = 1 ] && ok "$f" || bad "$f"
done
for t in clang make lldb curl; do
  command -v "$t" >/dev/null && ok "$t: $("$t" --version 2>&1 | head -1)" || bad "$t"
done

if [ "$(size "$GGUF")" != "$GGUF_SIZE" ] && [ "$download" = 1 ]; then
  mkdir -p "$ROOT/models"
  curl -fL --progress-bar -o "$GGUF.part" "$GGUF_URL" && mv "$GGUF.part" "$GGUF"
fi
[ "$(size "$GGUF")" = "$GGUF_SIZE" ] && ok "$GGUF" || bad "$GGUF ($GGUF_SIZE B expected, run: scripts/prepare.sh --download)"

if ! asmbin_ok && [ "$(size "$GGUF")" = "$GGUF_SIZE" ] && [ -f "$CONVERTER_SRC" ]; then
  make -C "$ROOT" convert
fi
if ! asmbin_ok; then
  [ -f "$CONVERTER_SRC" ] && bad "$ASMBIN (conversion failed)" || bad "$ASMBIN (converter $CONVERTER_SRC not written yet)"
elif [ "$(size "$ASMBIN")" != "$ASMBIN_SIZE" ]; then
  bad "$ASMBIN size $(size "$ASMBIN") B, expected $ASMBIN_SIZE B"
else
  ok "$ASMBIN"
fi

exit "$fail"
