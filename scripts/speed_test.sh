#!/usr/bin/env bash
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
make -C "$ROOT" -s build/bwprobe
"$ROOT/build/bwprobe" | tee "$ROOT/build/speed_test.txt"
peak="$(awk '/^peak:/{print $2}' "$ROOT/build/speed_test.txt")"
one="$(awk '/^threads +1:/{print $3}' "$ROOT/build/speed_test.txt")"
model="$ROOT/models/qwen3-0.6b-q8_0.asmbin"
bytes=643469504
[ -f "$model" ] && bytes="$(stat -f %z "$model")"
awk -v p="$peak" -v o="$one" -v b="$bytes" 'BEGIN {
  printf "decode ceiling, %d bytes per token: %.1f tok/s at peak, %.1f tok/s on 1 thread\n", b, p * 1e9 / b, o * 1e9 / b
}'
