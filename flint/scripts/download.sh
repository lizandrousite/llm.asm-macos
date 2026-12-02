#!/usr/bin/env bash
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/models/flint"
REV=3b93f9053b530488405ae9fca51d4900d6ce21f0
BASE="https://huggingface.co/RecursiveSI/flint-int4/resolve/$REV"
FILES="
7940f4ffa3275c36caa4a582f845aaad79da11018b3961e8fbcad6ae29733466 chat_template.jinja
80f577a984db1bd40dfff88457b611d4c13e807704a945616be27f28809eed21 config.json
a499c71895e008abd572558a5ad5904feaed92cf2a3b6e2cb0e9cabf03b96ed3 generation_config.json
319822f10e32a5916b57e23c7f05f9e92b24d02b3a136d02a3846b5edab78109 flint-int4.json
be37b302338dda189bc70bfbe902d8faebeb5986d60c1342713439eefc4ca182 special_tokens_map.json
a263cce0b7e2b03f7ee07ce809783ef4b47f160c3f268a4ea1524f638da45b68 tokenizer.json
159ac88217e90ffd0a4a294726048bb302829e82e1958dc85bb203aa79138fbf tokenizer_config.json
1a362742a0136c95ed751e2c56d83e63d4ed9ac674984b23b368f105d16cfe7a model-00000.safetensors
12979140fa019042ff5cdec4c0237cc87db13b56428ce7fe093dd9d33893ea32 model-00001.safetensors
01805c6b882fdec008b0184ec68e7516102205b521e63ca5126f9d52b9aed87b model-00002.safetensors
9380ed032d90e0ff566d49672faf292f354b3b0e7320820c150eeed8c75e9d42 model-00003.safetensors
c1ba12d2c2a80feb5e554554a01cfde2b71c2638e27fc0ee597b4121399eff99 model-00004.safetensors
"

usage() {
  cat <<EOF
usage: scripts/download.sh [--from-rec]

Downloads RecursiveSI/flint-int4 at revision $REV (22.6 GB) into
$DIR
Files already present with the right sha256 are skipped; partial files are
resumed (curl -C -).

  --from-rec  clone the files from the rec runtime's copy
              (~/.local/share/rec/models/*/) with cp -c instead of downloading
  -h, --help  show this help
EOF
}

from_rec=0
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  --from-rec) from_rec=1 ;;
  "") ;;
  *) usage >&2; exit 2 ;;
esac

rec=$(ls -d "$HOME"/.local/share/rec/models/*/model-00000.safetensors 2>/dev/null | head -1)
rec=${rec%/model-00000.safetensors}
if [ "$from_rec" = 1 ] && [ -z "$rec" ]; then
  echo "download: no rec copy under ~/.local/share/rec/models" >&2
  exit 1
fi

good() { [ -f "$DIR/$2" ] && [ "$(shasum -a 256 "$DIR/$2" | cut -d' ' -f1)" = "$1" ]; }

mkdir -p "$DIR" || exit 1
fail=0
while read -r sum f; do
  [ -n "$f" ] || continue
  if good "$sum" "$f"; then
    printf 'ok       %s\n' "$f"
    continue
  fi
  if [ "$from_rec" = 1 ] && [ -f "$rec/$f" ]; then
    rm -f "$DIR/$f"
    cp -c "$rec/$f" "$DIR/$f"
  elif [ -n "$rec" ] && [ "$from_rec" = 0 ]; then
    echo "download: $f missing; a rec copy exists at $rec, run: scripts/download.sh --from-rec" >&2
    exit 1
  else
    curl -fL -C - --retry 3 --progress-bar -o "$DIR/$f" "$BASE/$f"
  fi
  if good "$sum" "$f"; then
    printf 'ok       %s\n' "$f"
  else
    printf 'MISSING  %s (sha256 mismatch or download failed; rerun to resume, delete the file to start over)\n' "$f"
    fail=1
  fi
done <<EOF
$FILES
EOF
exit "$fail"
