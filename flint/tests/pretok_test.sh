#!/bin/sh
cd "$(dirname "$0")/.." || exit 1
mkdir -p build
node -e '
const fs = require("fs");
const a = ["a","Z","ab","AB","Ab","aB","Hello","WORLD","don\x27t","DON\x27T","we\x27re","WE\x27RE","I\x27ve","you\x27ll","YOU\x27LL","he\x27d","I\x27m","IT\x27S","it\x27ſ","\x27s","\x27","\x27\x27","x\x27","x\x27r","x\x27R","x\x27l","5\x27s","ß","ǅ","ǅa","ʰ","ʰa","aʰ","中","中文","日本語","ひらがな","カタカナ","ー","・","゛","゙","぀","ゟ","゠","龥龦","한국어","Ελληνικά","Русский","العربية","עברית","हिन्दी","ไทย","é","́","́́a","áB","Ā̀","123","12345","1234567","٣٤٥","Ⅷ","½","²","1a","a1","१२३","𝟙𝟚𝟛𝟜"," ","  ","   ","\t","\n","\r\n","\r","\n\n"," \n","\n ","  \n  "," "," ","　","\u0085"," ","﻿","​","‍","!","?!","...","—","«»","$","+=","@#","©","€5","😀","👨‍👩‍👧","🇺🇸","👍🏽","\u0000","\u0001","\u001f","\u007f","\u0080","\u009f","","�","￿","\u{10ffff}","x","."];
let s = "";
for (const x of a) for (const y of a) s += x + y + "|";
let r = 7;
for (let i = 0; i < 30000; i++) { r = (r * 1103515245 + 12345) >>> 0; s += a[(r >>> 8) % a.length]; }
fs.writeFileSync("build/pretok_stress.txt", s);
const b = [[0x80],[0xbf],[0xc0,0x80],[0xc1,0xbf],[0xc2],[0xe0,0x80,0x80],[0xe0,0xa0],[0xed,0xa0,0x80],[0xf0,0x8f,0xbf,0xbf],[0xf4,0x90,0x80,0x80],[0xf5],[0xfe],[0xff],[0x61],[0x20],[0x31,0x32],[0x27,0x73],[0xe4,0xb8,0xad],[0x0a],[0xcc,0x81],[0xf0,0x9f,0x98,0x80]];
const parts = [];
for (const x of b) for (const y of b) parts.push(Buffer.from(x), Buffer.from(y));
parts.push(Buffer.from([0xe4, 0xb8]));
fs.writeFileSync("build/pretok_invalid.txt", Buffer.concat(parts));
fs.writeFileSync("build/pretok_empty.txt", "");
' || exit 1
fail=
for f in tests/fixtures/tok/*.txt build/pretok_stress.txt build/pretok_invalid.txt build/pretok_empty.txt; do
    got=$(build/pretok_driver "$f") || { fail="$fail $f"; continue; }
    want=$(node tools/pretok_ref.mjs "$f") || { fail="$fail $f"; continue; }
    [ "$got" = "$want" ] || fail="$fail $f"
done
if [ -n "$fail" ]; then
    echo "pretoktest failed:$fail"
    exit 1
fi
echo "pretoktest ok"
