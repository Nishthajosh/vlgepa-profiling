#!/usr/bin/env bash
# Download the demo clip (NOT stored in git) and verify it against the SHA-1 published by Wikimedia Commons.
#   File:   "Hybrid picking chitarra - guitar hybrid picking.webm"  (20.3 s, 1,100,867 bytes, VP8/WebM)
#   Page:   https://commons.wikimedia.org/wiki/File:Hybrid_picking_chitarra_-_guitar_hybrid_picking.webm
#   Author: Elenaf   Licence: CC BY-SA 3.0 (https://creativecommons.org/licenses/by-sa/3.0)
#   We only READ the video (no modified version is distributed); attribution is in SOURCES.md.
# Usage (project root, needs internet -> login node on the cluster):  bash examples/fetch_sample.sh
set -eo pipefail
cd "$(dirname "$0")"
URL="https://upload.wikimedia.org/wikipedia/commons/9/9d/Hybrid_picking_chitarra_-_guitar_hybrid_picking.webm"
SHA1="dbe77d154e7ec360128b6863bba798947eae48a8"
OUT="sample.webm"
if [ ! -f "$OUT" ]; then
  curl -fL --retry 3 -A "vljepa-profiling-research/0.1 (academic study)" -o "$OUT" "$URL"
fi
GOT="$(sha1sum "$OUT" | cut -d' ' -f1)"
if [ "$GOT" != "$SHA1" ]; then echo "SHA-1 MISMATCH: got $GOT expected $SHA1" >&2; rm -f "$OUT"; exit 1; fi
echo "OK: examples/$OUT verified (sha1 $GOT)"
