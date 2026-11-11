#!/usr/bin/env bash
# Keep the ReazonSpeech flac (CURSOR_DISTILL.md §4) across runtimes without
# re-downloading: the files live on the fast local disk ($DATA_ROOT) and a
# copy is kept as uncompressed tar shards (flac is already compressed) on Drive.
# The manifest stores absolute paths, so the audio always goes back to the
# same place: $DATA_ROOT/reazon_small.
#   colab/reazon_cache.sh save      local -> Drive (after §4)
#   colab/reazon_cache.sh restore   Drive -> local (setup_colab.sh does it)
set -euo pipefail
DISTILL_DIR="${DISTILL_DIR:?}"
DATA_ROOT="${DATA_ROOT:?}"
NAME="${REAZON_NAME:-reazon_small}"
LOCAL="$DATA_ROOT/$NAME"
STORE="$DISTILL_DIR/data/$NAME"
case "${1:-}" in
  save)
    mkdir -p "$STORE"
    for d in "$LOCAL"/*/; do
      s="$(basename "$d")"
      [[ -f "$STORE/$s.tar" ]] && continue
      tar -cf "$STORE/$s.tar.part" -C "$LOCAL" "$s" && mv "$STORE/$s.tar.part" "$STORE/$s.tar"
      echo "saved $s"
    done
    du -sh "$STORE" ;;
  restore)
    [[ -d "$STORE" ]] || { echo "no cached $NAME on Drive (run CURSOR_DISTILL.md §4, then 'save')"; exit 0; }
    mkdir -p "$LOCAL"
    for t in "$STORE"/*.tar; do
      s="$(basename "$t" .tar)"
      [[ -d "$LOCAL/$s" ]] || { tar -xf "$t" -C "$LOCAL"; echo "restored $s"; }
    done
    echo "$NAME: $(find "$LOCAL" -name '*.flac' | wc -l) files" ;;
  *) echo "usage: $0 save|restore" >&2; exit 2 ;;
esac
