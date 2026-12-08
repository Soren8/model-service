#!/bin/sh
# usage: apply-overlays.sh PATCHES_DIR SITE_PACKAGES OVERLAY_ROOT OVERLAY...
# Copies the files each overlay's mounts.txt lists, in order, so a later overlay
# replaces an earlier one's file as in the repository's launch/serve.sh. Targets
# inside the image's vllm package go to SITE_PACKAGES/vllm; the others
# (/hostar/x.py and similar) go to OVERLAY_ROOT/hostar/x.py.
set -eu
patches=$1 site=$2 root=$3
shift 3
pkg=/usr/local/lib/python3.14/dist-packages/
for o in "$@"; do
    grep -v '^[[:space:]]*#' "$patches/$o/mounts.txt" | while read -r src dst; do
        [ -n "$src" ] || continue
        case $dst in
            "$pkg"vllm/*) out=$site/${dst#"$pkg"} ;;
            /*) out=$root$dst ;;
            *) echo "unexpected target $dst in $o" >&2; exit 1 ;;
        esac
        mkdir -p "$(dirname "$out")"
        cp "$patches/$o/$src" "$out"
    done
done
