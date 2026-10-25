#!/bin/sh
# Verify downloaded xBD archives against configs/xbd_sha1.txt (hashes from xview2.org download page).
set -eu
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root/data/xbd/_archives"
sha1sum -c "$root/configs/xbd_sha1.txt"
