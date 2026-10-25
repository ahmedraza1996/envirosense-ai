#!/bin/sh
# Extract one verified xBD archive into data/xbd/, then delete it. Usage: extract_xbd.sh ARCHIVE_FILENAME
set -eu
root="$(cd "$(dirname "$0")/.." && pwd)"
f="$1"
tar xzf "$root/data/xbd/_archives/$f" -C "$root/data/xbd"
rm "$root/data/xbd/_archives/$f"
echo "extracted and removed $f"
