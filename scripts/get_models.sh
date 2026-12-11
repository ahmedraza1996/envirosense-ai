#!/bin/sh
# Downloads the trained models and the demo images from the GitHub release of this repo into runs/ and demo_set/ (they are too large for git).
# Needs the GitHub CLI, signed in to an account that can see the repo:  brew install gh  (or https://cli.github.com),  then  gh auth login
#   sh scripts/get_models.sh            # release models-v1
#   sh scripts/get_models.sh models-v2  # another release
set -eu
cd "$(dirname "$0")/.."
REPO="${ENVIROSENSE_REPO:-ahmedraza1996/envirosense-ai}"
TAG="${1:-models-v1}"
command -v gh >/dev/null || { echo "Install the GitHub CLI first (macOS: brew install gh; others: https://cli.github.com), then run: gh auth login"; exit 1; }
mkdir -p release runs
gh release download "$TAG" -R "$REPO" -D release --clobber
if command -v sha256sum >/dev/null; then (cd release && sha256sum -c SHA256SUMS); else (cd release && shasum -a 256 -c SHA256SUMS); fi
for f in release/S_*.tar.gz; do tar -xzf "$f" -C runs; done
[ -f release/demo_set_images.tar.gz ] && tar -xzf release/demo_set_images.tar.gz
# the final model, also as models/final/best.pt (its settings, metrics and model card are in git)
[ -f runs/S_r34_paired_mis/best.pt ] && mkdir -p models/final && cp runs/S_r34_paired_mis/best.pt models/final/best.pt
echo "models in runs/:"; ls runs | grep -v '^app$' || true
echo "final model: models/final/best.pt"
