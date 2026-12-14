#!/bin/sh
# Downloads the trained models (and the demo images) from Google Drive, checks their SHA-256 and unpacks them where the app and the scripts
# look for them:
#   runs/<run>/best.pt          the weights, next to the run's config.json, test_metrics.json and model card
#   models/final/best.pt        a copy of the final model (its settings, metrics and model card are already in git)
#   demo_set/<event>/pre.jpg    before/after demo images
#
#   sh scripts/get_models.sh          the final model and the demo images (about 160 MB)
#   sh scripts/get_models.sh all      all 20 trained models (about 1.4 GB)
#
# Needs only uv (the download runs gdown through uvx). Without a direct download: get the zip from the Drive folder below by hand, put it
# in release/, and run the same command; a zip already in release/ is used as it is.
# To keep the models somewhere else, move the folders inside runs/ there and set ENVIROSENSE_MODELS_DIR in app/.env.
set -eu
cd "$(dirname "$0")/.."

DRIVE_FOLDER="https://drive.google.com/drive/folders/<FOLDER_ID>"          # shared folder with both zips
FINAL_ID="${ENVIROSENSE_FINAL_ZIP_ID:-<FINAL_ZIP_FILE_ID>}"                 # envirosense_final_model.zip
ALL_ID="${ENVIROSENSE_ALL_ZIP_ID:-<ALL_ZIP_FILE_ID>}"                       # envirosense_all_models.zip
FINAL_SHA=1b0248f2a4acf1cd96ce16509accd4d11f6a39a833b9d0e07af194346a09fbb4
ALL_SHA=199296e5131f662ce364d39fab7f56c5333c647fdea58ef7bd4d57ce9da559c3

case "${1:-final}" in
  final) ZIP=envirosense_final_model.zip; ID=$FINAL_ID; SHA=$FINAL_SHA ;;
  all)   ZIP=envirosense_all_models.zip;  ID=$ALL_ID;   SHA=$ALL_SHA ;;
  *)     echo "usage: sh scripts/get_models.sh [final|all]"; exit 2 ;;
esac

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }

mkdir -p release
if [ ! -f "release/$ZIP" ]; then
  case "$ID" in
    "<"*) echo "No Drive file id is set yet. Download $ZIP by hand from $DRIVE_FOLDER into release/ and run this again."; exit 1 ;;
  esac
  command -v uvx >/dev/null || { echo "Install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
  uvx gdown "$ID" -O "release/$ZIP"
fi

got=$(sha256 "release/$ZIP")
if [ "$got" != "$SHA" ]; then
  echo "release/$ZIP has SHA-256 $got, expected $SHA: the download is incomplete or not the published file. Delete it and try again."
  exit 1
fi
echo "release/$ZIP: SHA-256 OK"

unzip -q -o "release/$ZIP" -d .
mkdir -p models/final
cp -f runs/S_r34_paired_mis/best.pt models/final/best.pt

echo "models in runs/:"; ls runs | grep -v -E '^(app|agents|logs|ablation|figures)$' || true
echo "final model: models/final/best.pt (the app reads runs/S_r34_paired_mis/best.pt)"
