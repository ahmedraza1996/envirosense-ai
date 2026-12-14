#!/bin/sh
# Downloads the trained model from Google Drive, checks its SHA-256 and puts it where the app and the scripts look for it:
#   models/final/best.pt              the final model (its settings, metrics and model card are already in git next to it)
#   runs/S_r34_paired_mis/            the same files, where the app reads them (runs/<run>/best.pt + config.json + test_metrics.json)
#
#   sh scripts/get_models.sh          the final model (98 MB)
#   sh scripts/get_models.sh all      all 20 trained models (1.4 GB): from release/envirosense_all_models.zip, available from the owner
#
# The demo images are in git (demo_set/). Needs only uv (the download runs gdown through uvx).
# Without a direct download: open the Drive folder below, download final_trained_model/best.pt into models/final/, and run this again.
# To keep the models somewhere else, move the folders inside runs/ there and set ENVIROSENSE_MODELS_DIR in app/.env.
set -eu
cd "$(dirname "$0")/.."

DRIVE_FOLDER="https://drive.google.com/drive/folders/1va__yo823byLFcchk1z-8VigsmmTk1Ko"   # final_trained_model/
FINAL_ID="${ENVIROSENSE_FINAL_MODEL_ID:-1-9_LuBicYEPRvNvkgbwWUVyIUvNxGJxB}"              # final_trained_model/best.pt
FINAL_SHA=aac9c1f305f1389e005e8d0c00f7523e0a787074e4f052df4c81ec309dfacb38
ALL_SHA=199296e5131f662ce364d39fab7f56c5333c647fdea58ef7bd4d57ce9da559c3
RUN=runs/S_r34_paired_mis

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }

final() {
  mkdir -p models/final "$RUN"
  if [ ! -f models/final/best.pt ] || [ "$(sha256 models/final/best.pt)" != "$FINAL_SHA" ]; then
    command -v uvx >/dev/null || { echo "Install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
    echo "downloading the final model (98 MB) from Google Drive"
    uvx gdown "$FINAL_ID" -O models/final/best.pt.part || {
      echo "The download failed. Download final_trained_model/best.pt by hand from $DRIVE_FOLDER into models/final/ and run this again."; exit 1; }
    mv models/final/best.pt.part models/final/best.pt
  fi
  got=$(sha256 models/final/best.pt)
  if [ "$got" != "$FINAL_SHA" ]; then
    echo "models/final/best.pt has SHA-256 $got, expected $FINAL_SHA: incomplete or not the published file. Delete it and try again."
    exit 1
  fi
  echo "models/final/best.pt: SHA-256 OK"
  cp -f models/final/*.json models/final/*.md models/final/best.pt "$RUN"/
  echo "final model in place: $RUN/best.pt (the app finds it there) and models/final/best.pt"
}

case "${1:-final}" in
  final) final ;;
  all)
    final
    ZIP=release/envirosense_all_models.zip
    [ -f "$ZIP" ] || { echo "All 20 models come as $ZIP (1.4 GB), available from the owner. Put it in release/ and run this again."; exit 1; }
    [ "$(sha256 "$ZIP")" = "$ALL_SHA" ] || { echo "$ZIP does not have the published SHA-256 $ALL_SHA. Delete it and get it again."; exit 1; }
    unzip -q -o "$ZIP" -d .
    echo "models in runs/:"; ls runs | grep -v -E '^(app|agents|logs|ablation|figures)$' || true ;;
  *) echo "usage: sh scripts/get_models.sh [final|all]"; exit 2 ;;
esac
