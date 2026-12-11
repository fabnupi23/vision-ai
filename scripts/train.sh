#!/bin/sh
# Training job used by the `trainer` container (and usable locally).
#
#   VISIONAI_DATASET=synthetic  (default) a few seconds on the bundled synthetic generator:
#                               proves the whole pipeline, models are not useful
#   VISIONAI_DATASET=eurosat    downloads and verifies EuroSAT RGB (~95 MB) and trains the
#                               three models; tens of minutes on a laptop CPU
set -eu

dataset="${VISIONAI_DATASET:-synthetic}"
case "$dataset" in
  synthetic)
    archive="${VISIONAI_DATA_DIR:-data}/raw/synthetic.zip"
    visionai synth --out "$archive"
    visionai prepare --archive "$archive"
    visionai train baseline --archive "$archive"
    visionai train cnn --archive "$archive" --epochs 4 --batch-size 16
    ;;
  eurosat)
    visionai download
    visionai prepare
    visionai train baseline
    visionai train mobilenet
    visionai train cnn
    ;;
  *)
    echo "VISIONAI_DATASET must be 'synthetic' or 'eurosat', not '$dataset'" >&2
    exit 2
    ;;
esac
visionai models
