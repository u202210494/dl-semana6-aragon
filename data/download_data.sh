#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$SCRIPT_DIR"
ARCHIVE_PATH="$DATA_DIR/blood-cells.zip"
URL="https://www.kaggle.com/api/v1/datasets/download/paultimothymooney/blood-cells"

echo "[INFO] Downloading dataset to $ARCHIVE_PATH"
curl -L -o "$ARCHIVE_PATH" "$URL"

if [[ -f "$ARCHIVE_PATH" ]]; then
  echo "[INFO] Unzipping $ARCHIVE_PATH into $DATA_DIR"
  unzip -oq "$ARCHIVE_PATH" -d "$DATA_DIR"
  EXTRACTED_DIR="$DATA_DIR/dataset2-master/dataset2-master"
  if [[ -d "$EXTRACTED_DIR" ]]; then
    echo "[INFO] Flattening extracted dataset into $DATA_DIR"
    mv "$EXTRACTED_DIR"/* "$DATA_DIR/"
    rm -rf "$DATA_DIR/dataset2-master"
  fi
  echo "[INFO] Removing archive $ARCHIVE_PATH"
  rm -f "$ARCHIVE_PATH"
  if [[ -d "$DATA_DIR/dataset-master" ]]; then
    echo "[INFO] Removing unused dataset folder $DATA_DIR/dataset-master"
    rm -rf "$DATA_DIR/dataset-master"
  fi
  echo "[DONE] Dataset downloaded and extracted to $DATA_DIR"
else
  echo "[ERROR] Download failed; archive not found at $ARCHIVE_PATH"
  exit 2
fi
