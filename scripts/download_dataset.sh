#!/bin/bash
# Download the dataset from Google Drive and prepare it for VIPE.
#
# Usage:
#   bash scripts/download_dataset.sh [OUTPUT_DIR]
#
# Default output: ./data/scene

set -euo pipefail

OUTPUT_DIR="${1:-./data/scene}"

GDRIVE_FOLDER_ID="1wPpU0irWLunZCCKR5TSk_bhofioQQ8eV"
GDRIVE_URL="https://drive.google.com/drive/folders/${GDRIVE_FOLDER_ID}"

echo "=== Downloading dataset from Google Drive ==="
echo "    Source:  ${GDRIVE_URL}"
echo "    Output:  ${OUTPUT_DIR}"

mkdir -p "${OUTPUT_DIR}"

gdown --folder "${GDRIVE_URL}" -O "${OUTPUT_DIR}" --remaining-ok

# Show what we got
NUM_FILES=$(find "${OUTPUT_DIR}" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l)
echo ""
echo "=== Download complete ==="
echo "    ${NUM_FILES} image files in ${OUTPUT_DIR}"

if [ "${NUM_FILES}" -eq 0 ]; then
    echo "WARNING: No image files found. Check if Google Drive downloaded correctly."
    echo "         You may need to authenticate gdown: gdown --folder <URL> --cookies-file cookies.txt"
    exit 1
fi

# Print first and last file to confirm ordering
echo "    First: $(ls "${OUTPUT_DIR}"/*.{jpg,jpeg,png,JPG,JPEG,PNG} 2>/dev/null | head -1)"
echo "    Last:  $(ls "${OUTPUT_DIR}"/*.{jpg,jpeg,png,JPG,JPEG,PNG} 2>/dev/null | tail -1)"
