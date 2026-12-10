#!/bin/bash
# Stáhne nasbíraná data kostry (pose_data.zip, jen čísla bodů, žádné fotky) z JetBota na Mac do složky data/.
#   ./fetch-data.sh [IP]
set -euo pipefail
cd "$(dirname "$0")"
IP="${1:-${JETBOT_IP:-172.20.10.4}}"
mkdir -p data
STAMP=$(date +%Y%m%d-%H%M%S)
[ -f data/pose_data.zip ] && mv data/pose_data.zip "data/pose_data-$STAMP.zip" && echo "Předchozí data zůstávají v data/pose_data-$STAMP.zip"
scp -o ConnectTimeout=10 "jetbot@$IP:jetbot/notebooks/pose/pose_data.zip" data/
ls -lh data/pose_data.zip
echo "Tenhle soubor nahraj do Colabu (notebook 06)."
