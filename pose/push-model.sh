#!/bin/bash
# Nahraje natrénovaný klasifikátor gest z Colabu (pose_gesture.pth + pose_gesture.json) na JetBota.
#   ./push-model.sh [složka_se_soubory] [IP]     (výchozí ~/Downloads)
set -euo pipefail
SRC="${1:-$HOME/Downloads}"
IP="${2:-${JETBOT_IP:-172.20.10.4}}"
for f in pose_gesture.pth pose_gesture.json; do
  [ -f "$SRC/$f" ] || { echo "Chybí $SRC/$f (stáhni ho z Colabu)"; exit 1; }
done
cd "$(dirname "$0")"
mkdir -p models && cp "$SRC/pose_gesture.pth" "$SRC/pose_gesture.json" models/   # kopie na Macu pro zálohu
scp -o ConnectTimeout=10 models/pose_gesture.pth models/pose_gesture.json "jetbot@$IP:jetbot/notebooks/pose/"
echo "Hotovo. Otevři notebook 07 (notebooks/pose) a spusť ho. Model kostry (TensorRT engine) už na JetBotu je."
