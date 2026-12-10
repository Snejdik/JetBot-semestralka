#!/bin/bash
# Nahraje moduly a notebooky 1_sber_dat a 3_zive_gesta (kostra, gesta na dálku) na JetBota do ~/jetbot/notebooks/pose/
# (v Jupyteru: notebooks/pose, vedle notebooks/gestures s modulem kamery). Složku gestures nemění.
#   ./deploy.sh [IP]      (výchozí 172.20.10.4, případně proměnná JETBOT_IP)
# Pozor: přepíše notebooky 1_sber_dat a 3_zive_gesta na JetBotu. Jejich karty v prohlížeči nejdřív zavři (autosave by je vrátil na starou verzi).
# Data (pose_data/), model ani pose_config.json nepřepisuje.
set -euo pipefail
cd "$(dirname "$0")"
IP="${1:-${JETBOT_IP:-172.20.10.4}}"
R="jetbot@$IP"
SSH_OPTS=(-o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new)

ssh "${SSH_OPTS[@]}" "$R" 'mkdir -p ~/jetbot/notebooks/pose/nastroje'
scp "${SSH_OPTS[@]}" pose_engine.py pose_features.py pose_train.py pose_control.py pose_drive.py pose_odom.py pose_config.py pose_track.py \
    1_sber_dat.ipynb 3_zive_gesta.ipynb "$R:jetbot/notebooks/pose/"
scp "${SSH_OPTS[@]}" nastroje/*.py "$R:jetbot/notebooks/pose/nastroje/"
echo "Hotovo. V Jupyteru (http://$IP:8888) otevři notebooks/pose/."
echo "Notebook 06 (trénink) se nahrává do Colabu ručně: Soubor -> Nahrát."
