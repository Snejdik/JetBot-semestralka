# -*- coding: utf-8 -*-
"""Diagnostika kostry bez motorů: porovná 3 způsoby vložení záběru do čtverce 224x224.
Spouští se v kontejneru: docker exec -e PYTHONIOENCODING=utf-8 jetbot_jupyter python3 /workspace/jetbot/notebooks/pose/check_pose.py [sekund_na_rezim]
Výsledek (číslo a snímky s kostrou) zůstává na JetBotu v ~/jetbot/notebooks/pose/out/, nic se nestahuje."""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, '/workspace/jetbot/notebooks/pose')
sys.path.insert(0, '/workspace/jetbot/notebooks/gestures')
from pose_engine import PoseEngine, KP, IDX, draw          # noqa: E402
from gesture_cam import GestureCamera                      # noqa: E402

SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
THR = 0.15
os.makedirs('/workspace/jetbot/notebooks/pose/out', exist_ok=True)
os.chdir('/workspace/jetbot/notebooks/gestures')          # camera_settings.json

pose = PoseEngine()
cam = GestureCamera.instance(preview=False)
cam.ui_enabled = False
for _ in range(10):                                        # zahřátí
    pose(cam.corr.full(cam.raw))

for mode in ('letterbox', 'squash', 'center'):
    t_end = time.time() + SECONDS
    n = 0
    n_kp, conf_sh, conf_wr, found = [], [], [], 0
    best = (-1.0, None, None)
    last = None
    while time.time() < t_end:
        raw = cam.raw
        if raw is None or raw is last:
            time.sleep(0.005)
            continue
        last = raw
        full = cam.corr.full(raw)                          # narovnaný široký záběr 640x360
        kps = pose(full, mode)
        n += 1
        n_kp.append(int((kps[:, 2] >= THR).sum()))
        conf_sh.append(float(min(kps[IDX['left_shoulder'], 2], kps[IDX['right_shoulder'], 2])))
        conf_wr.append(float(max(kps[IDX['left_wrist'], 2], kps[IDX['right_wrist'], 2])))
        found += int(kps[IDX['left_shoulder'], 2] >= THR and kps[IDX['right_shoulder'], 2] >= THR)
        score = float(kps[:, 2].sum())
        if score > best[0]:
            best = (score, full, kps)
    if best[1] is not None:
        cv2.imwrite('/workspace/jetbot/notebooks/pose/out/%s.jpg' % mode, draw(best[1], best[2], THR))
    print('%-9s %3.0f fps | bodu nad prahem prum. %.1f/18 | ramena oba nalezena %3.0f %% | jistota ramen %.2f, zapesti %.2f | engine %.1f ms'
          % (mode, n / SECONDS, np.mean(n_kp) if n_kp else 0, 100.0 * found / max(n, 1),
             np.mean(conf_sh) if conf_sh else 0, np.mean(conf_wr) if conf_wr else 0, pose.ms))
cam.stop()
print('hotovo, snimky s kostrou: ~/jetbot/notebooks/pose/out/')
