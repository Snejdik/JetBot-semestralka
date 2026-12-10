# -*- coding: utf-8 -*-
"""Diagnostika víceosobní kostry bez motorů: kolik lidí kostra v záběru najde a jestli se zkalibroval směr map spojení (PAF).
Spouští se v kontejneru (kamera musí být volná: zavři notebooky s kamerou):
    docker exec -e PYTHONIOENCODING=utf-8 jetbot_jupyter python3 /workspace/jetbot/notebooks/pose/check_multi.py [sekund]
1) Postav se na ~3 s do záběru SÁM: tím se zkalibruje (výsledek se uloží do paf_cfg.json).
2) Pak se postavte do záběru DVA a zkuste, jestli vypíše "2".
Nic se neukládá kromě paf_cfg.json (jedno malé číslo), žádné snímky."""
import os
import sys
import time

sys.path.insert(0, '/workspace/jetbot/notebooks/pose')
sys.path.insert(0, '/workspace/jetbot/notebooks/gestures')
os.chdir('/workspace/jetbot/notebooks/gestures')
from pose_engine import PoseEngine                          # noqa: E402
from gesture_cam import GestureCamera                       # noqa: E402

SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
pose = PoseEngine()
cam = GestureCamera.instance(preview=False)
cam.ui_enabled = False
cam.square_enabled = False
print('PAF konfigurace:', pose.paf_cfg or 'zatím nezkalibrováno (postav se sám do záběru)')
last, t_end, t_print, hist = None, time.time() + SECONDS, time.time() + 1.0, {}
while time.time() < t_end:
    raw = cam.raw
    if raw is None or raw is last:
        time.sleep(0.003)
        continue
    last = raw
    ps = pose.persons(cam.corr.full(raw), 'letterbox')
    hist[len(ps)] = hist.get(len(ps), 0) + 1
    if time.time() >= t_print:
        t_print += 1.0
        info = []
        for k in sorted(ps, key=lambda q: q[5, 0]):               # zleva doprava: střed ramen x [px] a velikost těla (rameno-rameno)
            ok = k[5, 2] > 0 and k[6, 2] > 0
            info.append('x=%3.0f, %2d bodů%s' % ((k[5, 0] + k[6, 0]) / 2.0 if ok else k[:, 0][k[:, 2] > 0].mean(),
                                                  int((k[:, 2] > 0).sum()), '' if ok else ', bez ramen'))
        print('lidí v záběru: %d   [%s]' % (len(ps), ' | '.join(info)))
cam.stop()
print('souhrn (počet lidí: snímků):', hist, '| paf_cfg =', pose.paf_cfg)
