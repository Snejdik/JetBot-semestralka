# -*- coding: utf-8 -*-
"""Test měření natočení z obrazu (pose_odom.py) na uměle vykreslených pohledech. Potřebuje numpy a cv2:
    docker exec -w /workspace/jetbot/notebooks/pose jetbot_jupyter python3 test_pose_odom.py"""
import math

import cv2
import numpy as np

from pose_odom import YawMeter

F = 320.0 / math.tan(math.radians(50.0))
W, H, PPD = 640, 360, 8.0                          # panorama: 8 px na stupeň


def panorama(seed=3):
    rng = np.random.RandomState(seed)
    p = np.zeros((900, int(360 * PPD)), np.float32)
    for sigma, amp in ((3.0, 1.0), (12.0, 2.0)):
        n = cv2.GaussianBlur(rng.rand(*p.shape).astype(np.float32), (0, 0), sigma)
        p += amp * (n - n.mean()) / n.std()
    return np.clip(128 + 25 * p, 0, 255).astype(np.uint8)


def view(pano, yaw_deg, dy=0, noise=0.0, light=1.0):
    """Pohled přímkové (narovnané) kamery natočené o yaw_deg doprava na válcové panorama."""
    u, v = np.meshgrid(np.arange(W) - (W - 1) / 2.0, np.arange(H) - (H - 1) / 2.0 + dy)
    ang = np.degrees(np.arctan(u / F)) + yaw_deg + 180.0
    height = v / np.sqrt(1.0 + (u / F) ** 2)
    img = cv2.remap(pano, (ang * PPD).astype(np.float32), (height * (PPD * 180 / math.pi / F) + 450).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(np.float32) * light
    if noise:
        img += np.random.RandomState(int(yaw_deg * 10) % 1000).randn(H, W) * noise
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def test_measures_turn_in_both_directions():
    m, p = YawMeter(F), panorama()
    a = m.prepare(view(p, 0))
    for deg in (-55, -40, -25, -12, -5, 0, 5, 12, 25, 40, 55):
        yaw, score = m.offset(a, m.prepare(view(p, deg, dy=6, noise=3.0, light=0.9)))
        assert score > 0.55 and abs(yaw - deg) < 2.5, (deg, yaw, score)


def test_sign_hint_and_unrelated_views_give_low_score():
    m, p = YawMeter(F), panorama()
    a = m.prepare(view(p, 0))
    yaw, score = m.offset(a, m.prepare(view(p, 30)), sign=1)
    assert score > 0.7 and abs(yaw - 30) < 2.0
    for deg in (120, 180, -140):
        assert m.offset(a, m.prepare(view(p, deg)))[1] < 0.55, deg


def test_blank_wall_is_rejected():
    m = YawMeter(F)
    flat = np.full((H, W, 3), 120, np.uint8)
    assert m.offset(m.prepare(flat), m.prepare(flat))[1] == 0.0


if __name__ == '__main__':
    names = sorted(n for n in dir() if n.startswith('test_'))
    failed = 0
    for n in names:
        try:
            globals()[n](); print('ok     ', n)
        except AssertionError as e:
            failed += 1; print('SELHALO', n, e)
    print('%d testu, %d selhalo' % (len(names), failed))
    raise SystemExit(1 if failed else 0)
