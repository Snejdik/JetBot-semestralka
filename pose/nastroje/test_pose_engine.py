# -*- coding: utf-8 -*-
"""Test dekódování kostry (pose_engine.decode) proti pomalé referenční smyčce a test vložení do čtverce.
Spouští se v kontejneru JetBota (potřebuje cv2, torch, tensorrt jen kvůli importu; kameru ani engine nepoužívá):
    docker exec -w /workspace/jetbot/notebooks/pose jetbot_jupyter python3 test_pose_engine.py"""
import numpy as np

import pose_engine as pe

MAP, SIZE = pe.MAP, pe.SIZE


def decode_reference(cm, tf=(1, 1, 0, 0, 0, 0)):
    """Původní (pomalá) verze po bodech: slouží jako vzor správného výsledku."""
    sx, sy, ox, oy, cx, cy = tf
    out = np.zeros((18, 3), dtype=np.float32)
    for k in range(18):
        h = cm[k]
        j = int(h.argmax())
        y, x = divmod(j, MAP)
        y0, y1, x0, x1 = max(0, y - 1), min(MAP, y + 2), max(0, x - 1), min(MAP, x + 2)
        win = np.clip(h[y0:y1, x0:x1], 0, None)
        s = float(win.sum())
        if s > 1e-6:
            ys, xs = np.mgrid[y0:y1, x0:x1]
            fx, fy = float((win * xs).sum()) / s, float((win * ys).sum()) / s
        else:
            fx, fy = float(x), float(y)
        px, py = (fx + 0.5) / MAP * SIZE, (fy + 0.5) / MAP * SIZE
        out[k] = ((px - ox) / sx + cx, (py - oy) / sy + cy, float(h[y, x]))
    return out


def test_decode_matches_reference_on_random_heatmaps():
    rng = np.random.RandomState(1)
    tfs = [(1, 1, 0, 0, 0, 0), (0.35, 0.35, 0, 49, 0, 0), (0.62, 0.62, 0, 0, 140, 0)]
    for t in range(200):
        cm = rng.rand(18, MAP, MAP).astype(np.float32) * rng.choice([0.05, 1.0])
        if t % 4 == 0:
            cm -= 0.5                                       # záporné hodnoty (maximum může být ≤ 0)
        for k in range(18):                                 # špičky i na okrajích mapy
            if rng.rand() < 0.5:
                cm[k, rng.choice([0, MAP - 1, rng.randint(MAP)]), rng.choice([0, MAP - 1, rng.randint(MAP)])] += 2.0
        for tf in tfs:
            a, b = pe.PoseEngine.decode(cm, tf), decode_reference(cm, tf)
            assert np.allclose(a, b, atol=1e-3), (t, tf, np.abs(a - b).max())


def test_decode_all_zero_and_all_negative():
    for cm in (np.zeros((18, MAP, MAP), np.float32), -np.ones((18, MAP, MAP), np.float32)):
        assert np.allclose(pe.PoseEngine.decode(cm), decode_reference(cm), atol=1e-3)


def test_fit_square_roundtrip_all_modes():
    frame = np.zeros((360, 640, 3), np.uint8)
    for mode in ('letterbox', 'squash', 'center'):
        img, (sx, sy, ox, oy, cx, cy) = pe.fit_square(frame, mode)
        assert img.shape == (SIZE, SIZE, 3)
        for X, Y in ((320, 180), (100, 50), (500, 300)):    # souřadnice snímku -> čtverec -> zpět
            x224, y224 = X * sx + ox - cx * sx, Y * sy + oy - cy * sy
            assert abs((x224 - ox) / sx + cx - X) < 1e-6 and abs((y224 - oy) / sy + cy - Y) < 1e-6


# ---------------- více lidí (PAF) ----------------
LAYOUT = {'nose': (0, -8), 'left_eye': (-1, -9), 'right_eye': (1, -9), 'left_ear': (-2.5, -8), 'right_ear': (2.5, -8),
          'left_shoulder': (-4, -3), 'right_shoulder': (4, -3), 'left_elbow': (-5, 2), 'right_elbow': (5, 2),
          'left_wrist': (-7, 6), 'right_wrist': (7, 6), 'left_hip': (-3, 7), 'right_hip': (3, 7),
          'left_knee': (-3, 13), 'right_knee': (3, 13), 'left_ankle': (-3, 19), 'right_ankle': (3, 19), 'neck': (0, -3)}


def person_points(cx, cy, s=1.0):
    return [(cx + LAYOUT[n][0] * s, cy + LAYOUT[n][1] * s) for n in pe.KP]


def scene(people, order='yx', sign=1.0, drop=()):
    """Syntetické heatmapy a PAF pro seznam lidí [(cx, cy, scale)]. drop = indexy kloubů, které síť "nenajde"."""
    cm = np.zeros((18, MAP, MAP), np.float32)
    paf = np.zeros((42, MAP, MAP), np.float32)
    gy, gx = np.mgrid[0:MAP, 0:MAP]
    for cx, cy, s in people:
        pts = person_points(cx, cy, s)
        for k, (x, y) in enumerate(pts):
            if k not in drop:
                cm[k] = np.maximum(cm[k], np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * 1.3 ** 2)))
        for li, (a, b) in enumerate(pe.SKELETON):
            (ax, ay), (bx, by) = pts[a], pts[b]
            L = float(np.hypot(bx - ax, by - ay))
            dx, dy = (bx - ax) / L, (by - ay) / L
            t_ = np.clip(((gx - ax) * dx + (gy - ay) * dy), 0, L)
            dist = np.hypot(gx - (ax + t_ * dx), gy - (ay + t_ * dy))
            m = dist <= 1.6
            v0, v1 = (dy, dx) if order == 'yx' else (dx, dy)
            paf[2 * li][m] = sign * v0
            paf[2 * li + 1][m] = sign * v1
    return cm, paf, [person_points(*p) for p in people]


def match(kps, truth, tol=3.0):
    """Je každý nalezený kloub (jistota > 0) do `tol` px od pravdy (px = 4 * buňka + 2)?"""
    bad = 0
    for k, (x, y) in enumerate(truth):
        if kps[k, 2] > 0 and (abs(kps[k, 0] - (4 * x + 2)) > tol or abs(kps[k, 1] - (4 * y + 2)) > tol):
            bad += 1
    return bad


def test_topology_is_available():
    assert len(pe.SKELETON) == 21, 'chybí Pose-ResNet18-Body/human_pose.json (testuje se na JetBotu)'


def test_two_people_are_separated_into_two_skeletons():
    cm, paf, truth = scene([(14, 20, 1.0), (41, 20, 1.0)])
    ps = pe.PoseEngine.decode_multi(cm, paf)
    assert len(ps) == 2, len(ps)
    left, right = sorted(ps, key=lambda k: k[pe.IDX['neck'], 0])
    assert (left[:, 2] > 0).sum() == 18 and (right[:, 2] > 0).sum() == 18
    assert match(left, truth[0]) == 0 and match(right, truth[1]) == 0              # nic se nepomíchalo mezi lidmi


def test_close_and_overlapping_people_still_split():
    cm, paf, truth = scene([(20, 20, 1.0), (32, 20, 1.0)])                          # těsně vedle sebe (ruce se skoro dotýkají)
    ps = pe.PoseEngine.decode_multi(cm, paf)
    assert len(ps) == 2
    for kps in ps:
        assert any(match(kps, tr) == 0 for tr in truth)


def test_missing_joints_do_not_break_person():
    cm, paf, truth = scene([(14, 20, 1.0), (41, 20, 1.0)], drop=(pe.IDX['left_wrist'], pe.IDX['right_ankle'], pe.IDX['nose']))
    ps = pe.PoseEngine.decode_multi(cm, paf)
    assert len(ps) == 2 and all((k[:, 2] > 0).sum() >= 14 for k in ps)


def test_paf_axis_order_and_sign_are_respected():
    for order in ('yx', 'xy'):
        for sign in (1.0, -1.0):
            cm, paf, truth = scene([(14, 20, 1.0), (41, 20, 1.0)], order, sign)
            good = pe.PoseEngine.decode_multi(cm, paf, order=order, sign=sign)
            assert len(good) == 2, (order, sign)
            wrong = pe.PoseEngine.decode_multi(cm, paf, order='xy' if order == 'yx' else 'yx', sign=sign)
            assert not (len(wrong) == 2 and all((k[:, 2] > 0).sum() == 18 for k in wrong)), (order, sign)


def test_single_person_is_one_skeleton():
    cm, paf, truth = scene([(28, 20, 1.2)])
    ps = pe.PoseEngine.decode_multi(cm, paf)
    assert len(ps) == 1 and (ps[0][:, 2] > 0).sum() == 18 and match(ps[0], [(28 + (x - 28) * 1.0, y) for x, y in truth[0]]) == 0


def test_calibration_finds_axis_order_and_sign():
    import tempfile, os
    old = pe.PAF_CFG_FILE
    pe.PAF_CFG_FILE = os.path.join(tempfile.mkdtemp(), 'paf_cfg.json')
    try:
        for order in ('yx', 'xy'):
            for sign in (1.0, -1.0):
                eng = pe.PoseEngine.__new__(pe.PoseEngine)
                eng._cal, eng._cal_n, eng.paf_cfg = {}, 0, None
                cm, paf, _ = scene([(28, 20, 1.2)], order, sign)
                for _ in range(16):
                    eng._calibrate(cm, paf)
                assert eng.paf_cfg == (order, sign), (order, sign, eng.paf_cfg, eng._cal)
        assert os.path.exists(pe.PAF_CFG_FILE)
    finally:
        pe.PAF_CFG_FILE = old


def test_calibration_waits_without_a_clear_person():
    eng = pe.PoseEngine.__new__(pe.PoseEngine)
    eng._cal, eng._cal_n, eng.paf_cfg = {}, 0, None
    cm = np.zeros((18, MAP, MAP), np.float32)
    for _ in range(40):
        eng._calibrate(cm, np.zeros((42, MAP, MAP), np.float32))
    assert eng.paf_cfg is None


def person_kp(points):
    kp = np.zeros((18, 3), np.float32)
    for name, (x, y) in points.items():
        kp[pe.IDX[name]] = (x, y, 0.8)
    return kp


def test_merge_joins_skeleton_split_in_two_halves():
    a = person_kp({'left_shoulder': (290, 120), 'left_elbow': (270, 160), 'left_hip': (295, 200)})
    b = person_kp({'right_shoulder': (350, 122), 'right_elbow': (372, 160), 'right_hip': (345, 200)})
    out = pe.PoseEngine.merge_fragments([a, b])
    assert len(out) == 1 and pe.PoseEngine.has_shoulders(out[0]) and int((out[0][:, 2] > 0).sum()) == 6


def test_merge_does_not_join_two_distant_people_or_overlapping_ones():
    a = person_kp({'left_shoulder': (80, 120), 'left_hip': (85, 190)})
    b = person_kp({'right_shoulder': (500, 122), 'right_hip': (495, 190)})
    assert len(pe.PoseEngine.merge_fragments([a, b])) == 2
    c = person_kp({'left_shoulder': (290, 120), 'nose': (300, 80)})
    d = person_kp({'right_shoulder': (350, 122), 'nose': (340, 80)})
    assert len(pe.PoseEngine.merge_fragments([c, d])) == 2


def test_merge_keeps_whole_people_untouched():
    a = person_kp({'left_shoulder': (80, 120), 'right_shoulder': (140, 120)})
    b = person_kp({'left_shoulder': (400, 120), 'right_shoulder': (470, 120)})
    assert len(pe.PoseEngine.merge_fragments([a, b])) == 2


if __name__ == '__main__':
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn(); print('ok     ', name)
            except Exception as e:
                fails += 1; print('SELHAL ', name, repr(e))
    print('hotovo, selhalo:', fails)
    raise SystemExit(1 if fails else 0)
