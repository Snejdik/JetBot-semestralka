# -*- coding: utf-8 -*-
"""Test příznaků a tréninku na syntetických kostrách (bez fotek a bez kamery). Spouští se tam, kde je numpy + torch:
    docker exec -w /workspace/jetbot/notebooks/pose jetbot_jupyter python3 test_pose_train.py
Ověřuje hlavně: (1) příznaky nezávisí na tom, jak síť pojmenovala levou a pravou stranu,
(2) zrcadlení prohazuje arm_left a arm_right, (3) trénink se naučí gesta, (4) naučené gesto funguje i zrcadlově."""
import numpy as np

import pose_features as pf
import pose_train as pt

rng = np.random.RandomState(0)
CLASSES = pf.CLASSES_DEFAULT


def skeleton(cls, flip=False, swap_names=False, torso=90.0):
    """Syntetická kostra zepředu v obraze 640x360. Souřadnice v px; 'levá' strana je v obraze vlevo."""
    s = torso
    arms = {'down': ((38, 40), (40, 80)), 'up': ((45, -30), (45, -75)), 'out': ((90, 0), (140, 0))}
    left, right = {'none': ('down', 'down'), 'both_up': ('up', 'up'), 'one_up': ('up', 'down'),
                   't_pose': ('out', 'out'), 'arm_left': ('out', 'down'), 'arm_right': ('down', 'out')}[cls]
    if cls == 'one_up' and rng.rand() < 0.5:
        left, right = right, left
    p = np.zeros((18, 3), dtype=np.float32)
    cx, cy = 320 + rng.uniform(-60, 60), 150 + rng.uniform(-20, 20)
    k = s / 90.0 * rng.uniform(0.8, 1.2)

    def put(i, dx, dy):
        p[i] = (cx + dx * k + rng.randn() * 3, cy + dy * k + rng.randn() * 3, rng.uniform(0.4, 0.95))
    put(5, -35, 0); put(6, 35, 0); put(11, -25, 90); put(12, 25, 90)
    (ex, ey), (wx, wy) = arms[left]; put(7, -ex, ey); put(9, -wx, wy)
    (ex, ey), (wx, wy) = arms[right]; put(8, ex, ey); put(10, wx, wy)
    if flip:                                                  # zrcadlový obraz scény
        p[:, 0] = 640 - p[:, 0]
    if swap_names:                                            # síť prohodí levá <-> pravá (typicky ze zad)
        for a, b in ((5, 6), (7, 8), (9, 10), (11, 12)):
            p[[a, b]] = p[[b, a]]
    return p


def make(n_per_class, **kw):
    X, y = [], []
    for ci, c in enumerate(CLASSES):
        for _ in range(n_per_class):
            f = pf.features(skeleton(c, **kw))
            assert f is not None
            X.append(f); y.append(ci)
    return np.array(X), np.array(y)


def test_features_ignore_anatomical_names():
    for c in CLASSES:
        a = skeleton(c)
        b = a.copy()
        for i, j in ((5, 6), (7, 8), (9, 10), (11, 12)):
            b[[i, j]] = b[[j, i]]
        assert np.allclose(pf.features(a), pf.features(b), atol=1e-5), c


def test_mirror_feats_matches_mirrored_scene():
    for c in CLASSES:
        p = skeleton(c)
        m = p.copy()
        m[:, 0] = 640 - m[:, 0]                               # tatáž scéna zrcadlově
        assert np.allclose(pf.features(m), pf.mirror_feats(pf.features(p)[None])[0], atol=1e-4), c


def test_swap_vector_swaps_only_arm_classes():
    sv = pt.swap_vector(CLASSES)
    for i, c in enumerate(CLASSES):
        if c == 'arm_left':
            assert CLASSES[sv[i]] == 'arm_right'
        elif c == 'arm_right':
            assert CLASSES[sv[i]] == 'arm_left'
        else:
            assert sv[i] == i


def test_training_learns_and_is_mirror_and_label_swap_robust():
    X, y = make(150)
    Xt, yt = make(60)
    model, hist = pt.train(X, y, CLASSES, epochs=40, device='cpu', verbose=False)
    acc = pt.accuracy(model, Xt, yt)
    print('syntetická přesnost %.3f' % acc)
    assert acc > 0.95
    Xs, ys = make(60, swap_names=True)                        # prohozené názvy stran (jako ze zad)
    assert pt.accuracy(model, Xs, ys) > 0.95
    Xf, yf = make(60, flip=True)                              # zrcadlená scéna: arm_left <-> arm_right
    sv = pt.swap_vector(CLASSES)
    yf_swapped = np.array([sv[v] for v in yf])
    assert pt.accuracy(model, Xf, yf_swapped) > 0.95


def test_training_with_validation_on_default_device():
    """Colab s GPU: model je na GPU a validace běží uprostřed tréninku (dřív RuntimeError: tensor na CPU vs GPU)."""
    X, y = make(40)
    model, hist = pt.train(X, y, CLASSES, epochs=2, X_val=X, y_val=y, verbose=False, min_steps=1)   # device=None
    assert len(hist['val_acc']) == 2 and 0.0 <= hist['val_acc'][-1] <= 1.0
    assert 0.0 <= pt.accuracy(model, X, y) <= 1.0                          # model je po tréninku na CPU


def test_load_dataset_ignores_non_class_folders():
    """Složka __pycache__ (vznikne v Colabu při importu pose_features) se nesmí stát sedmou třídou."""
    import json, os, tempfile
    root = tempfile.mkdtemp()
    for c in CLASSES:
        os.makedirs(os.path.join(root, c))
        json.dump({'person': 'x', 'kps': [skeleton(c).tolist() for _ in range(3)]}, open(os.path.join(root, c, 'a.json'), 'w'))
    os.makedirs(os.path.join(root, '__pycache__'))
    os.makedirs(os.path.join(root, 'prazdna_slozka'))
    D = pf.load_dataset(root)
    assert D['classes'] == CLASSES and len(D['y']) == 3 * len(CLASSES)
    assert pf.load_dataset(root, classes=CLASSES)['classes'] == CLASSES


def test_arm_side_check():
    for flip in (False, True):
        for swap_names in (False, True):
            left = skeleton('arm_left', flip=flip, swap_names=swap_names)
            right = skeleton('arm_right', flip=flip, swap_names=swap_names)
            want_left = 'arm_right' if flip else 'arm_left'    # zrcadlení prohodí stranu v obraze
            want_right = 'arm_left' if flip else 'arm_right'
            assert pf.arm_side_ok(left, want_left) and not pf.arm_side_ok(left, want_right)
            assert pf.arm_side_ok(right, want_right) and not pf.arm_side_ok(right, want_left)
    assert pf.arm_side_ok(skeleton('none'), 'none')
    assert not pf.arm_side_ok(skeleton('none'), 'arm_left')    # ruce dole nejsou arm_left
    assert not pf.arm_side_ok(skeleton('none'), 'arm_right')


def test_arm_side_check_tolerates_foreshortened_arm_and_rejects_t_pose():
    """Skutečný případ z JetBota: ruka natažená vlevo, ale perspektivou zkrácená (zápěstí jen ~0,8 trupu od ramene)."""
    p = skeleton('arm_left')
    s = pf.body_scale(p)
    shoulder_x = min(p[5, 0], p[6, 0])
    wr = 9 if p[9, 0] < p[10, 0] else 10                       # zápěstí vlevo v obraze
    p[wr, 0] = shoulder_x - 0.8 * s
    assert pf.arm_side_ok(p, 'arm_left') and not pf.arm_side_ok(p, 'arm_right')
    p[wr, 0] = shoulder_x - 0.4 * s                            # ruka sotva od těla: to už není gesto
    assert not pf.arm_side_ok(p, 'arm_left')
    t = skeleton('t_pose')                                     # obě ruce do stran = T, ne arm_left / arm_right
    assert not pf.arm_side_ok(t, 'arm_left') and not pf.arm_side_ok(t, 'arm_right')


def test_explain_gives_readable_reasons():
    ok, why = pf.explain(skeleton('arm_left'), 'arm_left')
    assert ok and why == ''
    ok, why = pf.explain(skeleton('arm_left'), 'arm_right')
    assert not ok and 'LEVÉ' in why
    ok, why = pf.explain(skeleton('none'), 'arm_left')
    assert not ok and 'není dost natažená' in why
    ok, why = pf.explain(skeleton('t_pose'), 'arm_right')
    assert not ok and 'T-póza' in why
    p = skeleton('none'); p[5, 2] = 0.0
    ok, why = pf.explain(p, 'none')
    assert not ok and 'tělo' in why
    assert pf.explain(skeleton('one_up'), 'one_up') == (True, '')      # ostatní třídy: jen tělo musí být vidět


def test_body_not_found_returns_none():
    p = skeleton('none')
    p[5, 2] = 0.01
    assert pf.features(p) is None
    q = skeleton('none', torso=2.0)
    assert pf.features(q) is None                             # moc malé / daleko


def test_split_by_batch_keeps_batches_whole():
    D = {'y': np.array([0] * 8 + [1] * 8), 'classes': ['a', 'b'],
         'batch': np.array(['a%d' % (i // 2) for i in range(8)] + ['b%d' % (i // 2) for i in range(8)])}
    tr, va = pt.split_by_batch(D, every=2)
    assert tr.sum() + va.sum() == 16 and va.sum() > 0
    assert not set(D['batch'][tr]) & set(D['batch'][va])


if __name__ == '__main__':
    failed = 0
    for n in sorted(k for k in dir() if k.startswith('test_')):
        try:
            globals()[n](); print('ok     ', n)
        except AssertionError as e:
            failed += 1; print('SELHALO', n, e)
    print('hotovo, selhalo: %d' % failed)
    raise SystemExit(1 if failed else 0)
