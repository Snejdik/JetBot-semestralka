# -*- coding: utf-8 -*-
"""Příznaky z kostry těla pro klasifikátor gest. Sdílí sběr dat (JetBot), trénink (Colab) i jízda (JetBot),
takže model při jízdě dostane přesně totéž, co při tréninku.

Levá a pravá strana se bere v OBRAZE (strana s menším x je první), ne podle anatomie: síť si ze zad často
splete levou a pravou ruku a takhle to nevadí. Gesta se navíc při tréninku zrcadlí (prohodí se i arm_left a
arm_right), takže fungují čelem i zády. Obličej (nos, oči, uši) se nepoužívá: ze zad není vidět.
Závislosti: numpy (a torch jen v make_model).
"""
import glob
import json
import os

import numpy as np

KP = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder',
      'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
      'left_knee', 'right_knee', 'left_ankle', 'right_ankle', 'neck']
IDX = {n: i for i, n in enumerate(KP)}

USED = ['left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'left_hip', 'right_hip']
UI = [IDX[n] for n in USED]
MIRROR = [1, 0, 3, 2, 5, 4, 7, 6]          # po zrcadlení se levá a pravá strana prohodí
UI_SWAPPED = [UI[m] for m in MIRROR]       # pořadí bodů, když je "levé" rameno v obraze vpravo
NPTS = len(USED)
NFEAT = NPTS * 3                           # (x, y, jistota) pro každý bod

THR = 0.12                                 # pod touto jistotou bod nepovažujeme za nalezený
MIN_SCALE = 6.0                            # min. velikost trupu v pixelech (jinak je člověk moc daleko)
CLASSES_DEFAULT = ['none', 'both_up', 'one_up', 't_pose', 'arm_left', 'arm_right']
# ruce dole / obě nahoře (ARM) / jedna nahoře (sleduj) / T-póza (stůj) / ruka vlevo v obraze / ruka vpravo v obraze
SWAP_LABELS = {'arm_left': 'arm_right', 'arm_right': 'arm_left'}     # při zrcadlení se tyhle třídy prohodí


def body_ok(kps):
    """Je vidět alespoň horní část těla (obě ramena)?"""
    return bool(kps[IDX['left_shoulder'], 2] >= THR and kps[IDX['right_shoulder'], 2] >= THR)


def body_scale(kps):
    """Velikost těla v pixelech: délka trupu (střed ramen -> střed boků), jinak odhad ze šířky ramen.
    Délka trupu se při otáčení těla skoro nemění, šířka ramen ano."""
    ls, rs = kps[IDX['left_shoulder'], :2], kps[IDX['right_shoulder'], :2]
    mid = (ls + rs) / 2.0
    if kps[IDX['left_hip'], 2] >= THR and kps[IDX['right_hip'], 2] >= THR:
        hips = (kps[IDX['left_hip'], :2] + kps[IDX['right_hip'], :2]) / 2.0
        return float(np.linalg.norm(hips - mid))
    return float(np.linalg.norm(ls - rs)) * 1.3


def features(kps):
    """kps: pole (18, 3) = x, y [px], jistota. Vrací vektor (NFEAT,) nebo None, když tělo není vidět / je moc malé."""
    if not body_ok(kps):
        return None
    s = body_scale(kps)
    if s < MIN_SCALE:
        return None
    origin = (kps[IDX['left_shoulder'], :2] + kps[IDX['right_shoulder'], :2]) / 2.0
    # první strana = ta, která je v obraze vlevo (nezávisle na tom, jak síť pojmenovala levou a pravou)
    order = UI if kps[IDX['left_shoulder'], 0] <= kps[IDX['right_shoulder'], 0] else UI_SWAPPED
    out = np.zeros((NPTS, 3), dtype=np.float32)
    for j, k in enumerate(order):
        if kps[k, 2] >= THR:
            out[j, 0] = (kps[k, 0] - origin[0]) / s
            out[j, 1] = (kps[k, 1] - origin[1]) / s
            out[j, 2] = min(float(kps[k, 2]), 1.0)
    return np.clip(out, -6.0, 6.0).reshape(-1)


def arm_side_ok(kps, cls):
    """Kontrola popisku při sběru: arm_left = JEDNA ruka natažená do strany vlevo v OBRAZE, arm_right = vpravo.
    Zápěstí musí být od svého ramene aspoň 0,6 délky trupu do strany a zhruba ve výšce ramene (to snese i ruku
    mírně zkrácenou perspektivou); druhá ruka nesmí být taky do strany (to by bylo T). Ostatní třídy se nekontrolují.
    Chrání před zaměněním stran při označování."""
    return explain(kps, cls)[0]


def explain(kps, cls):
    """Jako arm_side_ok, ale vrátí i důvod (česky), proč snímek nesedí. Pro živý ukazatel a statistiku zahozených snímků."""
    if not body_ok(kps):
        return False, 'tělo nenalezeno (nevidím obě ramena)'
    if cls not in ('arm_left', 'arm_right'):
        return True, ''
    s = body_scale(kps)
    sh = sorted([(float(kps[IDX[n], 0]), float(kps[IDX[n], 1])) for n in ('left_shoulder', 'right_shoulder')])
    wr = [(float(kps[IDX[n], 0]), float(kps[IDX[n], 1])) for n in ('left_wrist', 'right_wrist') if kps[IDX[n], 2] >= THR]
    if not wr:
        return False, 'zápěstí není vidět'
    # nejdál natažená ruka na každé straně obrazu: vodorovně od ramene (v délkách trupu) a výška vůči rameni
    ext_l, dy_l = max(((sh[0][0] - w[0]) / s, abs(w[1] - sh[0][1]) / s) for w in wr)
    ext_r, dy_r = max(((w[0] - sh[1][0]) / s, abs(w[1] - sh[1][1]) / s) for w in wr)
    left_out = ext_l >= 0.6 and dy_l <= 0.6
    right_out = ext_r >= 0.6 and dy_r <= 0.6
    if left_out and right_out:
        return False, 'obě ruce jsou do stran (to je T-póza)'
    if cls == 'arm_left':
        if left_out:
            return True, ''
        if right_out:
            return False, 'ruka je na PRAVÉ straně obrazu (tohle je arm_right)'
        return False, 'ruka není dost natažená do strany vlevo (%.1f z 0.6, výška %.1f z 0.6)' % (ext_l, dy_l)
    if right_out:
        return True, ''
    if left_out:
        return False, 'ruka je na LEVÉ straně obrazu (tohle je arm_left)'
    return False, 'ruka není dost natažená do strany vpravo (%.1f z 0.6, výška %.1f z 0.6)' % (ext_r, dy_r)


def mirror_feats(f):
    """Zrcadlení příznaků (N, NFEAT): prohodí levou a pravou stranu a otočí osu x."""
    a = np.array(f, dtype=np.float32).reshape(-1, NPTS, 3)[:, MIRROR, :].copy()
    a[:, :, 0] = -a[:, :, 0]
    return a.reshape(len(a), -1)


def load_dataset(root, classes=None):
    """Načte dávky uložené notebookem 05: root/<třída>/<id>.json.
    Vrací dict: X (N, NFEAT), y (indexy tříd), classes, person, view, dist, batch (pole řetězců)."""
    if classes is None:
        # jen složky s dávkami (*.json): jinak by se jako třída započetla třeba __pycache__, který vznikne při importu modulů
        found = [d for d in sorted(os.listdir(root))
                 if os.path.isdir(os.path.join(root, d)) and not d.startswith(('_', '.'))
                 and glob.glob(os.path.join(root, d, '*.json'))]
        classes = [c for c in CLASSES_DEFAULT if c in found] + [c for c in found if c not in CLASSES_DEFAULT]
    X, y, person, view, dist, batch, mode = [], [], [], [], [], [], []
    for ci, c in enumerate(classes):
        for fn in sorted(glob.glob(os.path.join(root, c, '*.json'))):
            b = json.load(open(fn, encoding='utf-8'))
            for k in b['kps']:
                f = features(np.array(k, dtype=np.float32))
                if f is None:
                    continue
                X.append(f); y.append(ci)
                person.append(str(b.get('person', '?')).strip().lower()); view.append(b.get('view', '?'))   # Honza = honza
                dist.append(str(b.get('dist', '?'))); batch.append(os.path.basename(fn))
                mode.append(b.get('mode', 'letterbox'))
    return {'X': np.array(X, dtype=np.float32).reshape(-1, NFEAT), 'y': np.array(y, dtype=np.int64), 'classes': classes,
            'person': np.array(person), 'view': np.array(view), 'dist': np.array(dist), 'batch': np.array(batch),
            'mode': np.array(mode)}


def make_model(n_classes, hidden=64, p=0.2):
    """Malá síť (MLP) nad příznaky kostry."""
    import torch.nn as nn
    return nn.Sequential(nn.Linear(NFEAT, hidden), nn.ReLU(), nn.Dropout(p),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(p),
                         nn.Linear(hidden, n_classes))
