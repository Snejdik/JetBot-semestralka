# -*- coding: utf-8 -*-
"""Kostra těla na JetBotu: ResNet18 pose (trt_pose, ONNX z jetson-inference) v TensorRT.

Vstup 224x224 RGB, výstup 18 heatmap 56x56 (+ 42 map PAF, tady nepotřeba: počítáme jednoho člověka).
Body: viz KP (COCO + neck). Souřadnice jdou vrátit v pixelech zdrojového snímku.
Nemění soubory v gestures/ (modul kamery). Běží v kontejneru jetbot_jupyter (Python 3.6, TensorRT 7.1).
"""
import json
import math
import os
import time
from collections import defaultdict

import cv2
import numpy as np
import tensorrt as trt
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, 'pose_resnet18_body_fp16.engine')
TOPOLOGY = os.path.join(HERE, 'Pose-ResNet18-Body', 'human_pose.json')
PAF_CFG_FILE = os.path.join(HERE, 'paf_cfg.json')      # směr kanálů PAF zjištěný za běhu (viz PoseEngine._calibrate)

KP = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder',
      'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
      'left_knee', 'right_knee', 'left_ankle', 'right_ankle', 'neck']
IDX = {n: i for i, n in enumerate(KP)}
try:
    SKELETON = [(a - 1, b - 1) for a, b in json.load(open(TOPOLOGY))['skeleton']]
except Exception:
    SKELETON = []

SIZE, MAP = 224, 56


def fit_square(frame, mode='letterbox'):
    """Vloží (široký) snímek do čtverce 224x224. Vrací (obraz, (sx, sy, ox, oy, cx, cy)):
    x_snimku = (x224 - ox) / sx + cx,  y_snimku = (y224 - oy) / sy + cy."""
    h, w = frame.shape[:2]
    if mode == 'squash':                                   # roztáhne na čtverec (mění poměr stran)
        return cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA), (SIZE / float(w), SIZE / float(h), 0, 0, 0, 0)
    if mode == 'center':                                   # vezme jen střední čtverec
        s = min(w, h)
        x0, y0 = (w - s) // 2, (h - s) // 2
        sq = frame[y0:y0 + s, x0:x0 + s]
        k = SIZE / float(s)
        return cv2.resize(sq, (SIZE, SIZE), interpolation=cv2.INTER_AREA), (k, k, 0, 0, x0, y0)
    k = SIZE / float(max(w, h))                            # letterbox: celý záběr, černé pruhy
    nw, nh = int(round(w * k)), int(round(h * k))
    small = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    ox, oy = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = small
    return canvas, (k, k, ox, oy, 0, 0)


class PoseEngine(object):
    def __init__(self, engine_path=ENGINE):
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f, trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.inp = torch.zeros((1, 3, SIZE, SIZE), dtype=torch.float32, device='cuda')
        self.cmap = torch.zeros((1, 18, MAP, MAP), dtype=torch.float32, device='cuda')
        self.paf = torch.zeros((1, 42, MAP, MAP), dtype=torch.float32, device='cuda')
        bufs = {'input': self.inp, 'cmap': self.cmap, 'paf': self.paf}
        names = [self.engine.get_binding_name(i) for i in range(self.engine.num_bindings)]
        self.bindings = [bufs[n].data_ptr() for n in names]
        self.mean = torch.tensor([0.485, 0.456, 0.406], device='cuda').view(3, 1, 1) * 255.0
        self.std = torch.tensor([0.229, 0.224, 0.225], device='cuda').view(3, 1, 1) * 255.0
        self.ms = 0.0
        self.paf_np = None
        self.paf_cfg = None                    # (pořadí 'yx'|'xy', znaménko) po kalibraci, jinak se používá jen jeden člověk
        self._cal = {}
        self._cal_n = 0
        try:
            c = json.load(open(PAF_CFG_FILE))
            self.paf_cfg = (c['order'], float(c['sign']))
        except Exception:
            pass

    def infer(self, img224_bgr, want_paf=False):
        """Vrátí heatmapy (18, 56, 56) jako numpy; s want_paf=True uloží i mapy spojení končetin do self.paf_np (42, 56, 56)."""
        t0 = time.time()
        rgb = cv2.cvtColor(img224_bgr, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).cuda().permute(2, 0, 1).float()
        self.inp[0] = (x - self.mean) / self.std
        self.ctx.execute_v2(self.bindings)
        cm = self.cmap[0].cpu().numpy()
        self.paf_np = self.paf[0].cpu().numpy() if want_paf else None
        self.ms = 0.9 * self.ms + 0.1 * (time.time() - t0) * 1000.0 if self.ms else (time.time() - t0) * 1000.0
        return cm

    @staticmethod
    def decode(cm, tf=(1, 1, 0, 0, 0, 0)):
        """Jeden člověk: pro každý bod maximum heatmapy (zpřesněné těžištěm 3x3).
        Vrací pole (18, 3): x, y v pixelech zdrojového snímku, jistota.
        Vektorově přes všech 18 bodů najednou (původní smyčka po bodech trvala ~7 ms, tohle zlomek)."""
        sx, sy, ox, oy, cx, cy = tf
        K = cm.shape[0]
        flat = cm.reshape(K, -1)
        j = flat.argmax(1)
        ys, xs = j // MAP, j % MAP
        ar = np.arange(K)
        conf = flat[ar, j]
        pad = np.pad(np.clip(cm, 0, None).astype(np.float64), ((0, 0), (1, 1), (1, 1)), mode='constant')   # okraj = nulová váha
        d = np.arange(3)
        win = pad[ar[:, None, None], (ys[:, None, None] + d[None, :, None]), (xs[:, None, None] + d[None, None, :])]   # (K, 3, 3)
        s = win.sum(axis=(1, 2))
        good = s > 1e-6
        s_safe = np.where(good, s, 1.0)
        off = np.arange(-1, 2, dtype=np.float64)
        fx = np.where(good, xs + (win * off[None, None, :]).sum(axis=(1, 2)) / s_safe, xs)
        fy = np.where(good, ys + (win * off[None, :, None]).sum(axis=(1, 2)) / s_safe, ys)
        px, py = (fx + 0.5) / MAP * SIZE, (fy + 0.5) / MAP * SIZE
        out = np.empty((K, 3), dtype=np.float32)
        out[:, 0] = (px - ox) / sx + cx
        out[:, 1] = (py - oy) / sy + cy
        out[:, 2] = conf
        return out

    # ---------------- víc lidí ----------------
    @staticmethod
    def _peaks(cm, peak_thr=0.1, max_peaks=8):
        """Lokální maxima heatmap (okno 5x5), zpřesněná těžištěm 3x3: pro každý typ kloubu seznam (x, y, jistota) v buňkách mapy."""
        kern = np.ones((5, 5), np.uint8)
        out = []
        for k in range(cm.shape[0]):
            h = cm[k]
            dil = cv2.dilate(h, kern)
            ys, xs = np.nonzero((h >= dil) & (h > peak_thr))
            order = np.argsort(-h[ys, xs])
            lst = []
            for o in order:
                y, x = int(ys[o]), int(xs[o])
                if any(abs(x - px) <= 2 and abs(y - py) <= 2 for px, py, _ in lst):
                    continue                                   # plochá maxima: stejný vrchol dvakrát
                y0, y1, x0, x1 = max(0, y - 1), min(MAP, y + 2), max(0, x - 1), min(MAP, x + 2)
                win = np.clip(h[y0:y1, x0:x1], 0, None).astype(np.float64)
                sm = float(win.sum())
                if sm > 1e-6:
                    gy, gx = np.mgrid[y0:y1, x0:x1]
                    fx, fy = float((win * gx).sum()) / sm, float((win * gy).sum()) / sm
                else:
                    fx, fy = float(x), float(y)
                lst.append((fx, fy, float(h[y, x])))
                if len(lst) >= max_peaks:
                    break
            out.append(lst)
        return out

    @staticmethod
    def _link_score(c0, c1, ax, ay, bx, by, order, sign, n=7):
        L = math.hypot(bx - ax, by - ay)
        if L < 1.0:
            return -1.0, 0.0, L
        dx, dy = (bx - ax) / L, (by - ay) / L
        ts = (np.arange(n) + 0.5) / n
        xs = np.clip(np.rint(ax + (bx - ax) * ts).astype(int), 0, MAP - 1)
        ys = np.clip(np.rint(ay + (by - ay) * ts).astype(int), 0, MAP - 1)
        p0, p1 = c0[ys, xs], c1[ys, xs]
        sc = sign * ((p0 * dy + p1 * dx) if order == 'yx' else (p0 * dx + p1 * dy))
        return float(sc.mean()), float((sc > 0.1).mean()), L

    @staticmethod
    def decode_multi(cm, paf, tf=(1, 1, 0, 0, 0, 0), order='yx', sign=1.0, peak_thr=0.1, link_thr=0.1,
                     max_len=26.0, min_parts=3, topology=None):
        """Víc lidí najednou (jako trt_pose): vrcholy heatmap + mapy spojení končetin (PAF) -> jednotlivé kostry.
        Pro každou končetinu se vyberou nejlépe bodované dvojice kloubů (1:1), spojené klouby tvoří jednoho člověka.
        Vrací seznam polí (18, 3) [x, y v px snímku, jistota], nejlepší první. order/sign určují, která složka PAF je svislá."""
        topo = topology if topology is not None else SKELETON
        sx, sy, ox, oy, cx, cy = tf
        peaks = PoseEngine._peaks(cm, peak_thr)
        parent = {}

        def find(a):
            while parent.setdefault(a, a) != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for li, (a, b) in enumerate(topo):
            pa, pb = peaks[a], peaks[b]
            if not pa or not pb:
                continue
            c0, c1 = paf[2 * li], paf[2 * li + 1]
            cand = []
            for ia, (ax, ay, _) in enumerate(pa):
                for ib, (bx, by, _) in enumerate(pb):
                    score, frac, L = PoseEngine._link_score(c0, c1, ax, ay, bx, by, order, sign)
                    if L <= max_len and score > link_thr and frac >= 0.5:
                        cand.append((score, ia, ib))
            cand.sort(reverse=True)
            used_a, used_b = set(), set()
            for score, ia, ib in cand:
                if ia in used_a or ib in used_b:
                    continue
                used_a.add(ia); used_b.add(ib)
                ra, rb = find((a, ia)), find((b, ib))
                if ra != rb:
                    parent[ra] = rb
        comps = defaultdict(list)
        for node in list(parent):
            comps[find(node)].append(node)
        persons = []
        for nodes in comps.values():
            kp = np.zeros((cm.shape[0], 3), dtype=np.float32)
            for c, i in nodes:
                fx, fy, v = peaks[c][i]
                if v > kp[c, 2]:                                # dva vrcholy téhož kloubu v jedné skupině: vyhraje silnější
                    px, py = (fx + 0.5) / MAP * SIZE, (fy + 0.5) / MAP * SIZE
                    kp[c] = ((px - ox) / sx + cx, (py - oy) / sy + cy, v)
            if int((kp[:, 2] > 0).sum()) >= min_parts:
                persons.append((float(kp[:, 2].sum()), kp))
        persons.sort(key=lambda t: -t[0])
        return [kp for _, kp in persons]

    @staticmethod
    def has_shoulders(kp, thr=0.12):
        return bool(kp[IDX['left_shoulder'], 2] >= thr and kp[IDX['right_shoulder'], 2] >= thr)

    @staticmethod
    def merge_fragments(persons, thr=0.12, frame_w=640.0):
        """Spojí kostry roztržené na dvě poloviny. Ramena drží pohromadě jen krk (nebo body na hlavě); když je síť
        nezachytí (typicky zezadu), vznikne "člověk" s levým ramenem a druhý s pravým. Spojí se, jen když se body
        nepřekrývají, ramena jsou zhruba ve stejné výšce a jejich vzdálenost odpovídá velikosti částí."""
        ls, rs = IDX['left_shoulder'], IDX['right_shoulder']
        lefts = [i for i, p in enumerate(persons) if p[ls, 2] >= thr and p[rs, 2] < thr]
        rights = [i for i, p in enumerate(persons) if p[rs, 2] >= thr and p[ls, 2] < thr]

        def limit(p, shoulder, hip, elbow):
            """Nejvýš tak daleko může být druhé rameno, soudě podle této poloviny (None = nelze posoudit)."""
            if p[hip, 2] >= thr:
                return 1.2 * math.hypot(*(p[hip, :2] - p[shoulder, :2]))       # trup je delší než ramena široká
            if p[elbow, 2] >= thr:
                return 1.9 * math.hypot(*(p[elbow, :2] - p[shoulder, :2]))     # nadloktí je kratší než ramena
            return None

        pairs = []
        for i in lefts:
            for j in rights:
                a, b = persons[i], persons[j]
                if np.any((a[:, 2] > 0) & (b[:, 2] > 0)):                       # stejný kloub v obou: dva různí lidé
                    continue
                dx, dy = float(b[rs, 0] - a[ls, 0]), float(b[rs, 1] - a[ls, 1])
                width = math.hypot(dx, dy)
                if width < 4.0 or abs(dy) > 0.5 * abs(dx) + 4.0:
                    continue
                limits = [v for v in (limit(a, ls, IDX['left_hip'], IDX['left_elbow']),
                                      limit(b, rs, IDX['right_hip'], IDX['right_elbow'])) if v is not None]
                if width > (min(limits) if limits else 0.22 * frame_w):
                    continue
                pairs.append((width, i, j))
        used, merged = set(), []
        for _, i, j in sorted(pairs):
            if i in used or j in used:
                continue
            used.update((i, j))
            kp = persons[i].copy()
            take = persons[j][:, 2] > 0
            kp[take] = persons[j][take]
            merged.append(kp)
        out = merged + [p for k, p in enumerate(persons) if k not in used]
        out.sort(key=lambda p: -float(p[:, 2].sum()))
        return out

    def _calibrate(self, cm, paf):
        """Která složka PAF je svislá a jaké je znaménko, se zjistí samo: na snímcích s jasně viditelným člověkem se u
        jeho končetin (vrcholy heatmap) vyzkouší čtyři varianty a vybere se ta, která sedí. Výsledek se uloží do paf_cfg.json."""
        pk = []
        for k in range(18):
            j = int(cm[k].argmax()); y, x = divmod(j, MAP)
            pk.append((float(x), float(y), float(cm[k][y, x])))
        if sum(1 for p in pk if p[2] >= 0.3) < 8:
            return
        for li, (a, b) in enumerate(SKELETON):
            if pk[a][2] < 0.3 or pk[b][2] < 0.3 or math.hypot(pk[b][0] - pk[a][0], pk[b][1] - pk[a][1]) < 3:
                continue
            c0, c1 = paf[2 * li], paf[2 * li + 1]
            for order in ('yx', 'xy'):
                sc, _, _ = self._link_score(c0, c1, pk[a][0], pk[a][1], pk[b][0], pk[b][1], order, 1.0)
                d = self._cal.setdefault(order, [0.0, 0])
                d[0] += sc; d[1] += 1
        self._cal_n += 1
        if self._cal_n >= 15:
            m = {o: self._cal[o][0] / max(self._cal[o][1], 1) for o in self._cal}
            best = max(m, key=lambda o: abs(m[o]))
            other = min(m, key=lambda o: abs(m[o]))
            if abs(m[best]) >= 0.12 and abs(m[best]) >= abs(m[other]) + 0.08:
                self.paf_cfg = (best, 1.0 if m[best] > 0 else -1.0)
                try:
                    json.dump({'order': self.paf_cfg[0], 'sign': self.paf_cfg[1], 'scores': m}, open(PAF_CFG_FILE, 'w'))
                except Exception:
                    pass
            elif self._cal_n >= 120:                            # nejasné: začít znovu
                self._cal, self._cal_n = {}, 0

    def select_persons(self, cm, paf, tf, frame_w=640.0):
        """Z map sítě vybere lidi, u kterých jsou vidět obě ramena (jiní se na gesta ani sledování použít nedají).
        Když složení pro víc lidí žádného takového nedá, záloha: jeden člověk z globálních maxim."""
        if self.paf_cfg is not None and paf is not None:
            multi = self.merge_fragments(self.decode_multi(cm, paf, tf, self.paf_cfg[0], self.paf_cfg[1]), frame_w=frame_w)
            whole = [p for p in multi if self.has_shoulders(p)]
            if whole:
                return whole
        single = self.decode(cm, tf)
        if not self.has_shoulders(single):
            return []
        if self.paf_cfg is not None:                     # záloha: ramena nesmí patřit dvěma lidem přes celý záběr
            d = single[IDX['right_shoulder'], :2] - single[IDX['left_shoulder'], :2]
            if abs(d[1]) > 0.7 * abs(d[0]) + 8.0 or math.hypot(*d) > 0.6 * frame_w:
                return []
        return [single]

    def persons(self, frame_bgr, mode='letterbox'):
        """Všichni použitelní lidé v záběru (seznam polí (18, 3), nejlepší první)."""
        img, tf = fit_square(frame_bgr, mode)
        cm = self.infer(img, want_paf=True)
        if self.paf_cfg is None and self.paf_np is not None:
            self._calibrate(cm, self.paf_np)
        return self.select_persons(cm, self.paf_np, tf, float(frame_bgr.shape[1]))

    def __call__(self, frame_bgr, mode='letterbox'):
        """Hlavní člověk v záběru (pole (18, 3)); bez nikoho vrací jeden bod slabé jistoty jako dřív."""
        ps = self.persons(frame_bgr, mode)
        if ps:
            return ps[0]
        img, tf = fit_square(frame_bgr, mode)
        return self.decode(self.infer(img), tf)


def draw(frame, kps, thr=0.15):
    out = frame.copy()
    for a, b in SKELETON:
        if kps[a, 2] >= thr and kps[b, 2] >= thr:
            cv2.line(out, (int(kps[a, 0]), int(kps[a, 1])), (int(kps[b, 0]), int(kps[b, 1])), (0, 255, 0), 2)
    for k in range(18):
        if kps[k, 2] >= thr:
            cv2.circle(out, (int(kps[k, 0]), int(kps[k, 1])), 4, (0, 140, 255), -1)
    return out
