# -*- coding: utf-8 -*-
"""O kolik se robot otočil: porovnání dvou USTÁLENÝCH snímků (numpy + cv2).

Narovnaný snímek se přemapuje na válec, kde sloupce odpovídají rovnoměrně úhlu; čisté otočení kamery je pak jen
vodorovný posun. Posun se najde porovnáním výřezů (matchTemplate). Spolehlivě asi do 55° a jen když je v záběru
dost detailů: v šeru nebo na holé zdi vyjde nízká shoda a volající výsledek zahodí. Nezávisí na zpoždění kamery,
protože se porovnávají jen snímky po zastavení."""
import math

import cv2
import numpy as np

OUT_W, OUT_H = 320, 120
TEMPLATE_W = 128
V_MARGIN = 8                       # svislá rezerva: robot při kroku trochu poskočí a kamera je nakloněná


class YawMeter(object):
    def __init__(self, f_px, frame_w=640, frame_h=360):
        """f_px: ohnisková vzdálenost narovnaného snímku v pixelech (stejná jako pro výpočet úhlu k člověku)."""
        half = math.atan((frame_w / 2.0) / f_px)
        self.deg_per_px = math.degrees(2.0 * half) / OUT_W
        a = ((np.arange(OUT_W) + 0.5) / OUT_W - 0.5) * 2.0 * half
        yc = (np.arange(OUT_H) - (OUT_H - 1) / 2.0) * (frame_h * 0.62 / OUT_H)
        mx = (frame_w - 1) / 2.0 + f_px * np.tan(a)
        mapx = np.tile(mx.astype(np.float32), (OUT_H, 1))
        mapy = ((frame_h - 1) / 2.0 + yc[:, None] / np.cos(a)[None, :]).astype(np.float32)
        self.maps = (mapx, mapy)
        self.size = (frame_w, frame_h)

    def prepare(self, frame_bgr):
        if (frame_bgr.shape[1], frame_bgr.shape[0]) != self.size:
            frame_bgr = cv2.resize(frame_bgr, self.size)
        g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        g = cv2.remap(g, self.maps[0], self.maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.GaussianBlur(g, (3, 3), 0)

    def offset(self, before, after, sign=0):
        """Vrací (natočení [°], shoda 0..1). Kladné = kamera se otočila doprava. before/after jsou z prepare().
        sign: když víme, kterým směrem se točilo (+1 doprava, -1 doleva), opačné výsledky se neberou."""
        best = (0.0, 0.0)
        top, bottom = V_MARGIN, OUT_H - V_MARGIN
        for x0 in (4, (OUT_W - TEMPLATE_W) // 4, (OUT_W - TEMPLATE_W) // 2,
                   3 * (OUT_W - TEMPLATE_W) // 4, OUT_W - TEMPLATE_W - 4):
            tpl = before[top:bottom, x0:x0 + TEMPLATE_W]
            if float(tpl.std()) < 6.0:                         # holá plocha: nedá se poznat posun
                continue
            res = cv2.matchTemplate(after, tpl, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            x = float(loc[0])
            row = res[loc[1]]
            if 0 < loc[0] < len(row) - 1:                      # zpřesnění parabolou
                l, c, r = float(row[loc[0] - 1]), float(row[loc[0]]), float(row[loc[0] + 1])
                den = l - 2.0 * c + r
                if den < -1e-9:
                    x += 0.5 * (l - r) / den
            yaw = -(x - x0) * self.deg_per_px                  # obsah ujel doleva = kamera se otočila doprava
            if sign and yaw * sign < -8.0:
                continue
            if score > best[1]:
                best = (yaw, float(score))
        return best
