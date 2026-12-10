# -*- coding: utf-8 -*-
"""Výběr cílového člověka, když je v záběru víc lidí (čistý Python, jde testovat kdekoliv).

Robot má poslouchat a sledovat JEDNOHO člověka. Pravidla:
  * DISARMED (ARM vypnutý): cílem je ten, kdo dává gesto (obě ruce nahoře); jinak ten, koho jsme viděli naposled, jinak nejbližší (největší).
  * Po zapnutí ARM se cíl ZAMKNE: zůstává ten, kdo ARM zapnul. Ostatní lidi robot vidí, ale gesta ani pohyb od nich ignoruje.
  * Cíl se pozná podle souvislosti: poloha v obraze a velikost trupu se mezi snímky mění jen málo. Když na to nikdo nesedí,
    cíl "chybí" (robot stojí / hledá) a na jiného člověka se NEpřeskočí. Po `relock_s` bez cíle se zámek uvolní.
"""
import math

GESTURE_LABELS = ('both_up', 'one_up', 't_pose', 'arm_left', 'arm_right')


class PersonTracker(object):
    ALONE_HOLD, ALONE = 3, 24

    def __init__(self, frame_w=640.0, gate_x=0.30, gate_s=0.55, relock_s=4.0, locked_relock_s=12.0, thresh=0.8):
        self.frame_w = float(frame_w)
        self.gate_x = gate_x          # o kolik šířky obrazu se smí cíl posunout mezi snímky (roste s dobou, co jsme ho neviděli)
        self.gate_s = gate_s          # o kolik se smí změnit log(velikost trupu)
        self.relock_s = relock_s      # po jaké době bez cíle se zámek uvolní a vybere se znovu (ARM vypnutý)
        self.locked_relock_s = locked_relock_s   # totéž se zapnutým ARM: déle, ať robot nepřeskočí na cizího člověka
        self.thresh = thresh
        self.reset()

    def reset(self):
        self.target = None            # (cx, scale, čas)
        self.lost_since = None
        self.alone = 0                # kolik snímků po sobě je v záběru jediný člověk, který na cíl "nesedí"
        self.relaxed = False          # po velké otočce robota se poloha v obraze nedá použít
        self.slack = 0.0              # rozšíření brány po kroku robota [podíl šířky obrazu]

    def shift(self, turned_deg, f_px):
        """Robot udělal krok o `turned_deg` stupňů (+ doprava): cíl se v obraze posune opačně. Odhad kroku není
        přesný, proto se brána o kus rozšíří."""
        if self.target is None:
            return
        half = self.frame_w / 2.0
        ang = math.atan((self.target[0] - half) / f_px) - math.radians(turned_deg)
        ang = max(-1.3, min(1.3, ang))
        self.target = (half + f_px * math.tan(ang),) + self.target[1:]
        self.slack = min(0.35, self.slack + abs(turned_deg) / 200.0)

    def relax(self):
        """Robot se otáčí o velký kus: cíl se příště pozná jen podle velikosti."""
        if self.target is not None:
            self.relaxed = True

    def _dist(self, cand, now):
        cx0, s0, t0 = self.target[0], self.target[1], self.target[2]
        gap = max(0.0, now - t0)
        dx = abs(cand['cx'] - cx0) / self.frame_w
        ds = abs(math.log(max(cand['scale'], 1.0) / max(s0, 1.0)))
        gate_x = self.gate_x * (1.0 + 2.0 * min(gap, 1.5)) + self.slack
        if self.relaxed:
            return ds + 0.2 * dx, ds <= 1.5 * self.gate_s
        return dx + 0.5 * ds, (dx <= gate_x and ds <= self.gate_s)

    def choose(self, cands, now, locked, hold=False):
        """cands: seznam slovníků {cx, scale, label, conf}; locked: je ARM zapnutý (cíl se zamyká);
        hold: robot právě manévruje (otočka, hledání), zámek se časem neuvolňuje.
        Vrací index do cands, nebo None (cíl není vidět)."""
        if not cands:
            self.alone = 0
            self._missing(now, locked, hold)
            return None
        chosen = None
        # 1) navazuji na dosavadní cíl
        if self.target is not None:
            best, best_d = None, 1e9
            for i, c in enumerate(cands):
                d, ok = self._dist(c, now)
                if ok and d < best_d:
                    best, best_d = i, d
            if best is not None:
                chosen = best
        # 2) bez zámku a bez navázání: ten, kdo dává gesto, jinak největší (nejbližší)
        if chosen is None and (not locked or self.target is None):
            gest = [(c['conf'], i) for i, c in enumerate(cands)
                    if c.get('label') in GESTURE_LABELS and c.get('conf', 0.0) >= self.thresh]
            if gest and not locked:
                chosen = max(gest)[1]
            elif self.target is None or (not locked):
                chosen = max(range(len(cands)), key=lambda i: cands[i]['scale'])
        # bez zámku má přednost ten, kdo právě dává "obě ruce nahoře" (např. druhý člověk chce převzít robota)
        if not locked and chosen is not None:
            for i, c in enumerate(cands):
                if c.get('label') == 'both_up' and c.get('conf', 0.0) >= self.thresh:
                    chosen = i
                    break
        if chosen is None and len(cands) == 1:
            # jediný člověk v záběru, který neprošel bránou: nejspíš cíl, který se mezitím hodně přiblížil nebo vzdálil.
            # Při hledání a otočce stačí 3 snímky, jinak musí vydržet déle (ať robot hned nepřeskočí na kolemjdoucího).
            self.alone += 1
            if self.alone >= (self.ALONE_HOLD if hold else self.ALONE):
                chosen = 0
        elif len(cands) != 1:
            self.alone = 0
        if chosen is None:
            self._missing(now, locked, hold)
            return None
        self.lost_since = None
        self.alone = 0
        self.relaxed, self.slack = False, 0.0
        c = cands[chosen]
        self.target = (c['cx'], c['scale'], now)
        return chosen

    def _missing(self, now, locked, hold):
        if hold:
            self.lost_since = None
            return
        if self.lost_since is None:
            self.lost_since = now
        if now - self.lost_since >= (self.locked_relock_s if locked else self.relock_s):
            self.relaxed, self.slack = False, 0.0
            self.target = None                 # zámek se uvolní: vybere se znovu (gesto / nejbližší)
