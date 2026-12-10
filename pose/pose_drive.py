# -*- coding: utf-8 -*-
"""Pohyb robota: motory, kalibrované kroky natáčení, odhad velikosti člověka, sledování, hledání a otočka.
Čistý Python (bez modelu, kamery i knihoven), takže jde otestovat v simulaci se zpožděním obrazu (test_pose_drive.py).

Hlavní zásada: robot neumí točit pomalu (motory se rozjíždějí skokem) a obraz je zpožděný ~0,2 s. Natáčení na místě se proto
nikdy neřídí plynule. Vždy je to: jeden změřený KROK -> počkat, až se obraz USTÁLÍ -> znovu změřit. Krok míří jen na část
chyby, aby člověka nepřeskočil. Plynule se zatáčí jen za jízdy (to se kola už točí a stačí jedno lehce přibrzdit).
"""
import math
import threading
import time

from pose_control import ARMED, DISARMED, FOLLOW, motor_power

LS, RS, LH, RH = 5, 6, 11, 12                  # indexy ramen a boků v kostře (viz pose_features.KP)


def _clip(v, lo, hi):
    return max(lo, min(hi, v))


def pixel_angle(cx, f_px, frame_w=640.0):
    """Úhel [°] k bodu se sloupcem cx v narovnaném obraze: + = vpravo."""
    return math.degrees(math.atan((cx - frame_w / 2.0) / f_px))


# ---------------------------------------------------------------------------------------------------------
class MotorDriver(object):
    """Jediné místo, které sahá na motory. Dvě věci: plynulá jízda `drive` a přesně načasovaný impulz `pulse`.
    `tick()` volá samostatné vlákno každých ~5 ms: ukončí impulz a funguje jako watchdog (bez `beat()` déle než
    watchdog_s plynulou jízdu zastaví). Když je vypnutý hlavní vypínač (enabled = False), motory jsou vždy 0."""

    def __init__(self, robot, clock=time.time, watchdog_s=0.6):
        self.robot = robot
        self.clock = clock
        self.watchdog_s = watchdog_s
        self.lock = threading.RLock()
        self.enabled = False
        self.cmd = (0.0, 0.0)
        self.pulse_until = None
        self.last_pulse_end = -1e9      # kdy skončil poslední impulz (obraz z doby před tím už neplatí)
        self.last_motion_end = -1e9     # kdy se motory naposledy zastavily
        self.beat_t = clock()

    def set_enabled(self, on):
        with self.lock:
            self.enabled = bool(on)
            if not self.enabled:
                self.stop()

    def beat(self):
        self.beat_t = self.clock()

    def busy(self):
        return self.pulse_until is not None

    def moving(self):
        return self.cmd != (0.0, 0.0)

    def _apply(self, l, r):
        cmd = (round(float(l), 3), round(float(r), 3))
        if cmd == self.cmd:
            return
        if cmd == (0.0, 0.0):
            self.last_motion_end = self.clock()
            self.robot.stop()
        else:
            self.robot.set_motors(*cmd)
        self.cmd = cmd

    def drive(self, l, r):
        with self.lock:
            if self.pulse_until is not None:        # běží impulz: plynulá jízda do něj nezasahuje
                return
            if not self.enabled:
                l = r = 0.0
            self._apply(l, r)

    def pulse(self, l, r, dur):
        with self.lock:
            if not self.enabled or self.pulse_until is not None or dur <= 0:
                return False
            self.pulse_until = self.clock() + dur
            self._apply(l, r)
            return True

    def stop(self):
        with self.lock:
            if self.pulse_until is not None:
                self.pulse_until = None
                self.last_pulse_end = self.clock()
            if self.cmd == (0.0, 0.0):
                self.robot.stop()                   # pro jistotu i když si myslíme, že stojí
            self._apply(0.0, 0.0)

    def tick(self):
        with self.lock:
            now = self.clock()
            if self.pulse_until is not None:
                if now >= self.pulse_until:
                    self._apply(0.0, 0.0)               # když zápis na motory selže, impulz zůstane a zkusí se to znovu
                    self.pulse_until = None
                    self.last_pulse_end = now
            elif self.cmd != (0.0, 0.0) and now - self.beat_t > self.watchdog_s:
                self._apply(0.0, 0.0)


# ---------------------------------------------------------------------------------------------------------
DEFAULT_STEPS = [[0.07, 25.0], [0.10, 37.0], [0.14, 55.0]]    # [délka impulzu s, natočení °]; jen odhad, než proběhne kalibrace


class StepModel(object):
    """O kolik stupňů robot otočí impulz dané délky, zvlášť vlevo a vpravo. Naplní ho kalibrace."""

    def __init__(self, table=None, max_dur=0.30):
        self.max_dur = max_dur
        self.table = {'left': [list(p) for p in DEFAULT_STEPS], 'right': [list(p) for p in DEFAULT_STEPS]}
        if table:
            self.load(table)

    def load(self, table):
        for d in ('left', 'right'):
            pts = clean_points(table.get(d) or [])
            if pts:
                self.table[d] = pts

    def dump(self):
        return {d: [list(p) for p in self.table[d]] for d in self.table}

    def min_deg(self, d):
        return self.table[d][0][1]

    def duration(self, d, deg):
        """Délka impulzu pro natočení o `deg` stupňů. Kratší než nejkratší změřený krok se nepoužije (je nepředvídatelný)."""
        pts = self.table[d]
        if deg <= pts[0][1]:
            return pts[0][0]
        for (t0, a0), (t1, a1) in zip(pts, pts[1:]):
            if deg <= a1:
                return t0 + (t1 - t0) * (deg - a0) / (a1 - a0)
        (t0, a0), (t1, a1) = pts[-2], pts[-1]
        return min(t1 + (t1 - t0) * (deg - a1) / (a1 - a0), self.max_dur)

    def degrees(self, d, dur):
        pts = self.table[d]
        if dur <= pts[0][0]:
            return pts[0][1]
        for (t0, a0), (t1, a1) in zip(pts, pts[1:]):
            if dur <= t1:
                return a0 + (a1 - a0) * (dur - t0) / (t1 - t0)
        (t0, a0), (t1, a1) = pts[-2], pts[-1]
        return a1 + (a1 - a0) * (dur - t1) / (t1 - t0)


def clean_points(points):
    """Seřadí body kalibrace a nechá jen ty, kde delší impulz znamená větší natočení. Potřeba jsou aspoň dva."""
    out = []
    for t, a in sorted((float(t), float(a)) for t, a in points):
        if t > 0 and a > 1.0 and (not out or (t > out[-1][0] and a > out[-1][1] + 0.5)):
            out.append([t, a])
    return out if len(out) >= 2 else []


# ---------------------------------------------------------------------------------------------------------
class ScaleEstimator(object):
    """Velikost člověka v obraze [px délky trupu] pro odhad vzdálenosti. NEMÁ vliv na příznaky pro klasifikátor gest.

    Když jsou vidět boky, bere se délka trupu. Bez boků se odhaduje ze šířky ramen (poměr se učí za běhu).
    Přiblížení platí hned (robot brzdí). Vzdálení se uznává jen omezenou rychlostí: náhlý "skok do dálky"
    bývá otočení bokem nebo ztracené boky a robot by se k člověku rozjel."""

    def __init__(self, thr=0.12, shrink_torso=0.45, shrink_width=0.15):
        self.thr = thr
        self.shrink_torso, self.shrink_width = shrink_torso, shrink_width      # nejvýš o tolik (poměrně) za sekundu
        self.reset()

    def reset(self):
        self.value = None
        self.ratio = 1.3                # délka trupu / šířka ramen
        self._t = None

    def update(self, kps, now):
        """kps: 18 x (x, y, jistota); musí být vidět obě ramena. Vrací velikost trupu v px."""
        lx, ly, rx, ry = float(kps[LS][0]), float(kps[LS][1]), float(kps[RS][0]), float(kps[RS][1])
        width = math.hypot(rx - lx, ry - ly)
        if kps[LH][2] >= self.thr and kps[RH][2] >= self.thr:
            hx = (float(kps[LH][0]) + float(kps[RH][0])) / 2.0
            hy = (float(kps[LH][1]) + float(kps[RH][1])) / 2.0
            raw = math.hypot(hx - (lx + rx) / 2.0, hy - (ly + ry) / 2.0)
            if width > 5.0 and 0.9 <= raw / width <= 2.0:                      # jen zepředu/zezadu je poměr použitelný
                self.ratio += 0.1 * (raw / width - self.ratio)
            shrink = self.shrink_torso
        else:
            raw = width * self.ratio
            shrink = self.shrink_width
        if self.value is None or self._t is None or now - self._t > 3.0:       # první pohled nebo po dlouhé pauze
            self.value = raw
        else:
            dt = _clip(now - self._t, 0.0, 0.5)
            if raw >= self.value:
                self.value += 0.7 * (raw - self.value)
            else:
                self.value = max(raw, self.value * (1.0 - shrink * dt))
        self._t = now
        return self.value


def near_top(kps, frame_h=360.0, margin=0.06):
    """Ramena těsně u horního okraje: člověk je moc blízko (nebo kamera málo nakloněná) a za chvíli zmizí ze záběru."""
    return min(float(kps[LS][1]), float(kps[RS][1])) < margin * frame_h


# ---------------------------------------------------------------------------------------------------------
def observation(visible=False, cx=None, scale=0.0, top=False, label=None, frame_t=0.0, frame=None):
    """Co o cíli víme z jednoho snímku. `frame` je cokoliv, co umí `yaw_meter` (jen pro otočku)."""
    return {'visible': visible, 'cx': cx, 'scale': scale, 'top': top, 'label': label, 'frame_t': frame_t, 'frame': frame}


class Pilot(object):
    """Převádí rozhodnutí stavového automatu (GestureController) na pohyb.

    cfg: živý slovník nastavení (viz pose_config.DEFAULTS), mění se posuvníky za běhu.
    tracker: PersonTracker (dozví se o krocích a otočkách robota). yaw_meter: porovnání obrazů (pose_odom.YawMeter) nebo None.
    update() vrací dict: note (text pro člověka), event: None | 'spin_finished' | 'spin_failed' | 'search_exhausted'."""

    LOOK_SPIN = 0.5         # [s] jak dlouho se po kroku otočky rozhlíží, než usoudí, že člověka nevidí
    LOOK_SEARCH = 1.0       # [s] totéž při hledání
    CONFIRM = 2             # tolik ustálených snímků po sobě musí ukázat stejnou chybu, než se udělá krok
    STEP_FRACTION = 0.7     # krok míří na tuto část naměřené chyby (raději o kus méně než přeskočit)
    SPIN_MAX_STEPS = 9
    SPIN_MAX_S = 14.0
    CUE_SCORE = 0.6         # od jaké shody se věří porovnání obrazu se snímkem před otočkou
    BACK_START = 0.75       # couvat začne, když je člověk blíž než tento podíl nastaveného odstupu ...
    BACK_STOP = 0.90        # ... a přestane, až je zase aspoň na tomto podílu
    BACK_CONFIRM = 3        # tolik snímků po sobě musí být moc blízko (jeden chybný odhad robota nerozjede)
    BACK_MAX_S = 3.0        # nejdéle takhle dlouho couvá, než se znovu dostane na odstup (dozadu nevidí)
    BACK_LOST = (0.3, 1.1)  # když člověk zblízka vyjede ze záběru: couvat jen v tomto okně [s od posledního pohledu]

    def __init__(self, motors, steps, cfg, f_px, tracker=None, yaw_meter=None, frame_w=640.0, clock=time.time):
        self.motors, self.steps, self.cfg = motors, steps, cfg
        self.f_px, self.frame_w = f_px, float(frame_w)
        self.tracker, self.yaw_meter = tracker, yaw_meter
        self.clock = clock
        self.reset()

    def reset(self):
        self.gain = {'left': 1.0, 'right': 1.0}      # zmenší se, když krok člověka přeskočí
        self._spin = None
        self._search = None
        self._angle = 0.0                            # poslední známý úhel k cíli
        self._close = False                          # naposledy byl cíl moc blízko
        self._close_n, self._seen_t = 0, -1e9
        self._back_used = 0.0                        # kolik sekund už couvá od chvíle, kdy byl naposledy na odstupu
        self._reset_aim()
        self._reset_drive()

    def _reset_aim(self):
        self._conf_n, self._conf_sign, self._last_step = 0, 0, 0

    def _reset_drive(self):
        self._driving = False
        self._fwd = 0.0
        self._t_fwd = None
        self._backing, self._back_n, self._t_back = False, 0, None

    @property
    def maneuvering(self):
        """True při otočce a hledání: robot se sám hodně natáčí, zámek na člověka se nesmí časem uvolnit."""
        return self._spin is not None or self._search is not None

    def settled(self, obs):
        """Ukazuje snímek svět PO posledním impulzu (a po dojezdu a zpoždění kamery)?"""
        return not self.motors.busy() and obs['frame_t'] >= self.motors.last_pulse_end + self.cfg['settle_s']

    def _still(self, obs):
        return self.settled(obs) and not self.motors.moving() and \
            obs['frame_t'] >= self.motors.last_motion_end + self.cfg['settle_s']

    def target_px(self):
        return self.f_px * (self.cfg['torso_cm'] / 100.0) / self.cfg['dist_m']

    def distance_m(self, scale):
        return self.f_px * (self.cfg['torso_cm'] / 100.0) / max(scale, 1.0)

    # ---- krok natáčení ----
    def step(self, deg):
        """Jeden změřený krok na místě o `deg` stupňů (+ doprava). Vrací předpovězené natočení se znaménkem (0 = nic)."""
        d = 'right' if deg > 0 else 'left'
        dur = self.steps.duration(d, abs(deg) * self.gain[d])
        p = self.cfg['turn_power']
        l, r = (p, -p) if deg > 0 else (-p, p)
        if not self.motors.pulse(l, r, dur):
            return 0.0
        turned = math.copysign(self.steps.degrees(d, dur), deg)
        if self.tracker is not None:
            self.tracker.shift(turned, self.f_px)
        return turned

    def _aim(self, obs, angle, dead):
        """Má se udělat krok k cíli? Vrací text, nebo None, když je cíl uprostřed. Volat jen s ustáleným snímkem."""
        sign = 1 if angle > 0 else -1
        if abs(angle) <= dead:
            self._reset_aim()
            return None
        if sign != self._conf_sign:
            self._conf_sign, self._conf_n = sign, 0
        self._conf_n += 1
        if self._conf_n >= self.CONFIRM:
            if self._last_step and sign != self._last_step:            # minulý krok cíl přeskočil: příště kratší
                prev = 'right' if self._last_step > 0 else 'left'
                self.gain[prev] = max(0.5, self.gain[prev] * 0.75)
            if self.step(angle * self.STEP_FRACTION):
                self._last_step = sign
            self._conf_n = 0
        return 'natáčím se na tebe (%.0f°)' % abs(angle)

    # ---- hlavní krok ----
    def update(self, out, obs):
        state, action = out['state'], out['action']
        if obs['visible']:
            self._angle = pixel_angle(obs['cx'], self.f_px, self.frame_w)
            self._close = obs['top'] or obs['scale'] >= 1.5 * self.target_px()
            self._close_n = self._close_n + 1 if self._close else 0
            self._seen_t = self.clock()

        if state == DISARMED:
            self._halt()
            self._spin = self._search = None
            self._reset_aim()
            self._reset_drive()
            return self._info('')

        if action in ('spin_left', 'spin_right'):
            self._search = None
            self._reset_drive()
            return self._do_spin('left' if action == 'spin_left' else 'right', obs)
        if self._spin is not None:                          # otočka skončila nebo ji ukončilo gesto
            if self._spin['phase'] == 'fast':
                self.motors.stop()
            self._spin = None
            self._reset_aim()

        if state == FOLLOW and not obs['visible'] and self._close and self.cfg['reverse'] \
                and action in ('stand', 'search_left', 'search_right') and self._back_after_loss(obs):
            self._search = None
            return self._info('jsi moc blízko, couvám')

        if action in ('search_left', 'search_right'):
            self._reset_drive()
            return self._do_search(1 if action == 'search_right' else -1, obs)
        if self._search is not None:
            self._search = None
            self._reset_aim()

        if action == 'follow':
            return self._do_follow(obs)

        self._reset_drive()
        self.motors.drive(0, 0)
        if state == ARMED and self.cfg['armed_center'] and obs['visible'] and obs['label'] in (None, 'none') \
                and self._still(obs):                       # při drženém gestu se netočí, aby se gesto nepřerušilo
            note = self._aim(obs, self._angle, self.cfg['dead_deg'])
            return self._info(note or '')
        if not obs['visible']:
            self._conf_n = 0
        return self._info('')

    def _halt(self):
        if self.motors.busy() or self.motors.moving():
            self.motors.stop()

    def _info(self, note, event=None):
        return {'note': note, 'event': event}

    # ---- sledování: oblouk za jízdy, krok na místě, když je člověk daleko od středu ----
    def _do_follow(self, obs):
        if not obs['visible'] or not self.settled(obs):
            self._reset_drive()
            self.motors.drive(0, 0)
            return self._info('' if obs['visible'] else 'nevidím tě, čekám')
        angle = self._angle
        limit = self.cfg['drive_turn_deg'] if self._driving else self.cfg['dead_deg']
        if abs(angle) > limit:
            self._reset_drive()
            self.motors.drive(0, 0)
            if not self._still(obs):
                return self._info('zastavuju, natočím se')
            return self._info(self._aim(obs, angle, limit) or '')
        self._reset_aim()

        note = self._back_off(angle, obs)
        if note is not None:
            return self._info(note)

        target = self.target_px()
        rel = (target - obs['scale']) / target                      # > 0 daleko, <= 0 dost blízko
        start = 0.12 if not self._driving else 0.04                 # hystereze, ať na hraně necuká
        if rel <= start or obs['top']:
            self._reset_drive()
            self.motors.drive(0, 0)
            return self._info('jsi moc blízko, stojím' if (obs['top'] or rel < -0.2) else 'držím odstup')
        want = _clip(2.2 * rel, 0.45, 1.0)
        now = self.clock()
        dt = _clip(now - self._t_fwd, 0.0, 0.3) if self._t_fwd is not None else 0.1
        self._t_fwd = now
        self._fwd = min(want, self._fwd + 2.5 * dt)                 # rozjezd s omezeným zrychlením, brzdění hned
        self._driving = True

        base = self.cfg['speed'] * self._fwd
        far = self.distance_m(obs['scale']) - self.cfg['dist_m']
        boost = base * min(0.5, max(0.0, far - 0.5) * 0.3)          # přidává jen jízdu vpřed, obě kola stejně
        cut = _clip((abs(angle) - 4.0) / max(self.cfg['drive_turn_deg'] - 4.0, 1.0), 0.0, 1.0) * self.cfg['steer']
        mp = self.cfg['min_power']
        outer = motor_power(1.0, base, mp)
        inner = motor_power(1.0 - cut, base, mp * (1.0 - 0.5 * cut)) if cut < 1.0 else 0.0
        left, right = (outer, inner) if angle > 0 else (inner, outer)
        self.motors.drive(min(left + boost, 1.0), min(right + boost, 1.0))
        return self._info('jedu za tebou')

    # ---- couvání: jen při sledování; dozadu robot nevidí, proto pomalu a časově omezeně ----
    def _back_off(self, angle, obs):
        """Vrací text, když rozhoduje o motorech couvání, jinak None."""
        ratio = self.target_px() / max(obs['scale'], 1.0)       # skutečná vzdálenost / nastavený odstup
        squeezed = obs['top'] and ratio < 1.0
        if ratio >= self.BACK_STOP and not squeezed:
            self._back_used = 0.0
            self._backing, self._back_n, self._t_back = False, 0, None
            return None
        if not self.cfg['reverse']:
            return None
        if not self._backing:
            if not (ratio < self.BACK_START or squeezed):
                self._back_n = 0
                return None
            self._driving, self._fwd, self._t_fwd = False, 0.0, None
            self._back_n += 1
            if self._back_n < self.BACK_CONFIRM:
                self.motors.drive(0, 0)
                return 'jsi moc blízko'
            self._backing = True
        now = self.clock()
        if self._t_back is not None:
            self._back_used += _clip(now - self._t_back, 0.0, 0.3)
        self._t_back = now
        if self._back_used >= self.BACK_MAX_S:
            self.motors.drive(0, 0)
            return 'dál necouvám (dozadu nevidím), poodstup'
        self._driving = True                                    # za jízdy se zatáčí obloukem, stejně jako vpřed
        back = motor_power(1.0, self.cfg['back_speed'], self.cfg['min_power'])
        cut = _clip((abs(angle) - 4.0) / max(self.cfg['drive_turn_deg'] - 4.0, 1.0), 0.0, 1.0) * self.cfg['steer'] * 0.6
        slow = back * (1.0 - cut)
        # člověk vpravo: robot se má při couvání stáčet doprava, tj. LEVÉ kolo couvá pomaleji
        left, right = (slow, back) if angle > 0 else (back, slow)
        self.motors.drive(-left, -right)
        return 'jsi moc blízko, couvám'

    def _back_after_loss(self, obs):
        """Člověk byl zblízka a uprostřed a ramena vyjela ze záběru: krátce rovně couvnout, ať se vrátí do obrazu."""
        since = self.clock() - self._seen_t
        ok = self._close_n >= self.BACK_CONFIRM and abs(self._angle) <= self.cfg['drive_turn_deg'] \
            and self._back_used < self.BACK_MAX_S and self.settled(obs) \
            and self.BACK_LOST[0] <= since < self.BACK_LOST[1]
        if not ok:
            return False
        self._reset_drive()
        back = motor_power(1.0, self.cfg['back_speed'], self.cfg['min_power'])
        self.motors.drive(-back, -back)
        return True

    # ---- hledání po ztrátě: kroky jedním směrem, po každém se rozhlédnout ----
    def _do_search(self, sign, obs):
        if self._close:
            self.motors.drive(0, 0)
            return self._info('byl jsi moc blízko: netočím se, poodstup do záběru')
        if self._search is None:
            self.motors.drive(0, 0)
            self._search = {'sign': sign, 'turned': 0.0, 'look': None, 'done': False}
        s = self._search
        side = 'vpravo' if s['sign'] > 0 else 'vlevo'
        if s['done']:
            return self._info('prohledal jsem celé kolo')
        if not self._still(obs):
            return self._info('hledám tě %s' % side)
        now = self.clock()
        if s['look'] is None:
            s['look'] = now
        if now - s['look'] < self.LOOK_SEARCH:
            return self._info('rozhlížím se')
        if s['turned'] >= 360.0:
            s['done'] = True
            return self._info('prohledal jsem celé kolo, končím', 'search_exhausted')
        turned = self.step(s['sign'] * self.cfg['search_step_deg'])
        if turned:
            s['turned'] += abs(turned)
            s['look'] = None
        return self._info('hledám tě %s (%.0f°)' % (side, s['turned']))

    # ---- otočka 360°: rychlá část na čas, pak šetrné docentrování na člověka ----
    def _do_spin(self, d, obs):
        sign = 1 if d == 'right' else -1
        if self._spin is None:
            self.motors.stop()
            self._reset_aim()
            ref = None
            if self.yaw_meter is not None and obs['frame'] is not None:
                ref = self.yaw_meter.prepare(obs['frame'])
            self._spin = {'dir': d, 'phase': 'start', 'ref': ref, 'angle0': self._angle, 'steps': 0,
                          'look': None, 't0': self.clock(), 'cue_n': 0}
        s = self._spin
        if s['phase'] == 'done':
            return self._info(s['note'])
        if s['phase'] == 'start':
            p = self.cfg['spin_power']
            dur = self.cfg['spin_s_' + s['dir']] * self.cfg['spin_fast']
            if self.motors.pulse(sign * p, -sign * p, dur):
                s['phase'] = 'fast'
                if self.tracker is not None:
                    self.tracker.relax()
            return self._info('otáčím se')
        if s['phase'] == 'fast':
            if self.motors.busy():
                return self._info('otáčím se')
            s['phase'] = 'look'
        if self.clock() - s['t0'] > self.SPIN_MAX_S or s['steps'] > self.SPIN_MAX_STEPS:
            return self._spin_end(False, 'otočku jsem nedocentroval, stojím')
        if not self._still(obs):
            return self._info('čekám na ustálený obraz')
        now = self.clock()
        if s['look'] is None:
            s['look'] = now
        dead = self.cfg['dead_deg']
        if obs['visible']:
            s['look'] = now
            if abs(self._angle) <= dead:
                s['cue_n'] += 1
                if s['cue_n'] >= self.CONFIRM:
                    return self._spin_end(True, 'otočka hotová, mám tě uprostřed')
                return self._info('vidím tě')
            s['cue_n'] = 0
            before = self.motors.last_pulse_end
            note = self._aim(obs, self._angle, dead)
            if self.motors.busy() or self.motors.last_pulse_end != before:
                s['steps'] += 1
                s['look'] = None
            return self._info(note or '')
        if now - s['look'] < self.LOOK_SPIN:
            return self._info('rozhlížím se')

        # člověka nevidím: poradí porovnání se snímkem před otočkou, jinak pokračuju ve směru otočky
        want = sign * self.cfg['search_step_deg']
        note = 'ještě tě nevidím, pootočím se'
        if s['ref'] is not None and obs['frame'] is not None:
            yaw, score = self.yaw_meter.offset(s['ref'], self.yaw_meter.prepare(obs['frame']))
            if score >= self.CUE_SCORE:
                left_to_go = s['angle0'] - yaw              # kde by teď v obraze byl člověk, kdyby se nehnul
                if abs(left_to_go) <= dead:
                    return self._spin_end(False, 'jsem v původním směru, ale nevidím tě')
                want = left_to_go * self.STEP_FRACTION
                note = 'poznávám okolí, dorovnávám'
        if self.step(want):
            s['steps'] += 1
            s['look'] = None
        return self._info(note)

    def _spin_end(self, ok, note):
        self._spin['phase'], self._spin['note'] = 'done', note
        self._reset_aim()
        return self._info(note, 'spin_finished' if ok else 'spin_failed')


# ---------------------------------------------------------------------------------------------------------
class Calibration(object):
    """Automatická kalibrace kroků: robot stojí na zemi, udělá impulz, počká na ustálený obraz a z porovnání obrazů
    změří, o kolik se otočil. Střídá vlevo a vpravo, takže zůstává zhruba natočený stejně. update() volat s každým snímkem."""

    DURATIONS = (0.07, 0.10, 0.14)
    REPEATS = 3
    MIN_SCORE = 0.55

    def __init__(self, motors, yaw_meter, cfg, clock=time.time):
        self.motors, self.yaw_meter, self.cfg, self.clock = motors, yaw_meter, cfg, clock
        self.plan = [(d, t) for t in self.DURATIONS for _ in range(self.REPEATS) for d in ('right', 'left')]
        self.i = 0
        self.before = None
        self.results = {}               # (směr, délka) -> [stupně]
        self.failed = 0
        self.done = False
        self.table = None
        self.message = 'kalibrace: čekám na ustálený obraz'
        self._t0 = clock()

    def abort(self, why='kalibrace zrušena'):
        self.motors.stop()
        self.done, self.table, self.message = True, None, why

    def update(self, frame, frame_t):
        if self.done:
            return
        if not self.motors.enabled:
            return self.abort('kalibrace zrušena: vypnutý hlavní vypínač')
        settle = max(self.cfg['settle_s'], 0.6)
        if self.motors.busy() or frame_t < self.motors.last_motion_end + settle or frame_t < self._t0 + settle:
            return
        img = self.yaw_meter.prepare(frame)
        if self.before is not None:                                   # vyhodnotit právě dokončený krok
            d, dur = self.plan[self.i]
            sign = 1 if d == 'right' else -1
            yaw, score = self.yaw_meter.offset(self.before, img, sign)
            if score >= self.MIN_SCORE and yaw * sign > 3.0:
                self.results.setdefault((d, dur), []).append(abs(yaw))
                last = '%.0f°' % abs(yaw)
            else:
                self.failed += 1
                last = 'nezměřeno (shoda %.2f)' % score
            self.message = 'kalibrace %d/%d: %s %.2f s = %s' % (self.i + 1, len(self.plan),
                                                                'vpravo' if sign > 0 else 'vlevo', dur, last)
            self.i += 1
            self.before = None
            if self.i >= len(self.plan):
                return self._finish()
        d, dur = self.plan[self.i]
        sign = 1 if d == 'right' else -1
        p = self.cfg['turn_power']
        self.before = img
        if not self.motors.pulse(sign * p, -sign * p, dur):
            self.before = None

    def _finish(self):
        table = {}
        for d in ('left', 'right'):
            pts = []
            for dur in self.DURATIONS:
                v = sorted(self.results.get((d, dur), []))
                if len(v) >= 2:
                    mid = len(v) // 2
                    pts.append([dur, v[mid] if len(v) % 2 else (v[mid - 1] + v[mid]) / 2.0])
            table[d] = clean_points(pts)
        self.done = True
        if table['left'] and table['right']:
            self.table = table
            txt = '; '.join('%s: %s' % (n, ', '.join('%.2f s = %.0f°' % (t, a) for t, a in table[d]))
                            for d, n in (('left', 'vlevo'), ('right', 'vpravo')))
            self.message = 'kalibrace hotová. %s. Zkontroluj a stiskni Uložit konfiguraci.' % txt
        else:
            self.message = ('kalibrace se nepovedla (nezměřeno %d z %d kroků). Potřebuje světlo a detaily v záběru, '
                            'ne holou zeď. Zůstává původní nastavení.' % (self.failed, len(self.plan)))
