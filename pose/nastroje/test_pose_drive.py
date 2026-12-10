# -*- coding: utf-8 -*-
"""Testy pohybu (pose_drive.py, pose_config.py) v simulaci. Bez knihoven:  python3 test_pose_drive.py

Simulace: rychlost otáčení podle měření na skutečném robotovi (impulz 0,1 s při výkonu 0,2 ≈ 37°, včetně dojezdu),
obraz zpožděný 0,2 s, ~12 snímků/s, rozmazaný (bez kostry) při rychlém otáčení, záběr ±50°.
Simulace NENÍ skutečný robot: ověřuje logiku, ne tření, baterii ani chování kostry."""
import math
import os
import tempfile

import pose_config
from pose_control import GestureController, DISARMED, ARMED, FOLLOW
from pose_drive import (MotorDriver, StepModel, ScaleEstimator, Pilot, Calibration, observation, clean_points,
                        pixel_angle)
from pose_track import PersonTracker

F_PX = 320.0 / math.tan(math.radians(50.0))
HALF_FOV = 50.0
DT = 0.005
FRAME = 0.083
LATENCY = 0.2


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


class World(object):
    """Robot v počátku, natočení `heading` [°, + doprava]. Člověk na (x doprava, y dopředu) v metrech."""

    def __init__(self, bearing=0.0, dist=2.0, speed_factor=1.0, gain_left=1.0):
        self.t = 100.0
        self.x = self.y = 0.0
        self.heading = 0.0
        self.omega = 0.0
        self.l = self.r = 0.0
        self.k = speed_factor
        self.gain_left = gain_left
        self.person = None
        self.put(bearing, dist)
        self.history = []
        self.commands = []

    def put(self, bearing, dist):
        self.person = (self.x + dist * math.sin(math.radians(bearing)), self.y + dist * math.cos(math.radians(bearing)))

    # rozhraní robota
    def set_motors(self, l, r):
        self.l, self.r = l, r
        self.commands.append((self.t, l, r))

    def stop(self):
        if self.l or self.r:
            self.commands.append((self.t, 0.0, 0.0))
        self.l = self.r = 0.0

    def clock(self):
        return self.t

    def tick(self):
        def wheel(u):
            return 0.0 if abs(u) < 0.07 else u               # pásmo, kde se kolo netočí
        l, r = wheel(self.l), wheel(self.r)
        target = (l - r) / 2.0 * (240.0 / 0.2) * self.k      # °/s
        if target < 0:
            target *= self.gain_left
        if target == 0.0:
            self.omega += (0.0 - self.omega) * min(1.0, DT / 0.05)   # dojezd
        else:
            self.omega = target
        self.heading += self.omega * DT
        v = (l + r) / 2.0 * 1.3
        self.x += v * DT * math.sin(math.radians(self.heading))
        self.y += v * DT * math.cos(math.radians(self.heading))
        self.t += DT
        self.history.append((self.t, self.heading, self.x, self.y, self.omega, self.person))
        if len(self.history) > 400:
            del self.history[:200]

    def walk(self, rig, dist, speed=0.8):
        """Člověk plynule dojde (po přímce od robota) na vzdálenost `dist`."""
        while True:
            angle, d = self.truth()
            if abs(d - dist) < 0.05:
                return
            self.put(self.heading + angle, d + math.copysign(min(speed * 0.1, abs(dist - d)), dist - d))
            rig.run(0.1)

    def truth(self):
        """(úhel k člověku [°], vzdálenost [m])"""
        dx, dy = self.person[0] - self.x, self.person[1] - self.y
        return wrap(math.degrees(math.atan2(dx, dy)) - self.heading), math.hypot(dx, dy)

    def camera(self):
        """Co kamera právě dodá: svět před LATENCY sekundami."""
        when = self.t - LATENCY
        past = self.history[0] if self.history else (self.t, self.heading, self.x, self.y, 0.0, self.person)
        for h in reversed(self.history):
            if h[0] <= when:
                past = h
                break
        _, heading, x, y, omega, person = past
        if person is None:
            return None, 0.0, heading, abs(omega)
        dx, dy = person[0] - x, person[1] - y
        return wrap(math.degrees(math.atan2(dx, dy)) - heading), math.hypot(dx, dy), heading, abs(omega)


class FakeYaw(object):
    """Místo porovnání obrazů: "snímek" je natočení robota; spolehlivé jen do 55°."""

    def __init__(self, ok=True):
        self.ok = ok

    def prepare(self, frame):
        return frame

    def offset(self, a, b, sign=0):
        d = wrap(b - a)
        if not self.ok or abs(d) > 55.0:
            return 0.0, 0.2
        return d, 0.9


class Rig(object):
    """Stejné zapojení jako smyčka v notebooku 07."""

    def __init__(self, world, yaw=None, steps=None, **cfg):
        self.w = world
        self.cfg = dict(pose_config.DEFAULTS, **cfg)
        self.motors = MotorDriver(world, clock=world.clock)
        self.motors.set_enabled(True)
        self.tracker = PersonTracker()
        self.pilot = Pilot(self.motors, steps or StepModel(), self.cfg, F_PX, tracker=self.tracker,
                           yaw_meter=yaw if yaw is not None else FakeYaw(), clock=world.clock)
        self.ctrl = GestureController()
        self.events, self.notes = [], []
        self.out = None
        self._next = world.t

    def run(self, seconds, label='none'):
        end = self.w.t + seconds
        while self.w.t < end:
            self.w.tick()
            self.motors.tick()
            if self.w.t >= self._next:
                self._next += FRAME
                self.frame(label)

    def frame(self, label):
        now = self.w.t
        self.motors.beat()
        angle, dist, heading, omega = self.w.camera()
        cands = []
        if angle is not None and abs(angle) < HALF_FOV and omega < 90.0:
            cx = 320.0 + F_PX * math.tan(math.radians(angle))
            cands.append({'cx': cx, 'scale': F_PX * 0.5 / dist, 'label': label, 'conf': 0.95})
        idx = None
        if self.pilot.settled({'frame_t': now}):
            idx = self.tracker.choose(cands, now, self.ctrl.state != DISARMED, hold=self.pilot.maneuvering)
        c = cands[idx] if idx is not None else None
        side = None if c is None else (c['cx'] - 320.0) / 320.0
        self.out = self.ctrl.update(c and c['label'], 0.95 if c else 0.0, c is not None, now, side)
        obs = observation(c is not None, c and c['cx'], c['scale'] if c else 0.0, False, c and c['label'], now, heading)
        info = self.pilot.update(self.out, obs)
        if info['event'] in ('spin_finished', 'spin_failed'):
            self.ctrl.finish_spin(now)
        elif info['event'] == 'search_exhausted':
            self.ctrl.abort_follow(now)
        if info['event']:
            self.events.append(info['event'])
        self.events += self.out['events']
        if info['note']:
            self.notes.append(info['note'])

    def arm(self):
        self.run(2.6, 'both_up')
        assert self.ctrl.state == ARMED, self.ctrl.state
        self.run(2.0)
        del self.events[:]

    def gesture(self, label, seconds=1.6):
        self.run(seconds, label)

    def pulses_since(self, t):
        return [c for c in self.w.commands if c[0] >= t and (c[1] or c[2])]


# ---------- základní díly ----------
def test_step_model_interpolates_and_never_uses_shorter_than_measured():
    m = StepModel({'left': [[0.08, 20], [0.12, 40]], 'right': [[0.08, 30], [0.12, 60]]})
    assert m.duration('left', 5) == 0.08 and abs(m.duration('left', 30) - 0.10) < 1e-9
    assert abs(m.degrees('right', 0.10) - 45) < 1e-9
    assert m.duration('left', 500) <= m.max_dur


def test_clean_points_rejects_nonmonotonic():
    assert clean_points([[0.1, 40], [0.07, 45], [0.14, 30]]) == []
    assert clean_points([[0.07, 20], [0.1, 18], [0.14, 50]]) == [[0.07, 20.0], [0.14, 50.0]]


def test_motor_driver_disabled_pulse_and_watchdog():
    w = World()
    m = MotorDriver(w, clock=w.clock)
    m.drive(0.3, 0.3)
    assert (w.l, w.r) == (0.0, 0.0) and not m.pulse(0.2, -0.2, 0.1)
    m.set_enabled(True)
    assert m.pulse(0.2, -0.2, 0.1)
    m.drive(0.5, 0.5)                                    # do impulzu se nesahá
    assert (w.l, w.r) == (0.2, -0.2)
    for _ in range(25):
        w.tick(); m.tick()
    assert (w.l, w.r) == (0.0, 0.0) and not m.busy()
    m.beat(); m.drive(0.3, 0.3)
    for _ in range(140):                                 # 0,7 s bez beat(): watchdog zastaví
        w.tick(); m.tick()
    assert (w.l, w.r) == (0.0, 0.0)
    m.drive(0.3, 0.3); m.set_enabled(False)
    assert (w.l, w.r) == (0.0, 0.0)


def test_pulse_still_ends_after_a_failed_motor_write():
    w = World()
    m = MotorDriver(w, clock=w.clock)
    m.set_enabled(True)
    m.pulse(0.2, -0.2, 0.05)
    real, fails = w.stop, [2]

    def flaky():
        if fails[0]:
            fails[0] -= 1
            raise IOError('I2C')
        real()
    w.stop = flaky
    for _ in range(40):
        w.tick()
        try:
            m.tick()
        except IOError:
            pass
    assert (w.l, w.r) == (0.0, 0.0) and not m.busy()


def kps(width=60.0, torso=78.0, hips=True, top=100.0):
    k = [[0.0, 0.0, 0.0] for _ in range(18)]
    k[5] = [320 - width / 2, top, 0.9]; k[6] = [320 + width / 2, top, 0.9]
    if hips:
        k[11] = [300, top + torso, 0.9]; k[12] = [340, top + torso, 0.9]
    return k


def test_scale_does_not_jump_far_when_hips_vanish_and_body_turns_sideways():
    e = ScaleEstimator()
    for i in range(10):
        e.update(kps(), i * 0.1)
    before = e.value
    for i in range(10):                                  # 1 s bokem a bez boků: šířka ramen na třetinu
        e.update(kps(width=20, hips=False), 1.0 + i * 0.1)
    assert e.value > 0.8 * before, (before, e.value)
    e.update(kps(width=120, torso=156), 2.1)             # přiblížení platí hned (brzdit)
    assert e.value > 1.5 * before


def test_config_roundtrip_clamps_and_survives_zeroed_file():
    d = tempfile.mkdtemp()
    p = os.path.join(d, 'pose_config.json')
    cfg, steps, _ = pose_config.load(p)
    assert cfg == pose_config.DEFAULTS and steps is None
    cfg.update(spin_s_left=2.35, dist_m=2.4, armed_center=False)
    pose_config.save(p, cfg, StepModel().dump())
    back, steps, _ = pose_config.load(p)
    assert back == cfg and steps['left'][0] == [0.07, 25.0]
    with open(p, 'w') as f:
        f.write('{"settings": {"speed": 99, "dist_m": "x", "multi": 3}}')
    back, _, _ = pose_config.load(p)
    assert back['speed'] == 0.60 and back['dist_m'] == 2.0 and back['multi'] is True
    with open(p, 'wb') as f:
        f.write(b'\0' * 500)                             # jako poškozená kopie notebooku na kartě
    back, steps, msg = pose_config.load(p)
    assert back == pose_config.DEFAULTS and steps is None and 'poškozený' in msg


# ---------- natáčení v ARMED ----------
def test_disarmed_never_moves():
    w = World(bearing=40)
    r = Rig(w)
    r.run(4.0, 'one_up')
    assert w.commands == []


def test_armed_centers_without_oscillating_even_if_calibration_is_off():
    for factor in (0.7, 1.0, 1.4, 1.8):
        for bearing in (-45, -32, 33, 46):
            w = World(bearing=0, speed_factor=factor)
            r = Rig(w)
            r.arm()
            w.put(w.heading + bearing, 2.0)
            t = w.t
            r.run(8.0)
            angle = w.truth()[0]
            n = len(r.pulses_since(t))
            assert abs(angle) <= 27 and n <= 4, (factor, bearing, angle, n)
            t = w.t
            r.run(4.0)
            assert r.pulses_since(t) == [], (factor, bearing, 'kmitá i po usazení')


def test_armed_ignores_small_offset_and_does_not_turn_during_gesture():
    w = World()
    r = Rig(w)
    r.arm()
    w.put(w.heading + 20, 2.0)
    t = w.t
    r.run(3.0)
    assert r.pulses_since(t) == []
    w.put(w.heading + 40, 2.0)
    r.run(0.1)
    t = w.t
    r.run(0.5, 'one_up')                                 # krátké gesto: během něj se netočí
    assert [c for c in r.pulses_since(t + 0.35)] == []


# ---------- sledování ----------
def test_follow_turns_drives_and_stops_at_distance():
    for factor in (0.7, 1.0, 1.4):
        w = World(bearing=0, dist=2.0, speed_factor=factor)
        r = Rig(w)
        r.arm()
        r.gesture('one_up')
        assert r.ctrl.state == FOLLOW
        w.put(w.heading + 35, 3.8)
        r.run(12.0)
        angle, dist = w.truth()
        assert r.ctrl.state == FOLLOW and abs(angle) <= 27 and 1.5 <= dist <= 2.4, (factor, angle, dist)
        assert min(l + rr for _, l, rr in w.commands) >= -1e-9               # nikdy necouvá
        t = w.t
        r.run(3.0)
        assert r.pulses_since(t) == [], (factor, 'na místě necuká')


def test_follow_person_walking_stays_in_view():
    for factor in (0.7, 1.0, 1.4):
        w = World(bearing=0, dist=2.0, speed_factor=factor)
        r = Rig(w)
        r.arm()
        r.gesture('one_up')
        worst, lost = 0.0, 0
        for i in range(120):                             # 12 s: člověk jde šikmo pryč 0,35 m/s
            px, py = w.person
            w.person = (px + 0.022, py + 0.027)
            r.run(0.1)
            worst = max(worst, abs(w.truth()[0]))
        assert r.ctrl.state == FOLLOW and worst < HALF_FOV and w.truth()[1] < 3.6, (factor, worst, w.truth())


def follow_rig(**cfg):
    w = World(bearing=0, dist=2.0)
    r = Rig(w, **cfg)
    r.arm()
    r.gesture('one_up')
    return w, r


def longest_backing(w, since):
    """Nejdelší souvislé couvání [s] podle příkazů motorům."""
    best, start = 0.0, None
    for t, l, rr in [c for c in w.commands if c[0] >= since] + [(w.t, 0.0, 0.0)]:
        if l < 0 and rr < 0:
            start = t if start is None else start
        elif start is not None:
            best, start = max(best, t - start), None
    return best


def test_backs_off_when_person_comes_close_then_stops_at_distance():
    w, r = follow_rig()
    t = w.t
    spot = (w.x, w.y + 1.1)                              # člověk dojde na pevné místo 1,1 m před robotem
    while w.person[1] > spot[1]:
        w.person = (w.person[0], max(spot[1], w.person[1] - 0.05))
        r.run(0.1)
    r.run(5.0)
    dist = w.truth()[1]
    moves = r.pulses_since(t)
    assert moves and all(l <= 0 and rr <= 0 for _, l, rr in moves), moves[:5]
    assert 1.6 <= dist <= 2.1, dist
    t = w.t
    r.run(3.0)
    assert r.pulses_since(t) == []


def test_reverse_switched_off_only_stands():
    w, r = follow_rig(reverse=False)
    t = w.t
    w.walk(r, 1.0)
    r.run(4.0)
    assert r.pulses_since(t) == []


def test_reverse_is_time_limited_when_person_keeps_pushing():
    w, r = follow_rig()
    t = w.t
    for _ in range(80):                                  # 8 s: člověk se drží stále 1,1 m od robota
        angle = w.truth()[0]
        w.put(w.heading + angle, 1.1)
        r.run(0.1)
    assert 2.0 <= longest_backing(w, t) <= 3.3, longest_backing(w, t)
    t = w.t
    r.run(0.5)
    assert (w.l, w.r) == (0.0, 0.0) and r.pulses_since(t) == []


def test_one_wrong_close_frame_does_not_reverse():
    w, r = follow_rig()
    t = w.t
    old = w.person
    w.put(w.heading, 1.2)                                # chyba trvá jen jeden až dva snímky
    r.run(FRAME * 1.5)
    w.person = old
    r.run(2.0)
    assert [c for c in r.pulses_since(t) if c[1] < 0 and c[2] < 0] == []


def test_no_reverse_when_only_armed():
    w = World(bearing=0, dist=2.0)
    r = Rig(w)
    r.arm()
    t = w.t
    w.walk(r, 1.0)
    r.run(3.0)
    assert r.pulses_since(t) == []


def test_reverse_steers_toward_person_on_the_side():
    for side in (1, -1):
        w, r = follow_rig()
        w.walk(r, 1.2, speed=0.8)
        t = w.t
        w.put(w.heading + side * 18, 1.2)
        r.run(0.8)
        back = [(l, rr) for _, l, rr in r.pulses_since(t) if l < 0 and rr < 0 and abs(l - rr) > 0.005]
        # člověk vpravo (side=1): levé kolo couvá pomaleji, aby se robot stáčel k němu
        assert back and all(side * (abs(rr) - abs(l)) > 0 for l, rr in back), (side, back)


# ---------- hledání ----------
def test_search_finds_person_who_left_to_either_side():
    for sign in (1, -1):
        for factor in (0.7, 1.0, 1.3):
            w = World(bearing=0, speed_factor=factor)
            r = Rig(w)
            r.arm()
            r.gesture('one_up')
            w.put(w.heading + sign * 30, 2.0)
            r.run(0.4)
            w.put(w.heading + sign * 110, 2.0)           # zmizel z obrazu tím směrem
            t = w.t
            r.run(1.3)
            assert r.pulses_since(t + 0.7) == [], 'před 1,5 s se nehledá'
            r.run(14.0)
            assert r.ctrl.state == FOLLOW and abs(w.truth()[0]) <= 30, (sign, factor, w.truth())


def test_search_gives_up_after_full_circle():
    w = World()
    r = Rig(w)
    r.arm()
    r.gesture('one_up')
    start = w.heading
    w.person = None
    r.run(25.0)
    assert 'search_exhausted' in r.events and r.ctrl.state == ARMED, (r.events, r.ctrl.state)
    assert 300 <= abs(w.heading - start) <= 480, w.heading - start
    t = w.t
    r.run(4.0)
    assert r.pulses_since(t) == []


def test_no_search_when_person_vanished_right_in_front():
    w = World(bearing=0, dist=2.0)
    r = Rig(w)
    r.arm()
    r.gesture('one_up')
    w.walk(r, 0.8, speed=1.2)                            # dojde rychle moc blízko ...
    r.run(1.0)
    w.person = None                                      # ... a ramena vyjela ze záběru
    t = w.t
    r.run(8.0)
    moves = r.pulses_since(t)
    assert all(l <= 0 and l == rr for _, l, rr in moves if (l, rr) != (0.0, 0.0)), moves   # netočí se, nejede vpřed
    assert longest_backing(w, t) <= 1.2 and r.pulses_since(t + 1.5) == [], moves          # couvne nejvýš krátce, pak stojí


def test_backs_up_blind_only_briefly_after_person_vanishes_up_close():
    w, r = follow_rig()
    w.walk(r, 0.8, speed=3.0)
    r.run(0.35)
    w.person = None
    t = w.t
    r.run(6.0)
    assert 0.2 <= longest_backing(w, t) <= 1.2 and r.pulses_since(t + 1.5) == [], (longest_backing(w, t), r.pulses_since(t))


# ---------- otočka 360° ----------
def spin(factor, bearing=0.0, yaw=None, gesture='arm_right', gain_left=1.0, person_leaves=False, spin_s=1.5):
    w = World(bearing=bearing, speed_factor=factor, gain_left=gain_left)
    r = Rig(w, yaw=yaw, spin_s_left=spin_s, spin_s_right=spin_s)
    r.arm()
    start = w.heading
    r.gesture(gesture, 1.3)
    if person_leaves:
        w.person = None
    t = w.t
    r.run(16.0)
    return w, r, w.heading - start, t


def test_spin_ends_centered_on_person_for_varying_motor_speed():
    # čas celé otočky v nastavení je 1,5 s, tedy přesný pro faktor ~0,97; ostatní = jiná baterie / podlaha
    for factor in (0.75, 0.9, 1.0, 1.15, 1.3):
        for gesture, sign in (('arm_right', 1), ('arm_left', -1)):
            w, r, turned, t = spin(factor, gesture=gesture)
            angle = w.truth()[0]
            assert 'spin_finished' in r.events and abs(angle) <= 28, (factor, gesture, angle, turned, r.events)
            assert 290 <= sign * turned <= 440, (factor, gesture, turned)
            assert r.ctrl.state == ARMED and 'spin_done' in r.events


def test_spin_is_quick():
    for factor in (0.9, 1.0, 1.15):
        w, r, turned, t = spin(factor)
        last = max(c[0] for c in w.commands if c[1] or c[2])
        assert last - t < 4.5, (factor, last - t)


def test_spin_without_person_uses_image_to_return_to_start():
    w, r, turned, _ = spin(0.8, person_leaves=True)
    assert 'spin_failed' in r.events and abs(wrap(turned)) <= 30, (turned, r.events)


def test_spin_without_person_and_without_image_stops_after_limit():
    w, r, turned, _ = spin(1.0, yaw=FakeYaw(ok=False), person_leaves=True)
    assert 'spin_failed' in r.events and r.ctrl.state == ARMED
    t = w.t
    r.run(3.0)
    assert r.pulses_since(t) == []


def test_t_pose_or_master_switch_stops_spin():
    w = World()
    r = Rig(w)
    r.arm()
    r.gesture('arm_right', 1.3)
    r.run(0.3)
    r.motors.set_enabled(False)                          # STOP v notebooku
    r.ctrl.enabled = False
    assert (w.l, w.r) == (0.0, 0.0)
    t = w.t
    r.run(3.0)
    assert r.pulses_since(t) == [] and r.ctrl.state == DISARMED


# ---------- kalibrace ----------
def calibrate(world, yaw):
    motors = MotorDriver(world, clock=world.clock)
    motors.set_enabled(True)
    cfg = dict(pose_config.DEFAULTS)
    c = Calibration(motors, yaw, cfg, clock=world.clock)
    nxt = world.t
    end = world.t + 60
    while not c.done and world.t < end:
        world.tick(); motors.tick()
        if world.t >= nxt:
            nxt += FRAME
            motors.beat()
            c.update(world.camera()[2], world.t)
    return c


def test_calibration_measures_each_side():
    w = World(speed_factor=1.0, gain_left=0.7)
    c = calibrate(w, FakeYaw())
    assert c.done and c.table, c.message
    left, right = dict((t, a) for t, a in c.table['left']), dict((t, a) for t, a in c.table['right'])
    assert 30 <= right[0.10] <= 42 and left[0.10] < 0.85 * right[0.10], (left, right)


def test_calibration_fails_cleanly_in_the_dark():
    w = World()
    c = calibrate(w, FakeYaw(ok=False))
    assert c.done and c.table is None and 'nepovedla' in c.message


if __name__ == '__main__':
    names = sorted(n for n in dir() if n.startswith('test_'))
    failed = 0
    for n in names:
        try:
            globals()[n]()
            print('ok     ', n)
        except AssertionError as e:
            failed += 1
            print('SELHALO', n, e)
    print('%d testu, %d selhalo' % (len(names), failed))
    raise SystemExit(1 if failed else 0)
