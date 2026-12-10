# -*- coding: utf-8 -*-
"""Testy stavového automatu ovládání gesty (pose_control.py); pohyb testuje test_pose_drive.py. Bez knihoven:
    python3 test_pose_control.py
(funguje i s pytestem, pokud je nainstalovaný)."""
from pose_control import GestureController, DISARMED, ARMED, FOLLOW, GESTURES, motor_power

DT = 0.1                                           # ~10 snímků za sekundu


class Sim(object):
    """Krmí automat snímky v pevných krocích a sbírá události."""

    def __init__(self, **kw):
        self.c = GestureController(**kw)
        self.t = 0.0
        self.events = []
        self.out = None
        self.actions = []

    def feed(self, label, seconds, conf=0.95, person=True, side=None):
        for _ in range(int(round(seconds / DT))):
            self.t += DT
            self.out = self.c.update(label, conf, person, self.t, side)
            self.events += self.out['events']
            self.actions.append(self.out['action'])
        return self.out


def armed_sim(**kw):
    s = Sim(**kw)
    s.feed('both_up', 2.3)
    assert s.c.state == ARMED
    s.feed('none', 1.5)                            # ruce dole: robot je připravený
    s.events, s.actions = [], []
    return s


# ---------- ARM ----------
def test_starts_disarmed_and_ignores_gestures():
    s = Sim()
    for g in ('one_up', 'arm_left', 'arm_right', 't_pose'):
        out = s.feed(g, 1.5)
        assert out['state'] == DISARMED and out['action'] == 'stand', g


def test_both_up_arms_only_after_hold():
    s = Sim()
    s.feed('both_up', 1.5)
    assert s.c.state == DISARMED and s.events == []
    s.feed('both_up', 1.0)
    assert s.c.state == ARMED and s.events == ['armed']


def test_hold_does_not_toggle_repeatedly():
    s = Sim()
    s.feed('both_up', 8.0)
    assert s.c.state == ARMED and s.events == ['armed']          # nezapne a hned nevypne
    s.feed('none', 1.5)
    s.feed('both_up', 2.4)
    assert s.c.state == DISARMED and s.events == ['armed', 'disarmed']


def test_arming_does_not_start_wheels_while_lowering_hands():
    """Chyba z praxe: po pípnutí ARM ruce jdou dolů a cestou je vidět one_up / arm_left / t_pose, robot se rozjel."""
    s = Sim()
    s.feed('both_up', 2.3)
    assert s.c.state == ARMED and s.events == ['armed']
    s.feed('one_up', 0.4); s.feed('arm_left', 0.3); s.feed('t_pose', 0.3); s.feed('arm_right', 0.4); s.feed('one_up', 0.4)
    assert set(s.actions) == {'stand'}, set(s.actions)
    assert s.events == ['armed'] and s.c.state == ARMED
    s.feed('none', 1.0)                                          # ruce dole chvíli: teď je robot připravený
    assert s.feed('one_up', 1.6)['state'] == FOLLOW


def test_disarm_in_follow_after_two_seconds():
    s = armed_sim()
    s.feed('one_up', 1.6)
    out = s.feed('both_up', 1.0)
    assert out['state'] == FOLLOW and out['action'] == 'stand'   # při gestu robot stojí
    assert 0.3 < out['progress'] < 0.8
    out = s.feed('both_up', 1.4)
    assert out['state'] == DISARMED and out['action'] == 'stand' and 'disarmed' in s.events


def test_released_both_up_resumes_following():
    s = armed_sim()
    s.feed('one_up', 1.6)
    s.feed('both_up', 1.0)
    out = s.feed('none', 0.6)
    assert out['state'] == FOLLOW and out['action'] == 'follow'


def test_raising_both_hands_never_starts_following():
    """Chyba z praxe: při zvedání obou rukou je chvíli vidět jen jedna nahoře (one_up) a robot se rozjel sledovat."""
    for lead in (0.3, 0.5, 0.7, 0.9):                            # jak dlouho předbíhá první ruka
        s = armed_sim()
        s.feed('one_up', lead)                                   # první ruka nahoře
        s.feed('both_up', 1.0)                                   # pak obě
        s.feed('one_up', 0.6)                                    # a při spouštění zase jedna dřív dolů
        s.feed('none', 1.0)
        assert 'follow' not in s.events and s.c.state == ARMED, lead
        assert set(s.actions) == {'stand'}, (lead, set(s.actions))


# ---------- sledování ----------
def test_follow_needs_hold_not_a_blip():
    s = armed_sim()
    out = s.feed('one_up', 0.6)                                  # krátké mihnutí ruky
    assert out['state'] == ARMED and out['action'] == 'stand'
    s.feed('none', 1.0)
    s.feed('one_up', 0.5)
    out = s.feed('one_up', 0.7)                                  # držená ruka
    assert out['state'] == FOLLOW and out['action'] == 'follow' and 'follow' in s.events


def test_one_arm_up_follows_and_stays_latched():
    s = armed_sim()
    out = s.feed('one_up', 1.6)
    assert out['state'] == FOLLOW and out['action'] == 'follow'
    out = s.feed('none', 3.0)                                    # ruce dole sledování nepřeruší
    assert out['state'] == FOLLOW and out['action'] == 'follow'


def test_t_pose_stands_and_ends_following():
    s = armed_sim()
    s.feed('one_up', 1.6)
    out = s.feed('t_pose', 0.8)
    assert out['state'] == ARMED and out['action'] == 'stand' and 'stand' in s.events
    out = s.feed('none', 1.5)
    assert out['action'] == 'stand'                              # zůstane stát


def test_turning_gestures_ignored_while_following():
    s = armed_sim()
    s.feed('one_up', 1.6)
    out = s.feed('arm_left', 1.5)
    assert out['state'] == FOLLOW and out['action'] == 'follow'


def test_no_follow_without_person():
    s = armed_sim()
    s.feed('one_up', 1.6)
    out = s.feed('none', 0.3, person=False)
    assert out['action'] == 'stand'


def lost(s, seconds, **kw):
    s.actions = []
    s.feed('none', seconds, person=False, **kw)
    return s.actions


def test_person_lost_waits_then_searches_one_way_then_gives_up():
    s = armed_sim(lost_s=9.0)
    s.feed('one_up', 1.6, side=0.7)
    s.feed('none', 0.5, side=0.7)                                # člověk odešel doprava z obrazu
    assert set(lost(s, 1.4)) == {'stand'}                        # 1,5 s jen čeká
    acts = lost(s, 4.0)
    assert set(acts[2:]) == {'search_right'}, acts               # pak jen jedním směrem
    out = s.feed('none', 5.0, person=False)
    assert out['state'] == ARMED and out['action'] == 'stand' and 'lost' in s.events
    assert s.feed('none', 1.0)['action'] == 'stand'              # po návratu nejede sám od sebe


def test_search_goes_left_when_person_was_on_the_left_and_right_when_unknown():
    s = armed_sim()
    s.feed('one_up', 1.6, side=-0.7)
    assert lost(s, 3.0)[-1] == 'search_left'
    s = armed_sim()
    s.feed('one_up', 1.6)
    assert lost(s, 3.0)[-1] == 'search_right'


def test_person_back_during_search_resumes_following():
    s = armed_sim()
    s.feed('one_up', 1.6, side=0.5)
    s.feed('none', 2.0, person=False)
    out = s.feed('none', 0.5, side=0.3)
    assert out['state'] == FOLLOW and out['action'] == 'follow'


# ---------- otočka 360° ----------
def test_spin_lasts_until_pilot_reports_done():
    s = armed_sim()
    out = s.feed('arm_left', 1.3)
    assert 'spin' in s.events and out['action'] == 'spin_left'
    out = s.feed('none', 6.0, person=False)                      # člověka neuvidí (točí se), otáčí se dál
    assert out['action'] == 'spin_left'
    s.c.finish_spin(s.t)
    out = s.feed('none', 0.3)
    assert out['action'] == 'stand' and 'spin_done' in s.events and s.c.state == ARMED


def test_spin_has_safety_timeout():
    s = armed_sim(spin_timeout_s=5.0)
    s.feed('arm_left', 1.3)
    out = s.feed('none', 5.5, person=False)
    assert out['action'] == 'stand' and 'spin_done' in s.events


def test_no_new_gesture_right_after_spin_without_resting_hands():
    s = armed_sim()
    s.feed('arm_left', 1.3)
    s.c.finish_spin(s.t)
    s.feed('one_up', 1.6)
    assert s.c.state == ARMED
    s.feed('none', 1.2)
    assert s.feed('one_up', 1.6)['state'] == FOLLOW


def test_arm_right_spins_right():
    s = armed_sim()
    assert s.feed('arm_right', 1.3)['action'] == 'spin_right'


def test_spin_needs_hold_and_does_not_repeat_while_arm_held():
    s = armed_sim(spin_timeout_s=2.0)
    assert s.feed('arm_left', 0.4)['action'] == 'stand'          # mihnutí = nic
    s.feed('none', 1.0)
    s.feed('arm_left', 1.3)
    s.feed('arm_left', 3.0)                                      # ruka zůstane nahoře po celou dobu a dál
    assert s.events.count('spin') == 1
    assert s.actions[-5:] == ['stand'] * 5


def test_t_pose_cancels_spin():
    s = armed_sim()
    s.feed('arm_right', 1.3)
    out = s.feed('t_pose', 0.8)
    assert out['action'] == 'stand' and s.c.state == ARMED


def test_disarm_cancels_spin_and_master_switch_too():
    s = armed_sim()
    s.feed('arm_left', 1.3)
    s.c.enabled = False
    out = s.feed('none', 0.3)
    assert out['state'] == DISARMED and out['action'] == 'stand'


def test_start_spin_from_button_only_when_armed():
    s = Sim()
    assert not s.c.start_spin('left', 1.0)                       # ARM vypnutý
    s = armed_sim()
    assert s.c.start_spin('right', s.t) and s.feed('none', 0.5)['action'] == 'spin_right'
    assert not s.c.start_spin('left', s.t)                       # už se točí


def test_low_confidence_is_none_and_unknown_label_too():
    s = armed_sim()
    out = s.feed('one_up', 1.5, conf=0.5)
    assert out['state'] == ARMED and out['action'] == 'stand'
    out = s.feed('banana', 1.0)
    assert out['state'] == ARMED and out['action'] == 'stand'


def test_master_switch_forces_disarmed():
    s = armed_sim()
    s.feed('one_up', 1.6)
    s.c.enabled = False
    out = s.feed('one_up', 0.5)
    assert out['state'] == DISARMED and out['action'] == 'stand' and 'disarmed' in s.events
    s.c.enabled = True
    assert s.feed('one_up', 1.0)['state'] == DISARMED            # po zapnutí vypínače se musí znovu ARM gestem


def test_abort_follow_returns_to_armed_and_needs_new_gesture():
    s = armed_sim()
    s.feed('one_up', 1.6)
    assert s.c.state == FOLLOW and s.c.abort_follow(s.t)
    assert s.c.state == ARMED and not s.c.abort_follow(s.t)
    assert s.feed('one_up', 1.6)['action'] == 'stand'            # ruka ještě nahoře: počká na uvolnění
    s.feed('none', 1.2)
    assert s.feed('one_up', 1.6)['state'] == FOLLOW


def test_motor_power_minimum_and_sign():
    assert motor_power(0.0, 0.18, 0.15) == 0.0
    assert abs(motor_power(0.1, 0.18, 0.15) - 0.15) < 1e-9       # malý příkaz dostane aspoň minimum
    assert abs(motor_power(1.0, 0.18, 0.15) - 0.18) < 1e-9
    assert abs(motor_power(-0.5, 0.4, 0.0) + 0.2) < 1e-9         # bez minima čistě v * rychlost


def test_gesture_names_match_features():
    try:
        import pose_features
    except ImportError:                                          # např. na Macu bez numpy
        return
    assert list(pose_features.CLASSES_DEFAULT) == GESTURES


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
