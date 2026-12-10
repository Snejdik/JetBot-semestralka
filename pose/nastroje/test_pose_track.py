# -*- coding: utf-8 -*-
"""Testy výběru cílového člověka (pose_track.py): python3 test_pose_track.py"""
from pose_track import PersonTracker


def P(cx, scale, label='none', conf=0.95):
    return {'cx': cx, 'scale': scale, 'label': label, 'conf': conf}


def test_single_person_is_target():
    t = PersonTracker()
    assert t.choose([P(320, 90)], 0.0, False) == 0


def test_without_lock_gesture_owner_wins_then_largest():
    t = PersonTracker()
    assert t.choose([P(100, 60), P(500, 120)], 0.0, False) == 1                       # nikdo nic: největší (nejbližší)
    t = PersonTracker()
    assert t.choose([P(100, 60, 'both_up'), P(500, 120)], 0.0, False) == 0           # kdo zvedl ruce, ten je cíl


def test_lock_keeps_the_same_person_even_if_other_raises_hands():
    t = PersonTracker()
    t.choose([P(100, 70, 'both_up'), P(500, 120)], 0.0, False)                         # první člověk (vlevo) zapne ARM
    now = 0.1
    for _ in range(20):
        idx = t.choose([P(110, 70), P(500, 120, 'one_up')], now, True)                 # druhý vpravo dává gesto
        assert idx == 0, idx
        now += 0.1


def test_target_followed_while_moving_and_when_people_swap_order():
    t = PersonTracker()
    t.choose([P(100, 70, 'both_up'), P(500, 120)], 0.0, False)
    x = 100
    for i in range(30):
        x += 8                                                                         # cíl pomalu jde doprava
        idx = t.choose([P(500, 120), P(x, 70)], 0.1 * (i + 1), True)                    # seznam je v jiném pořadí
        assert idx == 1, (i, idx)


def test_no_jump_to_another_person_when_target_disappears():
    t = PersonTracker()
    t.choose([P(100, 70, 'both_up')], 0.0, False)
    for i in range(10):                                                                # cíl zmizí, ve scéně zůstane jen druhý člověk
        assert t.choose([P(520, 150)], 0.5 + 0.1 * i, True) is None


def test_target_found_again_after_short_gap():
    t = PersonTracker()
    t.choose([P(100, 70, 'both_up')], 0.0, False)
    assert t.choose([], 0.3, True) is None
    assert t.choose([P(140, 72), P(500, 150)], 0.8, True) == 0


def test_lock_released_after_relock_time():
    t = PersonTracker(relock_s=3.0)
    t.choose([P(100, 70, 'both_up')], 0.0, False)
    for i in range(40):
        t.choose([P(520, 150)], 0.1 * (i + 1), True)
    assert t.choose([P(520, 150)], 4.5, True) == 0                                     # po uvolnění zámku se vybere ten, co tam je


def test_two_similar_people_do_not_swap_when_apart():
    t = PersonTracker()
    t.choose([P(150, 90, 'both_up'), P(480, 92)], 0.0, False)
    for i in range(30):
        a, b = 150 + i, 480 - i
        assert t.choose([P(b, 92), P(a, 90)], 0.1 * (i + 1), True) == 1


def test_shift_keeps_lock_across_robot_step():
    t = PersonTracker()
    t.choose([P(520, 90, 'both_up')], 0.0, False)
    t.shift(40.0, 268.5)                                                               # robot se otočil doprava k cíli
    assert t.choose([P(300, 90), P(620, 150)], 0.8, True) == 0


def test_after_big_turn_target_is_recognised_by_size():
    t = PersonTracker()
    t.choose([P(320, 90, 'both_up')], 0.0, False)
    t.relax()
    assert t.choose([P(330, 200), P(90, 95)], 2.0, True, hold=True) == 1


def test_lock_does_not_expire_while_robot_maneuvers():
    t = PersonTracker(locked_relock_s=3.0)
    t.choose([P(100, 70, 'both_up')], 0.0, False)
    for i in range(100):
        t.choose([], 0.1 * (i + 1), True, hold=True)
    assert t.target is not None


def test_lone_person_much_closer_is_accepted_during_search():
    t = PersonTracker()
    t.choose([P(320, 90, 'both_up')], 0.0, False)
    got = [t.choose([P(330, 200)], 2.0 + 0.1 * i, True, hold=True) for i in range(4)]
    assert got == [None, None, 0, 0], got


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
