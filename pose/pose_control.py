# -*- coding: utf-8 -*-
"""Stavový automat ovládání gesty (bez motorů a bez modelu, jen logika: jde testovat kdekoliv). Pohyb řeší pose_drive.py.

Dostane každý snímek třídu gesta z natrénovaného klasifikátoru (viz pose_features.py, notebook 06)
a rozhodne, co má robot dělat. Čistý Python, funguje na JetBotu (3.6) i na Macu.

Gesta (třídy):
    none       ruce dole
    both_up    obě ruce nahoře            zapnout / vypnout ARM (držet 2 s)
    one_up     jedna ruka nahoře          následuj mě (kterákoliv ruka: čelem i zády)
    t_pose     T-póza (obě ruce do stran) stůj
    arm_left   ruka rovně do strany, na levé straně OBRAZU    otoč se o 360° doleva
    arm_right  ruka rovně do strany, na pravé straně OBRAZU   otoč se o 360° doprava
    (levá a pravá se bere v obraze robota, ne podle anatomie: ze zad i zepředu se pak chová stejně.)

Stavy:
    DISARMED  jen se dívá (kostra běží), motory se nehýbou, reaguje jen na obě ruce nahoře
    ARMED     reaguje na gesta; one_up spustí sledování, arm_left/arm_right udělá celou otočku 360°
    FOLLOW    sleduje člověka; ruce dole sledování nepřeruší, T-póza ho ukončí, dlouhá ztráta osoby ho ukončí

Co brání nechtěnému rozjezdu:
    * po zapnutí/vypnutí ARM, po otočce i po T-póze musí být ruce chvíli dole (`rest_s`), než se přijme další gesto;
      jinak by ruka cestou dolů (one_up, arm_left...) robota rozjela hned po pípnutí;
    * gesto s pohybem se uzná až po podržení (`dwell`: sledování 0,6 s, otočka 0,8 s), ne po 3 snímcích;
    * obě ruce nahoře zapnou ARM, držené arm_on_s, a vypnou ho, držené arm_off_s (z ARMED i FOLLOW).
Při neviditelné osobě robot nikdy nejede dopředu. Jen při ztrátě sledování hledá člověka otáčením na místě
(jedním směrem, tam kde byl naposledy). Otočka 360° trvá, dokud pilot (pose_drive.py) neohlásí konec přes finish_spin();
spin_timeout_s je jen pojistka. Obě akce jsou jen otáčení na místě, robot nikam nejede.
"""
import math

DISARMED, ARMED, FOLLOW = 'DISARMED', 'ARMED', 'FOLLOW'
GESTURES = ['none', 'both_up', 'one_up', 't_pose', 'arm_left', 'arm_right']
ACTIONS = ('stand', 'follow', 'spin_left', 'spin_right', 'search_left', 'search_right')

DWELL_DEFAULT = {'one_up': 1.0, 'arm_left': 1.0, 'arm_right': 1.0, 't_pose': 0.4}   # [s] od prvního snímku gesta


class GestureController(object):
    def __init__(self, thresh=0.8, confirm=3, arm_on_s=2.0, arm_off_s=2.0, lost_s=30.0, search_after_s=1.5,
                 rest_s=0.8, arm_grace_s=1.5, spin_timeout_s=18.0, dwell=None):
        self.thresh = thresh          # pod touto jistotou se gesto bere jako none
        self.confirm = confirm        # tolik shodných snímků po sobě, než se gesto uzná (odfiltruje jednosnímkové chyby)
        self.arm_on_s = arm_on_s
        self.arm_off_s = arm_off_s
        self.lost_s = lost_s          # pojistka: po takové době ztráty se sledování ukončí (hledání obvykle skončí dřív samo)
        self.search_after_s = search_after_s   # po jaké době ztráty začne robot hledat otáčením na místě
        self.rest_s = rest_s          # jak dlouho musí být ruce dole, než se po přepnutí/otočce přijme další gesto
        self.arm_grace_s = arm_grace_s         # po zapnutí ARM se nejméně tak dlouho nereaguje na nic
        self.spin_timeout_s = spin_timeout_s   # pojistka, kdyby pilot neohlásil konec otočky
        self.dwell = dict(DWELL_DEFAULT)
        if dwell:
            self.dwell.update(dwell)
        self.enabled = True           # hlavní vypínač z notebooku; False = vždy DISARMED
        self.reset()

    def reset(self):
        self.state = DISARMED
        self.label = 'none'           # uznané (odfiltrované) gesto
        self._cand, self._cand_n, self._cand_since = None, 0, 0.0
        self._label_since = None      # od kdy trvá uznané gesto
        self._none_since = None       # od kdy jsou ruce dole (uznané none)
        self._both_since = None
        self._lock = False            # po přepnutí ARM čeká na uvolnění obou rukou
        self._lost_since = None
        self._need_rest = False
        self._grace_until = 0.0
        self._spin_until = None
        self._spin_dir = None
        self._side = 0.0              # kde byl člověk naposledy: -1 vlevo ... +1 vpravo

    # ---- pomocné ----
    def _debounce(self, raw, now):
        if raw == self.label:
            self._cand, self._cand_n = None, 0
        elif raw == self._cand:
            self._cand_n += 1
        else:
            self._cand, self._cand_n, self._cand_since = raw, 1, now
        if self._cand is not None and self._cand_n >= self.confirm:
            self.label = self._cand
            self._label_since = self._cand_since        # držení se počítá od prvního snímku, ne až od potvrzení
            self._cand, self._cand_n = None, 0
        if self._label_since is None:
            self._label_since = now
        return self.label

    def _held(self, now):
        return now - self._label_since if self._label_since is not None else 0.0

    def start_spin(self, direction, now):
        """Spustí otočku 360° (i z notebooku: tlačítko zkušební otočky). Jen v ARMED; vrací, jestli se spustila."""
        if self.state != ARMED or self.spinning(now):
            return False
        self._spin_until = now + self.spin_timeout_s
        self._spin_dir = 'spin_left' if direction == 'left' else 'spin_right'
        return True

    def finish_spin(self, now):
        """Pilot hlásí, že otočka skončila: příští update() vyšle 'spin_done' a počká na ruce dole."""
        if self._spin_until is not None:
            self._spin_until = min(self._spin_until, now)

    def abort_follow(self, now):
        """Ukončí sledování (např. když je pořád překážka v cestě): zpět do ARMED, ruce dole, pak nové gesto."""
        if self.state != FOLLOW:
            return False
        self.state = ARMED
        self._need_rest = True
        self._none_since = None
        return True

    def _search_action(self, lost_for):
        """Po ztrátě chvíli stát, pak hledat jedním směrem: tam, kudy člověk zmizel (neznámé = doprava).
        Kroky a rozhlížení dělá pilot."""
        if lost_for < self.search_after_s:
            return None
        return 'search_right' if self._side >= 0 else 'search_left'

    def spinning(self, now):
        return self._spin_until is not None and now < self._spin_until

    # ---- hlavní krok ----
    def update(self, label, conf, person_ok, now, side=None):
        """label: třída z klasifikátoru (nebo None), conf: její jistota, person_ok: je vidět tělo, now: čas [s],
        side: kde je člověk v obraze (-1 vlevo ... +1 vpravo; pro hledání po ztrátě).
        Vrací dict: state, action, label, events ('armed', 'disarmed', 'follow', 'stand', 'lost', 'spin', 'spin_done'), progress (0..1)."""
        events = []
        raw = label if (person_ok and label in GESTURES and conf >= self.thresh) else 'none'
        lab = self._debounce(raw, now)
        if person_ok and side is not None and abs(side) > 0.05:
            self._side = float(side)

        if not self.enabled:                                   # hlavní vypínač z notebooku
            if self.state != DISARMED:
                events.append('disarmed')
            self.reset()
            return self._out('stand', events, 0.0)

        if person_ok:
            self._lost_since = None
        elif self._lost_since is None:
            self._lost_since = now
        lost_for = (now - self._lost_since) if self._lost_since is not None else 0.0

        # ruce dole (uznané none): potřeba pro další gesto po přepnutí / otočce
        if lab == 'none':
            if self._none_since is None:
                self._none_since = now
        else:
            self._none_since = None
        rest_ok = (self._none_since is not None and (now - self._none_since) >= self.rest_s and now >= self._grace_until)
        if self._need_rest and rest_ok:
            self._need_rest = False

        # držení obou rukou nahoře: zapnutí / vypnutí ARM
        if lab == 'both_up' and person_ok:
            if self._both_since is None:
                self._both_since = now
            if self.state == ARMED:
                self._need_rest = True                         # po obou rukách nahoře (i krátce) se robot sám nerozjede
                self._none_since = None
        else:
            self._both_since = None
            self._lock = False
        held_both = (now - self._both_since) if self._both_since is not None else 0.0
        need = self.arm_on_s if self.state == DISARMED else self.arm_off_s
        if self._both_since is not None and not self._lock and held_both >= need:
            if self.state == DISARMED:
                self.state = ARMED
                events.append('armed')
            else:
                self.state = DISARMED
                events.append('disarmed')
                self._spin_until = None
            self._lock = True
            self._need_rest = True
            self._none_since = None
            self._grace_until = now + self.arm_grace_s
        progress = 0.0 if self._lock else min(held_both / need, 1.0) if need > 0 else 0.0

        action = 'stand'
        if self.state == DISARMED:
            pass
        elif lab in ('both_up', 't_pose') and self.spinning(now):
            self._spin_until = None                            # gesto "stůj" během otočky ji ukončí
            events.append('stand')
            self._need_rest = True
        elif self.spinning(now):
            action = self._spin_dir                            # otočka 360° běží, i když člověka zrovna nevidíme
        else:
            if self._spin_until is not None:                   # právě doběhla
                self._spin_until = None
                events.append('spin_done')
                self._need_rest = True
                self._none_since = None
            if lab == 'both_up':
                pass                                           # při držení ARM gesta robot stojí
            elif self.state == ARMED:
                if not self._need_rest:
                    held = self._held(now)
                    if lab == 'one_up' and held >= self.dwell['one_up'] and person_ok:
                        self.state = FOLLOW
                        events.append('follow')
                        action = 'follow'
                    elif lab in ('arm_left', 'arm_right') and held >= self.dwell[lab] and person_ok:
                        self._spin_until = now + self.spin_timeout_s
                        self._spin_dir = 'spin_left' if lab == 'arm_left' else 'spin_right'
                        events.append('spin')
                        action = self._spin_dir
            elif self.state == FOLLOW:
                if lab == 't_pose' and self._held(now) >= self.dwell['t_pose']:
                    self.state = ARMED
                    events.append('stand')
                    self._need_rest = True
                    self._none_since = None
                elif lost_for >= self.lost_s:
                    self.state = ARMED
                    events.append('lost')
                    self._need_rest = True
                elif not person_ok:
                    # krátká ztráta: stát; delší: hledat otáčením na místě tam, kde byl člověk naposledy
                    action = self._search_action(lost_for) or 'stand'
                else:
                    action = 'follow'
        if not person_ok and action in ('follow',):
            action = 'stand'                                   # naslepo dopředu nejedeme nikdy
        return self._out(action, events, progress)

    def _out(self, action, events, progress):
        return {'state': self.state, 'action': action, 'label': self.label, 'events': events, 'progress': progress}


def _clip(v, lo, hi):
    return max(lo, min(hi, v))


def motor_power(v, speed, min_power=0.0):
    """Převede -1..1 na výkon motoru. Malé hodnoty by kola nerozhýbaly (tření), proto `min_power`:
    každý nenulový příkaz dostane aspoň tolik výkonu. 0 = vypnuto (čistě v * speed)."""
    if abs(v) < 1e-3:
        return 0.0
    p = max(abs(v) * speed, min_power) if min_power > 0 else abs(v) * speed
    return math.copysign(min(p, 1.0), v)
