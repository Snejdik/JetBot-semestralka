# -*- coding: utf-8 -*-
"""Nastavení živého notebooku 07 v jednom souboru (pose_config.json). Čistý Python.

Hlavní vypínač "POVOLIT GESTA" se schválně neukládá: po spuštění je vždy vypnutý."""
import json
import os

# klíč: (výchozí, nejmenší, největší); u zaškrtávátek jen výchozí hodnota
SPEC = {
    'dist_m': (2.0, 0.8, 5.0),           # odstup při sledování [m]
    'speed': (0.30, 0.10, 0.60),         # rychlost jízdy vpřed
    'min_power': (0.12, 0.0, 0.30),      # pod tímto výkonem se kola netočí
    'steer': (0.5, 0.1, 1.0),            # jak moc se za jízdy přibrzdí vnitřní kolo
    'thresh': (0.8, 0.4, 0.99),          # práh jistoty gesta
    'torso_cm': (50.0, 40.0, 65.0),      # délka trupu pro odhad metrů
    'turn_power': (0.20, 0.14, 0.40),    # výkon kroků natáčení (po změně znovu kalibrovat)
    'settle_s': (0.45, 0.25, 1.20),      # po kroku čekat na ustálený obraz [s]
    'dead_deg': (25.0, 12.0, 40.0),      # do tohoto úhlu je člověk "uprostřed"
    'drive_turn_deg': (30.0, 18.0, 45.0),  # za jízdy: nad tímto úhlem zastavit a natočit se
    'search_step_deg': (40.0, 20.0, 45.0),
    'spin_power': (0.20, 0.15, 0.50),    # rychlá část otočky 360°
    'spin_s_left': (1.5, 0.4, 8.0),      # čas CELÉ otočky vlevo / vpravo
    'spin_s_right': (1.5, 0.4, 8.0),
    'spin_fast': (0.75, 0.4, 1.0),       # jaká část otočky běží rychle na čas (zbytek se docentruje)
    'view_fov': (100.0, 90.0, 120.0),    # šířka narovnaného záběru pro kostru [°]
    'full_corner': (0.2, 0.0, 1.0),      # fialové rohy náhledu
    'ui_fps': (10.0, 1.0, 20.0),
    'back_speed': (0.22, 0.12, 0.40),    # rychlost couvání
    'reverse': (True,),                  # couvat, když je člověk moc blízko (dozadu robot nevidí)
    'armed_center': (True,),
    'multi': (True,),
    'beep': (True,),
    'show': (True,),
    'hd': (True,),
    'calib_power': (0.0, 0.0, 0.40),     # při jakém výkonu proběhla kalibrace (0 = nekalibrováno)
}
DEFAULTS = {k: v[0] for k, v in SPEC.items()}


def _valid(key, value):
    spec = SPEC[key]
    if len(spec) == 1:
        return value if isinstance(value, bool) else spec[0]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        return spec[0]
    return float(min(max(value, spec[1]), spec[2]))


def load(path):
    """Vrací (nastavení, tabulka kroků nebo None, hlášení). Chybějící nebo poškozený soubor = výchozí hodnoty."""
    cfg = dict(DEFAULTS)
    if not os.path.exists(path):
        return cfg, None, 'konfigurace zatím není uložená, používám výchozí hodnoty'
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        values = data['settings']
        for k in SPEC:
            if k in values:
                cfg[k] = _valid(k, values[k])
        return cfg, data.get('steps'), 'konfigurace načtená z %s' % os.path.basename(path)
    except (ValueError, KeyError, TypeError, IOError, OSError) as e:
        return dict(DEFAULTS), None, 'POZOR: %s je poškozený (%s), používám výchozí hodnoty' % (os.path.basename(path), e)


def save(path, cfg, steps=None):
    """Zapíše přes dočasný soubor a vynutí zápis na kartu, aby po odpojení napájení nezůstal prázdný soubor."""
    data = {'settings': {k: cfg[k] for k in SPEC}, 'steps': steps}
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
