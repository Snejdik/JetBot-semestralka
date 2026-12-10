# -*- coding: utf-8 -*-
"""Vygeneruje notebooky 1_sber_dat, 2_trenink_colab, 3_zive_gesta (kostra a gesta na dálku). Spuštění: python3 make_notebooks.py
Zdroj pravdy je tenhle soubor (a hotové .ipynb): upravuj tady a znovu vygeneruj."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n').splitlines(True)}


def code(text):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': text.strip('\n').splitlines(True)}


def save(name, cells):
    nb = {'cells': cells,
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python'}},
          'nbformat': 4, 'nbformat_minor': 4}
    with open(os.path.join(HERE, name), 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print('zapsáno', name, len(cells), 'buněk')


# =====================================================================================================
# 05  SBĚR DAT KOSTRY (JetBot)
# =====================================================================================================
nb05 = [
    md(r'''
# 5) Sběr dat kostry (běží na JetBotu)

Sbíráš **body kostry** (ramena, lokty, zápěstí, boky), ne fotky: ukládají se jen čísla, žádný obličej.
Kamera má **stejné nastavení** jako u gest rukou (`camera_settings.json`: rybí oko, barvy, ostření). Nic se tu nemění.

**Postup:** postav JetBota na stůl nebo krabici (0,5 až 0,8 m), ať kamera vidí horní půlku těla. V živém obraze musí být
vidět zelená kostra (ramena + ruce). Vyber **gesto**, odstup se a ulož dávku (je odpočet).

| Gesto | Co dělat | Co dělá robot |
|---|---|---|
| `none` | ruce dole, stání, chůze, ruce v pohybu bez gesta (škrábání, gestikulace pod rameny); **i zády a z boku** | nic |
| `both_up` | obě ruce rovně nahoru | zapnout / vypnout ARM (držet 2 s) |
| `one_up` | jedna ruka nahoru, **střídej levou a pravou** | sleduj mě |
| `t_pose` | obě ruce rovně do stran (T) | stůj |
| `arm_left` | **jedna** ruka rovně do strany, která je **v obraze vlevo** (čelem k robotovi je to tvoje **pravá** ruka, zády levá); druhá dole | otoč se doleva |
| `arm_right` | totéž na druhou stranu (čelem tvoje **levá**) | otoč se doprava |

Strany se berou **v obraze robota**, ne podle ruky. Kdyby ses spletl, notebook takové snímky při ukládání zahodí a napíše to.

**Je to jedna sada dat a gesta jsou univerzální**, proto tu není žádné nastavení pohledu ani vzdálenosti. Stačí vybrat gesto a
**hýbat se během dávky**: přibližuj se a vzdaluj (1,5 až 4 m), otáčej se čelem i zády, mírně střídej polohu v záběru. Dávka trvá ~5 s a gesto drž celou dobu.
Stejné gesto je jedna třída bez ohledu na to, odkud ho dáváš (čelem i zády), proto stačí 6 tříd.

**Kolik:** zhruba **2 až 4 dávky po 60 na gesto** (celkem asi 10 minut). `none` nasbírej pestře (stání, chůze, ruce v pohybu, zády, z boku).
Víc dávek v **různých situacích** (jiná místnost, jiné světlo, jiné oblečení) pomůže víc než jedna dlouhá. Víc lidí = lepší model; každý piš do pole *člověk*
svým jménem. Test se pak dělá na člověku, který v tréninku nebyl; s jedním člověkem se dělí celé dávky, což není nezávislé, ale na začátek stačí.

**Data jsou na disku v `pose_data/` a přežijí restart notebooku i JetBota**: po spuštění se tabulka načte sama a nové dávky se přidávají.
Tlačítko *zpět* nic nemaže natrvalo (dávku z tohoto spuštění přesune do `pose_data_trash/`).

**Po sběru neměň kameru.** Na konci spusť buňku se zipem a stáhni data na Mac (`./fetch-data.sh` ve složce `pose/`).
'''),
    code(r'''
import os, sys, time, json, glob, shutil, threading
from uuid import uuid1
import numpy as np, cv2
import ipywidgets.widgets as widgets
from IPython.display import display

sys.path.insert(0, os.getcwd())                                   # pose_engine.py, pose_features.py
sys.path.insert(0, '/workspace/jetbot/notebooks/gestures')        # gesture_cam.py (kamera z gest rukou)
from pose_engine import PoseEngine, draw
import pose_features as pf
from gesture_cam import GestureCamera

CLASSES = pf.CLASSES_DEFAULT
CAM_SETTINGS = '/workspace/jetbot/notebooks/gestures/camera_settings.json'   # stejná korekce jako u gest rukou
DATA_DIR = 'pose_data'
for c in CLASSES:
    os.makedirs(os.path.join(DATA_DIR, c), exist_ok=True)
print('třídy:', CLASSES)
'''),
    code(r'''
camera = GestureCamera.instance(settings_file=CAM_SETTINGS, preview=False)
camera.ui_enabled = False                      # čtverec pro ruce tu nepotřebujeme
camera.square_enabled = False                  # čtverec 224x224 pro ruce se nepočítá (šetří CPU, kostra jede z celého záběru)
import atexit
atexit.register(lambda: camera.stop() if camera.running else None)    # uvolní kameru i při restartu kernelu
print('nastavení kamery:', {k: camera.cfg[k] for k in ('undistort', 'in_fov', 'out_fov', 'r', 'g', 'b', 'crop_dx')})
pose = PoseEngine()

# barva širokého záběru (kostra a náhled): rohy bývají fialové; víc = méně fialové, ale při přehnání zezelená. Čtverec pro ruce se nemění.
VIEW_FILE = 'pose_view.json'
try:
    _v = json.load(open(VIEW_FILE, encoding='utf-8'))
except Exception:
    _v = {}
full_corner = widgets.FloatSlider(value=float(_v.get('full_corner', 0.15)), min=0.0, max=1.0, step=0.05,
                                  description='rohy (fialová vs. zelená)', style={'description_width': '190px'},
                                  layout=widgets.Layout(width='520px'))


def _on_corner(ch):
    camera.corr.set_full_corner(ch['new'])
    try:
        json.dump({'full_corner': ch['new']}, open(VIEW_FILE, 'w', encoding='utf-8'))
    except Exception:
        pass


full_corner.observe(_on_corner, names='value')
camera.corr.set_full_corner(full_corner.value)

state = {'kps': None, 'seq': 0, 'run': True, 'mode': 'letterbox', 'fps': 0.0, 'kbs': 0.0, 'bytes': 0, 'error': None,
         'cls': None}
import socket


def _my_ip():
    s_ = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s_.connect(('10.255.255.255', 1))
        return s_.getsockname()[0]
    except Exception:
        return ''
    finally:
        s_.close()


MY_IP = _my_ip()
FAST_NET = bool(MY_IP) and not MY_IP.startswith('172.20.10.')       # hotspot iPhonu (172.20.10.x) = úzká síť; doma na Endurance není co šetřit
view_img = widgets.Image(format='jpeg', width=640 if FAST_NET else 427, height=360 if FAST_NET else 240)
preview_hd = widgets.Checkbox(value=FAST_NET, description='kvalitní náhled 640×360 (doma na Endurance; na hotspotu vypni)')
preview_hd.observe(lambda ch: (setattr(view_img, 'width', 640 if ch['new'] else 427), setattr(view_img, 'height', 360 if ch['new'] else 240)), names='value')
stat = widgets.HTML()
# síť: do prohlížeče jde jen zmenšený JPEG několikrát za sekundu, ne každý snímek (jako v notebooku 03 u gest rukou)
show = widgets.Checkbox(value=True, description='posílat obraz do prohlížeče (vypnutí šetří Wi-Fi)')
ui_fps = widgets.IntSlider(value=20 if FAST_NET else 8, min=1, max=30, description='obraz [fps]')


def pose_loop():
    last, n, t0, ui_t = None, 0, time.time(), 0.0
    while state['run']:
        try:
            raw = camera.raw
            if raw is None or raw is last:
                time.sleep(0.003)
                continue
            last = raw
            full = camera.corr.full(raw)               # narovnaný široký záběr 640x360
            kps = pose(full, state['mode'])
            state['kps'] = kps
            state['seq'] += 1
            n += 1
            now = time.time()
            if now - t0 >= 1.0:
                state['fps'], state['kbs'] = n / (now - t0), state['bytes'] / 1000.0 / (now - t0)
                n, state['bytes'], t0 = 0, 0, now
            if now - ui_t >= (1.0 / ui_fps.value if show.value else 0.5):
                ui_t = now
                found = pf.body_ok(kps)
                sel = state.get('cls')                  # vybrané gesto: živě ukážeme, jestli ho aktuální póza splňuje
                okc, why = pf.explain(kps, sel) if sel else (found, '')
                verdict = ('<b style="color:green">&#10003; póza platí, uloží se</b>' if okc
                           else '<b style="color:red">&#10007; %s</b>' % why) if sel else ''
                if show.value:                          # kreslení a JPEG jen když se obraz opravdu posílá
                    ok, buf = cv2.imencode('.jpg', (draw(full, kps, pf.THR) if preview_hd.value else cv2.resize(draw(full, kps, pf.THR), (427, 240))),
                                           [int(cv2.IMWRITE_JPEG_QUALITY), 85 if preview_hd.value else 55])
                    if ok:
                        view_img.value = buf.tobytes()
                        state['bytes'] += len(buf)
                stat.value = ('<b>kostra %.0f fps</b> &nbsp; tělo: <b style="color:%s">%s</b> &nbsp; bodů %d/18 &nbsp; '
                              '<small>obraz do prohlížeče %.0f kB/s</small><br>gesto <b>%s</b>: %s'
                              % (state['fps'], 'green' if found else 'red', 'nalezeno' if found else 'NENALEZENO',
                                 int((kps[:, 2] >= pf.THR).sum()), state['kbs'], sel or '-', verdict))
        except Exception as e:                         # vlákno nesmí tiše zemřít
            state['error'] = str(e)
            stat.value = '<b style="color:red">CHYBA: %s</b>' % e
            time.sleep(0.5)


threading.Thread(target=pose_loop, daemon=True).start()
print('kostra běží')
'''),
    code(r'''
person = widgets.Text(value='ja', description='člověk:')
cls = widgets.ToggleButtons(options=CLASSES, description='gesto:')
mode = widgets.Dropdown(options=['letterbox', 'squash', 'center'], value='letterbox', description='záběr:')
n_burst = widgets.IntSlider(value=60, min=20, max=200, description='vzorků:')
countdown = widgets.IntSlider(value=5, min=0, max=15, description='odpočet [s]:')
b_burst = widgets.Button(description='uložit dávku', button_style='info')
b_undo = widgets.Button(description='zpět (smazat poslední dávku)', button_style='warning')
status = widgets.HTML(value='')
table = widgets.HTML(value='')
history = []                                    # cesty k souborům posledních dávek
mode.observe(lambda ch: state.__setitem__('mode', ch['new']), names='value')
cls.observe(lambda ch: state.__setitem__('cls', ch['new']), names='value')
state['cls'] = cls.value


def scan():
    """Spočítá uložené vzorky podle gesta a kdo je nasbíraný."""
    cnt, people = {}, {}
    for c in CLASSES:
        for fn in glob.glob(os.path.join(DATA_DIR, c, '*.json')):
            try:
                b = json.load(open(fn, encoding='utf-8'))
            except Exception:
                continue
            cnt[c] = cnt.get(c, 0) + len(b['kps'])
            people.setdefault(c, set()).add(str(b.get('person', '?')).strip().lower())
    return cnt, people


def refresh():
    cnt, people = scan()
    rows = ['<tr><th align="left">gesto</th><th>vzorků</th><th align="left">lidé</th></tr>']
    for c in CLASSES:
        rows.append('<tr><td>%s</td><td align="right"><b>%d</b></td><td>%s</td></tr>'
                    % (c, cnt.get(c, 0), ', '.join(sorted(people.get(c, [])))))
    table.value = '<table style="border-spacing:10px 1px">' + ''.join(rows) + '</table>'


def collect(c, n):
    """Sbírá platné snímky, dokud jich není n (nebo vyprší čas). Zahozené počítá podle důvodu a živě hlásí průběh."""
    samples, reasons = [], {}
    last = state['seq'] + 1                         # první snímek po stisku může být ještě z dřívějška: počkáme na další
    t0 = time.time()
    t_end = t0 + n / max(state['fps'], 1.0) * 3.0 + 8.0
    t_msg = 0.0
    while len(samples) < n and time.time() < t_end:
        if state['seq'] <= last:
            time.sleep(0.005)
            continue
        last = state['seq']
        k = state['kps']
        ok, why = pf.explain(k, c) if k is not None else (False, 'čekám na kostru')
        if ok and pf.features(k) is None:
            ok, why = False, 'tělo je příliš malé / daleko'
        if ok:
            samples.append(np.round(k, 1).tolist())
        else:
            key = why.split(' (')[0]                 # bez čísel, ať se stejný důvod sečte
            reasons[key] = reasons.get(key, 0) + 1
        if time.time() - t_msg > 0.5:
            t_msg = time.time()
            status.value = 'sbírám <b>%s</b>: %d / %d platných &nbsp;%s' % (
                c, len(samples), n, '' if ok else '<small style="color:#c00">(teď zahazuju: %s)</small>' % why)
    return samples, reasons


def on_burst(_):
    c, who = cls.value, (person.value.strip().lower().replace(' ', '_') or 'ja')      # Honza = honza
    for b in (b_burst, b_undo):
        b.disabled = True
    try:
        for i in range(countdown.value, 0, -1):
            status.value = 'začínám za <b>%d</b> … (%s, %s): postav se a hýbej se během dávky' % (i, c, who)
            time.sleep(1)
        status.value = 'sbírám … drž gesto <b>%s</b>' % c
        samples, reasons = collect(c, n_burst.value)
        if samples:
            fn = os.path.join(DATA_DIR, c, str(uuid1()) + '.json')
            with open(fn, 'w', encoding='utf-8') as f:
                json.dump({'class': c, 'person': who, 'view': 'mix', 'dist': 'mix', 'mode': state['mode'],
                           'frame': [640, 360], 'thr': pf.THR, 't': time.time(), 'kps': samples}, f)
            history.append(fn)
        msg = 'uloženo <b>%d</b> vzorků (%s, %s)' % (len(samples), c, who)
        if reasons:
            top = sorted(reasons.items(), key=lambda kv: -kv[1])[:3]
            msg += '<br><small>zahozeno %d: %s</small>' % (sum(reasons.values()), '; '.join('%s (%dx)' % (w, n) for w, n in top))
        if len(samples) < n_burst.value:
            msg += ' <b style="color:red">&nbsp;málo: drž gesto po celou dávku (a nastav odpočet 3–5 s, ať se stihneš postavit) a opakuj</b>'
        status.value = msg
    finally:
        for b in (b_burst, b_undo):
            b.disabled = False
        refresh()


def on_undo(_):
    # vrací jen dávky uložené v TOMHLE spuštění notebooku a nemaže je: přesune je do pose_data_trash/ (jde vrátit zpět)
    if not history:
        status.value = 'není co vracet (po restartu notebooku se dřívější dávky nedotýkají)'
        return
    fn = history.pop()
    if os.path.exists(fn):
        os.makedirs('pose_data_trash', exist_ok=True)
        shutil.move(fn, os.path.join('pose_data_trash', os.path.basename(fn)))
    status.value = 'poslední dávka vrácena (je v pose_data_trash/, nic se nemaže natrvalo)'
    refresh()


b_burst.on_click(on_burst)
b_undo.on_click(on_undo)
refresh()
_cnt, _people = scan()
status.value = ('načteno z disku: <b>%d vzorků</b> v %s/ (lidé: %s). Nově sbírané se přidávají, nic se nepřepisuje.'
                % (sum(_cnt.values()), DATA_DIR, ', '.join(sorted(set().union(*_people.values()))) if _people else '-'))
display(widgets.VBox([widgets.HBox([view_img, table]), stat]))      # živý obraz hned nad tlačítky
display(person, cls, mode, n_burst, countdown)
display(widgets.HBox([b_burst, b_undo]), status)
display(show, preview_hd, ui_fps, full_corner)                                  # šetření Wi-Fi, barva rohů
'''),
    md(r'''
## Hotovo? Zabal data a stáhni je
Spusť buňku níže, pak na Macu `./fetch-data.sh` ve složce `pose/` (nic se nezadává z JetBota). Soubor `pose_data.zip` nahraj do Colabu (notebook 06).
Do zipu se přibalí i `pose_features.py`, `pose_train.py` a `camera_settings.json`, aby Colab dělal přesně totéž, co JetBot.
'''),
    code(r'''
for fn in ('pose_features.py', 'pose_train.py'):
    shutil.copy(fn, os.path.join(DATA_DIR, fn))
if os.path.exists(CAM_SETTINGS):
    shutil.copy(CAM_SETTINGS, os.path.join(DATA_DIR, 'camera_settings.json'))
shutil.make_archive('pose_data', 'zip', DATA_DIR)
os.makedirs('pose_backup', exist_ok=True)                     # záloha s časem: starší zálohy se nemažou
shutil.copy('pose_data.zip', os.path.join('pose_backup', 'pose_data-%s.zip' % time.strftime('%Y%m%d-%H%M%S')))
print('pose_data.zip: %.2f MB (záloha v pose_backup/)' % (os.path.getsize('pose_data.zip') / 1e6))
cnt, people = scan()
for c in CLASSES:
    print('%-10s %4d vzorků' % (c, cnt.get(c, 0)), sorted(people.get(c, [])))
'''),
    code(r'''
state['run'] = False                           # zastavit vlákno s kostrou a uvolnit kameru
time.sleep(0.3)
camera.stop()
'''),
]

# =====================================================================================================
# 06  TRÉNINK (Colab)
# =====================================================================================================
nb06 = [
    md(r'''
# 6) Trénink klasifikátoru gest nad kostrou (Google Colab)

Model kostry (ResNet18, `trt_pose`) je **předtrénovaný** a zůstává, jak je. Tady trénujeme **vlastní malou síť (MLP)**, která z bodů
těla pozná gesto. Vstup jsou jen čísla (polohy ramen, loktů, zápěstí a boků vzhledem k tělu), žádné fotky.

1. **Soubor → Nahrát** tenhle notebook, běhové prostředí stačí **CPU** (GPU není potřeba, trénink trvá sekundy).
2. Spouštěj buňky odshora a nahraj `pose_data.zip` z JetBota (notebook 1_sber_dat).
3. Na konci se stáhnou `pose_gesture.pth` a `pose_gesture.json` → na JetBota přes `./push-model.sh` ve složce `pose/`.

**Poctivé číslo:** pokud je v datech víc lidí, testuje se na člověku, který **nebyl** v tréninku (`TEST_PERSON`). S jedním člověkem se dělí celé
dávky, ale to není nezávislý test.
'''),
    code(r'''
import os, sys, zipfile, json, random
import numpy as np
import torch
print('torch', torch.__version__, '| GPU:', torch.cuda.is_available(), '(pro tenhle trénink stačí CPU)')
from google.colab import files

if not os.path.isdir('/content/pose_data'):
    up = files.upload()                      # vyber pose_data.zip
    with zipfile.ZipFile(list(up.keys())[0]) as z:
        z.extractall('/content/pose_data')
sys.path.insert(0, '/content/pose_data')     # pose_features.py a pose_train.py jsou součástí zipu
import pose_features as pf
import pose_train as pt
'''),
    code(r'''
import pandas as pd
D = pf.load_dataset('/content/pose_data', classes=pf.CLASSES_DEFAULT)      # pevně šest gest (žádné cizí složky jako __pycache__)
CLASSES = D['classes']
print('třídy:', CLASSES, '| vzorků celkem:', len(D['y']))
df = pd.DataFrame({'trida': [CLASSES[i] for i in D['y']], 'clovek': D['person'], 'pohled': D['view'],
                   'vzdalenost': D['dist'], 'davka': D['batch']})
display(pd.crosstab(df.trida, df.clovek))
missing = [c for c in pf.CLASSES_DEFAULT if c not in CLASSES]
assert not missing, 'chybí data pro: %s' % missing
modes = pd.Series(D['mode']).value_counts()
print('způsob záběru při sběru:', dict(modes))
POSE_MODE = modes.index[0]
'''),
    md(r'''
## Rozdělení na trénink a test
- **Víc lidí:** `TEST_PERSON` = člověk, který jde jen do testu (nikdy do tréninku). Nech `None` = vezme se poslední podle abecedy.
- **Jeden člověk:** celé dávky (situace) jdou do testu, ne náhodné snímky (ty by byly skoro stejné jako trénink a výsledek by byl falešně dobrý).
'''),
    code(r'''
TEST_PERSON = None
EPOCHS = 60

persons = sorted(set(D['person']))
if len(persons) >= 2:
    tp = TEST_PERSON or persons[-1]
    va = (D['person'] == tp)
    tr = ~va
    print('test na člověku: %s (v tréninku nebyl) | trénink: %s' % (tp, [p for p in persons if p != tp]))
else:
    tr, va = pt.split_by_batch(D, every=4)
    print('POZOR: jen jeden člověk (%s), test je ze zbylých dávek, není nezávislý. Dosbírej druhého člověka.' % persons)
print('trénink %d vzorků, test %d vzorků' % (tr.sum(), va.sum()))
assert va.sum() > 0 and tr.sum() > 0
'''),
    code(r'''
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

Xtr, ytr, Xva, yva = D['X'][tr], D['y'][tr], D['X'][va], D['y'][va]
model, hist = pt.train(Xtr, ytr, CLASSES, epochs=EPOCHS, X_val=Xva, y_val=yva)
proba = pt.predict_proba(model, Xva)
pred = proba.argmax(1)
acc = float((pred == yva).mean())
print('\nPŘESNOST NA TESTU: %.3f' % acc)
print(classification_report(yva, pred, labels=range(len(CLASSES)), target_names=CLASSES, digits=3, zero_division=0))

fig, axs = plt.subplots(1, 3, figsize=(17, 4.5))
axs[0].plot(hist['loss']); axs[0].set_title('loss (trénink)')
axs[1].plot(hist['train_acc'], label='trénink'); axs[1].plot(hist['val_acc'], label='test'); axs[1].set_title('přesnost'); axs[1].legend()
cm = confusion_matrix(yva, pred, labels=range(len(CLASSES)))
axs[2].imshow(cm, cmap='Blues'); axs[2].set_title('matice záměn (test)')
axs[2].set_xticks(range(len(CLASSES))); axs[2].set_xticklabels(CLASSES, rotation=45, ha='right')
axs[2].set_yticks(range(len(CLASSES))); axs[2].set_yticklabels(CLASSES)
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        axs[2].text(j, i, cm[i, j], ha='center', va='center', color='white' if cm[i, j] > cm.max() / 2 else 'black')
plt.tight_layout(); plt.show()
'''),
    code(r'''
# kde se plete: přesnost podle gesta (do zprávy) + nejčastější záměny
dv = df[va].copy()
dv['ok'] = (pred == yva)
print('podle gesta:'); display(dv.groupby('trida').ok.agg(['mean', 'count']).round(3))
pairs = pd.Series([(CLASSES[a], CLASSES[b]) for a, b in zip(yva, pred) if a != b]).value_counts().head(8)
print('nejčastější záměny (je, model řekl):'); print(pairs.to_string() if len(pairs) else 'žádné chyby')
'''),
    code(r'''
# srovnání: Random Forest nad stejnými příznaky (bez augmentace) – základní varianta do zprávy
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=300, random_state=0).fit(Xtr, ytr)
print('Random Forest: %.3f   vs.   MLP s augmentací: %.3f' % (float((rf.predict(Xva) == yva).mean()), acc))
'''),
    code(r'''
# (volitelné) každý člověk jako test, ostatní v tréninku = nejpoctivější odhad pro nové lidi
if len(persons) >= 2:
    res = {}
    for p in persons:
        t = (D['person'] == p)
        if t.sum() == 0 or (~t).sum() == 0:
            continue
        m, _ = pt.train(D['X'][~t], D['y'][~t], CLASSES, epochs=EPOCHS, verbose=False)
        res[p] = pt.accuracy(m, D['X'][t], D['y'][t])
    print({k: round(v, 3) for k, v in res.items()}, '| průměr %.3f' % np.mean(list(res.values())))
else:
    print('jen jeden člověk, přeskočeno')
'''),
    md(r'''
## Finální model: trénink na všech datech
Až jsi s výsledkem výše spokojený, natrénuj model znovu na **všech** datech (víc lidí a míst = lepší model). Přesnost na testu už pak není nezávislá,
slouží jen jako kontrola. `TRAIN_ON_ALL = False` uloží model z předchozího kroku.
'''),
    code(r'''
TRAIN_ON_ALL = True
if TRAIN_ON_ALL:
    final, _ = pt.train(D['X'], D['y'], CLASSES, epochs=EPOCHS)
    note = 'dotrénováno na všech datech'
else:
    final, note = model, 'jen trénovací část'
print('uloží se model:', note)

state = final.state_dict()
try:
    torch.save(state, 'pose_gesture.pth', _use_new_zipfile_serialization=False)   # starší formát kvůli PyTorch 1.7 na JetBotu
except Exception:
    torch.save(state, 'pose_gesture.pth')
with open('pose_gesture.json', 'w', encoding='utf-8') as f:
    json.dump({'classes': CLASSES, 'features': pf.USED, 'nfeat': pf.NFEAT, 'hidden': 64, 'thr': pf.THR,
               'mode': str(POSE_MODE), 'test_accuracy': round(acc, 4), 'trained': note,
               'persons': persons, 'samples': int(len(D['y']))}, f, indent=1, ensure_ascii=False)
print(os.path.getsize('pose_gesture.pth') / 1e3, 'kB')
files.download('pose_gesture.pth')
files.download('pose_gesture.json')
'''),
]

# =====================================================================================================
# 07  ŽIVĚ: GESTA, ARM, SLEDOVÁNÍ (JetBot)
# =====================================================================================================
nb07 = [
    md(r'''
# 7) Živě: gesta ze vzdálenosti, ARM a sledování (běží na JetBotu)

Do této složky patří `pose_gesture.pth` a `pose_gesture.json` (z Colabu; na Macu `./push-model.sh` ve složce `pose/`).
Před spuštěním zavři ostatní notebooky s kamerou (*Kernel → Shut Down All Kernels*).

| Gesto | Co udělá |
|---|---|
| obě ruce nahoře, držet **2 s** | **zapne ARM** (pípnutí) / znovu 2 s = **vypne ARM** |
| jedna ruka nahoře, **držet ~1 s** | **sleduj mě** (drží tě uprostřed a na odstup). Můžeš se otočit zády |
| T-póza (obě ruce do stran) | **stůj** (konec sledování i otáčení, ARM zůstává) |
| ruka rovně do strany, **držet ~1 s** | **otočka 360°** tím směrem (strana podle obrazu robota) a docentrování na tebe |
| ruce dole | nic (při sledování jede dál) |

Po zapnutí/vypnutí ARM, po otočce i po T-póze musí být ruce ~1 s dole, než robot přijme další gesto.

**Jak se robot natáčí:** neumí točit pomalu a obraz je zpožděný, proto na místě dělá **krok → počká na ustálený obraz → změří znovu**.
Dokud jsi zhruba uprostřed (mezi svislými čarami v obraze), netočí se. Za jízdy zatáčí obloukem.

* **ARMED:** stojí, a když se dostaneš ke kraji, natočí se za tebou.
* **Sledování:** jede za tebou na nastavený odstup. Když tě ztratí, 1,5 s počká, pak krokuje tam, kam jsi zmizel, a po celém kole
  to vzdá. Pokud jsi zmizel těsně před ním (ramena vylezla nahoru ze záběru), netočí se.
* **Couvání** (jen při sledování, jde vypnout): když přijdeš blíž než na tři čtvrtiny nastaveného odstupu, pomalu couvá, dokud
  není skoro na odstupu, nejdéle 3 s v kuse. Když mu zblízka vyjedeš ze záběru, couvne ještě nejvýš 0,8 s rovně.
* **Otočka:** nejdřív rychle na čas, pak se po krocích dorovná na člověka, který dal gesto. Když ho nevidí, pomáhá si
  porovnáním obrazu se snímkem před otočkou.
* **Víc lidí:** poslouchá jen toho, kdo zapnul ARM (žlutý rámeček).

⚠️ **Robot nehlídá překážky a dozadu nevidí vůbec.** Za ním musí být volno (žádný okraj stolu!) a měj po ruce **STOP**.

## Poprvé
1. Zkontroluj záběr s **vypnutým** *POVOLIT GESTA*: postav se na místo, odkud budeš ovládat. Ve stavu musí být *ramena ✓ zápěstí ✓*.
   Když hlásí ramena u horního okraje, nakloň kameru nahoru nebo poodstup.
2. **Kalibrace motorů** (sekce dole): robota dej na podlahu, kolem něj volno, v místnosti světlo a v záběru nějaké detaily (ne holá zeď).
   Zaškrtni *POVOLIT GESTA* a stiskni *kalibrovat kroky*. Trvá asi půl minuty.
3. Zkušebními otočkami (ARM zapnutý) nastav *čas otočky* vlevo a vpravo zhruba na celé kolo; zbytek dorovná docentrování.
4. Stiskni **Uložit konfiguraci**. Po příštím spuštění se načte sama.

Po jiné podlaze nebo hodně jiné baterii kalibraci zopakuj.
Pípání jde do prohlížeče (Safari povolí zvuk až po prvním kliknutí na stránce).
'''),
    code(r'''
import os, sys, time, json, threading, io, wave, math, socket, atexit
import numpy as np, cv2, torch
import torch.nn.functional as F
import ipywidgets.widgets as widgets
from IPython.display import display, Audio

if 'state' in globals():                      # buňky se spouští znovu: nejdřív ukončit stará vlákna
    state['run'] = False
    time.sleep(0.5)

sys.path.insert(0, os.getcwd())
sys.path.insert(0, '/workspace/jetbot/notebooks/gestures')
from pose_engine import PoseEngine, fit_square, draw
import pose_features as pf
import pose_config
from pose_control import GestureController, DISARMED, ARMED, FOLLOW
from pose_drive import MotorDriver, StepModel, ScaleEstimator, Pilot, Calibration, observation, near_top
from pose_odom import YawMeter
from pose_track import PersonTracker
from gesture_cam import GestureCamera, Corrector

DRY_RUN = False          # True = motory se nehýbou, jen se zkouší logika
MODEL_DIR = '.'
CAM_SETTINGS = '/workspace/jetbot/notebooks/gestures/camera_settings.json'   # stejná korekce jako u sběru dat (jen se čte)
CFG_FILE = 'pose_config.json'

meta = json.load(open(os.path.join(MODEL_DIR, 'pose_gesture.json'), encoding='utf-8'))
CLASSES = meta['classes']
POSE_MODE = meta.get('mode', 'letterbox')          # stejný způsob záběru jako při sběru dat
model = pf.make_model(len(CLASSES), hidden=meta.get('hidden', 64))
model.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'pose_gesture.pth'), map_location='cpu'))
model.eval()
assert list(CLASSES) == list(pf.CLASSES_DEFAULT), 'třídy modelu neodpovídají pose_features.CLASSES_DEFAULT'

had_config = os.path.exists(CFG_FILE)
cfg, saved_steps, cfg_message = pose_config.load(CFG_FILE)
if not had_config:                                 # barvu rohů převzít ze staršího souboru
    try:
        cfg['full_corner'] = float(json.load(open('pose_view.json', encoding='utf-8'))['full_corner'])
    except Exception:
        pass
print('model: test na novém člověku', meta.get('test_accuracy'), '|', cfg_message)
'''),
    code(r'''
camera = GestureCamera.instance(settings_file=CAM_SETTINGS, preview=False)
camera.ui_enabled = False
camera.square_enabled = False             # čtverec 224x224 pro gesta rukou se nepočítá (šetří CPU)
atexit.register(lambda: camera.stop() if camera.running else None)    # uvolní kameru i při restartu kernelu
pose = PoseEngine()


class DummyRobot(object):
    def set_motors(self, l, r):
        pass

    def stop(self):
        pass


if DRY_RUN:
    robot = DummyRobot()
else:
    from jetbot import Robot
    robot = Robot()
atexit.register(robot.stop)

view = {}                                  # narovnání záběru pro kostru + vše, co na něm závisí


def build_view():
    """Široký záběr pro kostru má vlastní kopii nastavení kamery: camera_settings.json (gesta rukou) se nemění."""
    c = dict(camera.cfg, full_corner=cfg['full_corner'])
    if c.get('undistort', True):
        c['out_fov'] = cfg['view_fov']
        fov = cfg['view_fov']
    else:
        fov = float(c.get('in_fov', 120.0))
    f_px = 320.0 / math.tan(math.radians(min(max(fov, 30.0), 160.0) / 2.0))
    view.update(corr=Corrector(c), f_px=f_px, meter=YawMeter(f_px))
    if 'pilot' in globals():
        pilot.f_px, pilot.yaw_meter = f_px, view['meter']


build_view()
motors = MotorDriver(robot)
steps = StepModel(saved_steps)
tracker = PersonTracker(frame_w=640)
scales = ScaleEstimator(thr=pf.THR)
pilot = Pilot(motors, steps, cfg, view['f_px'], tracker=tracker, yaw_meter=view['meter'])
ctrl = GestureController(thresh=cfg['thresh'])
state = {'run': True, 'calib': None, 'ui': None, 'fps': 0.0, 'kbs': 0.0, 'bytes': 0, 'sticky': ('', 0.0), 'calib_msg': ''}

# ---- pípání v prohlížeči na Macu ----
C5, E5, G5, C6, A4 = 523.25, 659.25, 783.99, 1046.5, 440.0
SOUNDS = {'armed': [(C5, .09), (E5, .09), (G5, .2)],               # ARM zapnut: stoupavý akord
          'disarmed': [(G5, .09), (E5, .09), (C5, .2)],            # ARM vypnut: klesavý akord
          'follow': [(E5, .07), (C6, .16)],                        # začínám sledovat
          'stand': [(A4, .16)],                                    # stůj
          'spin': [(G5, .07), (0, .04), (G5, .07)],                # začínám otočku
          'spin_done': [(C5, .16)],                                # otočka hotová
          'lost': [(A4, .09), (0, .06), (A4, .09), (0, .06), (A4, .09)]}   # ztratil jsem člověka


def tone_wav(seq, rate=16000, vol=0.3):
    parts = []
    for f, d in seq:
        t = np.arange(int(rate * d)) / float(rate)
        if f > 0:
            w = np.sin(2 * np.pi * f * t) + 0.25 * np.sin(4 * np.pi * f * t)      # lehká zvonková barva
            w = w * np.minimum(1.0, t / 0.012) * np.exp(-t * (2.5 / d)) * vol      # měkký náběh a dozvuk, žádné klikání
        else:
            w = np.zeros_like(t)
        parts.append(w)
    pcm = (np.concatenate(parts) * 32767).astype('<i2').tobytes()
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(rate); wf.writeframes(pcm)
    return buf.getvalue()


WAV = {k: tone_wav(v) for k, v in SOUNDS.items()}
snd = widgets.Output(layout=widgets.Layout(height='0px'))


def beep(name):
    if cfg['beep'] and name in WAV:
        snd.clear_output()
        snd.append_display_data(Audio(data=WAV[name], autoplay=True))
'''),
    code(r'''
# ---------------------------------------------------------------- panel
STYLE = {'description_width': '230px'}
WIDE = widgets.Layout(width='560px')


def on_setting(key, value):
    cfg[key] = value
    if key in ('view_fov', 'full_corner'):
        build_view()
    if key == 'hd':
        view_img.width, view_img.height = (640, 360) if value else (427, 240)


def slider(key, label, step, fmt='.2f'):
    _, lo, hi = pose_config.SPEC[key]
    w = widgets.FloatSlider(value=cfg[key], min=lo, max=hi, step=step, description=label, readout_format=fmt,
                            style=STYLE, layout=WIDE, continuous_update=False)
    w.observe(lambda ch: on_setting(key, ch['new']), names='value')
    return w


def check(key, label):
    w = widgets.Checkbox(value=cfg[key], description=label, indent=False, layout=WIDE)
    w.observe(lambda ch: on_setting(key, ch['new']), names='value')
    return w


view_img = widgets.Image(format='jpeg', width=640 if cfg['hd'] else 427, height=360 if cfg['hd'] else 240)
html = widgets.HTML()
hold = widgets.FloatProgress(value=0, min=0, max=1, description='držení', bar_style='info', layout=widgets.Layout(width='320px'))
enable = widgets.Checkbox(value=False, description='POVOLIT GESTA (hlavní vypínač motorů)', indent=False,
                          layout=widgets.Layout(width='320px'))
b_stop = widgets.Button(description='STOP', button_style='danger', layout=widgets.Layout(width='140px', height='48px'))
b_save = widgets.Button(description='Uložit konfiguraci', button_style='success', layout=widgets.Layout(width='200px'))
save_msg = widgets.HTML('<small>%s</small>' % cfg_message)

b_calib = widgets.Button(description='kalibrovat kroky', button_style='info', layout=widgets.Layout(width='180px'))
b_calib_stop = widgets.Button(description='zrušit kalibraci', layout=widgets.Layout(width='160px'))
b_spin_l = widgets.Button(description='zkušební otočka ↺ vlevo', layout=widgets.Layout(width='220px'))
b_spin_r = widgets.Button(description='zkušební otočka ↻ vpravo', layout=widgets.Layout(width='220px'))
calib_html = widgets.HTML()
b_beep = widgets.Button(description='test pípnutí')


def calib_summary():
    def row(d, name):
        return '%s: %s' % (name, ', '.join('%.2f s → %.0f°' % (t, a) for t, a in steps.table[d]))
    if cfg['calib_power'] <= 0:
        head = '<b style="color:#c60">Zatím nekalibrováno, kroky jsou jen odhad.</b>'
    elif abs(cfg['calib_power'] - cfg['turn_power']) > 0.005:
        head = '<b style="color:#c60">Kalibrace platí pro výkon %.2f, teď je %.2f: zkalibruj znovu.</b>' % (cfg['calib_power'], cfg['turn_power'])
    else:
        head = 'Kalibrováno při výkonu %.2f.' % cfg['calib_power']
    return '<small>%s<br>%s<br>%s</small>' % (head, row('left', 'vlevo'), row('right', 'vpravo'))


def sec(title, children):
    acc = widgets.Accordion(children=[widgets.VBox(children)])
    acc.set_title(0, title)
    acc.selected_index = None                      # sbalené
    return acc


panel_calib = sec('Kalibrace motorů a otočky', [
    widgets.HBox([b_calib, b_calib_stop]), calib_html,
    slider('turn_power', 'výkon kroku natáčení', 0.01),
    slider('settle_s', 'pauza po kroku na ustálení [s]', 0.05),
    widgets.HBox([b_spin_l, b_spin_r]),
    slider('spin_s_left', 'čas celé otočky vlevo [s]', 0.05),
    slider('spin_s_right', 'čas celé otočky vpravo [s]', 0.05),
    slider('spin_fast', 'rychlá část otočky (zbytek docentrovat)', 0.05),
    slider('spin_power', 'výkon rychlé části otočky', 0.01),
    slider('min_power', 'min. výkon, při kterém se kola točí', 0.01)])
panel_drive = sec('Sledování, hledání a gesta', [
    check('armed_center', 'v ARMED se natáčet za člověkem'),
    slider('dead_deg', '„uprostřed“ = do tolika stupňů', 1.0, '.0f'),
    slider('drive_turn_deg', 'za jízdy zastavit a natočit nad [°]', 1.0, '.0f'),
    slider('steer', 'síla zatáčení za jízdy', 0.05),
    slider('back_speed', 'rychlost couvání', 0.01),
    slider('search_step_deg', 'krok hledání [°]', 1.0, '.0f'),
    slider('torso_cm', 'délka trupu člověka [cm]', 1.0, '.0f'),
    slider('thresh', 'práh jistoty gesta', 0.01),
    check('multi', 'víc lidí v záběru (poslouchá jen toho, kdo zapnul ARM)')])
panel_view = sec('Obraz a zvuk', [
    check('show', 'posílat obraz do prohlížeče'),
    check('hd', 'kvalitní náhled 640×360 (na hotspotu vypni)'),
    slider('ui_fps', 'obraz [fps]', 1.0, '.0f'),
    slider('view_fov', 'šířka záběru pro kostru [°]', 1.0, '.0f'),
    slider('full_corner', 'rohy (fialová vs. zelená)', 0.05),
    widgets.HBox([check('beep', 'pípání'), b_beep])])


def on_enable(ch):
    motors.set_enabled(ch['new'])


def hard_stop(_=None):
    enable.value = False
    motors.set_enabled(False)


def on_save(_):
    try:
        pose_config.save(CFG_FILE, cfg, steps.dump() if cfg['calib_power'] > 0 else None)
        save_msg.value = '<small><b style="color:#080">Uloženo %s</b> (%s)</small>' % (time.strftime('%H:%M:%S'), CFG_FILE)
    except Exception as e:
        save_msg.value = '<small><b style="color:red">Uložení selhalo: %s</b></small>' % e


def on_calib(_):
    if not enable.value:
        state['calib_msg'] = 'Kalibrace: robota dej na podlahu a nejdřív zaškrtni POVOLIT GESTA.'
    elif state['calib'] is None:
        pilot.reset()
        state['calib'] = Calibration(motors, view['meter'], cfg)


def on_calib_stop(_):
    c = state['calib']
    if c is not None:
        c.abort()
        state['calib_msg'], state['calib'] = c.message, None


def test_spin(direction):
    if not enable.value or not ctrl.start_spin(direction, time.time()):
        state['sticky'] = ('Zkušební otočka: zaškrtni POVOLIT GESTA, zapni ARM a počkej, až skončí předchozí.', time.time() + 5.0)


enable.observe(on_enable, names='value')
b_stop.on_click(hard_stop)
b_save.on_click(on_save)
b_calib.on_click(on_calib)
b_calib_stop.on_click(on_calib_stop)
b_spin_l.on_click(lambda _: test_spin('left'))
b_spin_r.on_click(lambda _: test_spin('right'))
b_beep.on_click(lambda _: beep('armed'))
'''),
    code(r'''
# ---------------------------------------------------------------- smyčky
L, R = pf.IDX['left_shoulder'], pf.IDX['right_shoulder']
NOBODY = np.zeros((18, 3), np.float32)
COLORS = {DISARMED: '#888', ARMED: '#d90', FOLLOW: '#0a0'}


def classify(kps):
    f = pf.features(kps)
    if f is None:
        return None, 0.0, 0.0
    with torch.no_grad():
        p = F.softmax(model(torch.from_numpy(f)[None]), dim=1)[0].numpy()
    i = int(p.argmax())
    return CLASSES[i], float(p[i]), pf.body_scale(kps)


def find_people(full):
    if cfg['multi']:
        return pose.persons(full, POSE_MODE)
    img, tf = fit_square(full, POSE_MODE)
    kp = pose.decode(pose.infer(img), tf)
    return [kp] if pose.has_shoulders(kp) else []


def loop():
    last, n, t0 = None, 0, time.time()
    while state['run']:
        try:
            raw = camera.raw
            if raw is None or raw is last:
                time.sleep(0.002)
                continue
            last = raw
            frame_t = time.time()
            full = view['corr'].full(raw)
            people = find_people(full)
            motors.beat()
            now = time.time()
            cands, pks = [], []
            for pk in people:                                   # každého člověka zvlášť: gesto, poloha, velikost
                lab_i, conf_i, scale_i = classify(pk)
                if lab_i is None:
                    continue
                cands.append({'cx': float(pk[L, 0] + pk[R, 0]) / 2.0, 'scale': scale_i, 'label': lab_i, 'conf': conf_i})
                pks.append(pk)

            calib = state['calib']
            idx = None
            # snímek z doby, kdy se robot sám točil (nebo těsně po tom), se na člověka nepoužije
            if calib is None and pilot.settled({'frame_t': frame_t}):
                if cfg['multi']:
                    new_target = tracker.target is None
                    tracker.thresh = cfg['thresh']
                    idx = tracker.choose(cands, now, ctrl.state != DISARMED, hold=pilot.maneuvering)
                    if new_target and idx is not None:
                        scales.reset()
                elif cands:
                    idx = 0
            if idx is None:
                kps, label, conf, cx, scale, top = (people[0] if people else NOBODY), None, 0.0, None, 0.0, False
            else:
                kps, label, conf, cx = pks[idx], cands[idx]['label'], cands[idx]['conf'], cands[idx]['cx']
                scale, top = scales.update(kps, now), near_top(kps, full.shape[0])

            ctrl.enabled = enable.value and calib is None
            ctrl.thresh = cfg['thresh']
            side = None if cx is None else (cx - full.shape[1] / 2.0) / (full.shape[1] / 2.0)
            out = ctrl.update(label, conf, label is not None, now, side)

            if calib is not None:
                calib.update(full, frame_t)
                note, state['calib_msg'] = calib.message, calib.message
                if calib.done:
                    if calib.table:
                        steps.load(calib.table)
                        cfg['calib_power'] = cfg['turn_power']
                    state['calib'] = None
                    state['sticky'] = (calib.message, now + 15.0)
            else:
                obs = observation(label is not None, cx, scale, top, label, frame_t, full)
                info = pilot.update(out, obs)
                note, event = info['note'], info['event']
                if event in ('spin_finished', 'spin_failed'):
                    ctrl.finish_spin(now)
                    state['sticky'] = (note, now + 5.0)
                    if event == 'spin_failed':
                        beep('lost')
                elif event == 'search_exhausted' and ctrl.abort_follow(now):
                    state['sticky'] = (note, now + 5.0)
                    beep('lost')

            for e in out['events']:
                beep(e)
            n += 1
            if now - t0 >= 1.0:
                state['fps'] = n / (now - t0)
                n, t0 = 0, now
            # vykreslování a posílání do prohlížeče dělá jiné vlákno (ui_loop), ať nezdržuje řízení
            state['ui'] = {'full': full, 'kps': kps, 'others': [p for p in people if p is not kps], 'n': len(people),
                           'target': label is not None, 'label': label, 'conf': conf, 'scale': scale, 'top': top,
                           'out': out, 'note': note}
        except Exception as e:                          # při jakékoliv chybě stát
            motors.stop()
            html.value = '<b style="color:red">CHYBA: %s</b>' % e
            time.sleep(0.3)


def seen_text(kps):
    def ok(*names):
        return all(kps[pf.IDX[n], 2] >= pf.THR for n in names)
    parts = [('ramena', ok('left_shoulder', 'right_shoulder')),
             ('zápěstí', ok('left_wrist') or ok('right_wrist')),
             ('boky', ok('left_hip', 'right_hip'))]
    return ' '.join('%s %s' % (n, '✓' if v else '✗') for n, v in parts)


def render(u):
    img = u['full']
    for o in u['others']:
        img = draw(img, o, pf.THR)                       # ostatní lidé: kostra bez rámečku
    img = draw(img, u['kps'], pf.THR)
    h_, w_ = img.shape[:2]
    dx = int(view['f_px'] * math.tan(math.radians(cfg['dead_deg'])))
    for x in (w_ // 2 - dx, w_ // 2 + dx):               # mezi čarami = uprostřed, robot se netočí
        cv2.line(img, (x, h_ - 40), (x, h_ - 1), (255, 200, 0), 2)
    pts = u['kps'][u['kps'][:, 2] >= pf.THR]
    if u['target'] and len(pts) > 1:                     # žlutý rámeček = cíl, kterého robot poslouchá a sleduje
        cv2.rectangle(img, (int(pts[:, 0].min()) - 8, int(pts[:, 1].min()) - 8),
                      (int(pts[:, 0].max()) + 8, int(pts[:, 1].max()) + 8), (0, 220, 255), 2)
    txt = '%s | %s | %s' % (u['out']['state'], u['label'] or '-', u['out']['action'])
    cv2.putText(img, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
    cv2.putText(img, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 1)
    return img


def ui_loop():
    last, t_b, ui_t = None, time.time(), 0.0
    while state['run']:
        try:
            u = state.get('ui')
            now = time.time()
            period = 1.0 / cfg['ui_fps'] if cfg['show'] else 0.5
            if u is None or u is last or now - ui_t < period:
                time.sleep(0.01)
                continue
            last, ui_t = u, now
            if cfg['show']:                              # kreslení a JPEG jen když se obraz opravdu posílá
                img = render(u)
                ok, buf = cv2.imencode('.jpg', img if cfg['hd'] else cv2.resize(img, (427, 240)),
                                       [int(cv2.IMWRITE_JPEG_QUALITY), 80 if cfg['hd'] else 55])
                if ok:
                    view_img.value = buf.tobytes()
                    state['bytes'] += len(buf)
            if now - t_b >= 1.0:
                state['kbs'], state['bytes'], t_b = state['bytes'] / 1000.0 / (now - t_b), 0, now
            hold.value = u['out']['progress']
            sticky, until = state['sticky']
            note = sticky if now < until else u['note']
            warn = 'RAMENA U HORNÍHO OKRAJE: poodstup, nebo nakloň kameru nahoru' if u['top'] else ''
            if state['calib'] is None and calib_html.value != calib_summary() + state['calib_msg']:
                calib_html.value = calib_summary() + state['calib_msg']
            elif state['calib'] is not None:
                calib_html.value = '<b>%s</b>' % state['calib_msg']
            html.value = ('<h2 style="color:%s">%s</h2>gesto: <b>%s</b> (%.0f %%)<br>'
                          '<b style="color:#06c">%s</b><br><b style="color:#b00">%s</b><br>'
                          'vidím: %s<br><small>lidí %d%s<br>kostra %.0f fps &nbsp; odstup %s (cíl %.1f m)<br>'
                          'motory %s &nbsp; obraz %.0f kB/s</small>'
                          % (COLORS[u['out']['state']], u['out']['state'], u['label'] or 'nevidím cíl', 100 * u['conf'],
                             note, warn, seen_text(u['kps']), u['n'],
                             '' if (pose.paf_cfg or not cfg['multi']) else ' (víc lidí čeká na kalibraci: stůj pár s sám)',
                             state['fps'], ('~%.1f m' % pilot.distance_m(u['scale'])) if u['target'] else '–',
                             cfg['dist_m'], motors.cmd, state['kbs']))
        except Exception as e:
            html.value = '<b style="color:red">CHYBA zobrazení: %s</b>' % e
            time.sleep(0.5)


def motor_loop():
    while state['run']:                       # konec impulzů a watchdog: bez snímku > 0,6 s motory stojí
        try:
            motors.tick()
        except Exception as e:                # toto vlákno nesmí spadnout: bez něj by impulz neskončil
            html.value = '<b style="color:red">CHYBA motorů: %s</b>' % e
            time.sleep(0.05)
        time.sleep(0.005)
    motors.set_enabled(False)


motors.set_enabled(enable.value)
calib_html.value = calib_summary()
display(widgets.HBox([view_img, widgets.VBox([html, hold])]))
display(widgets.HBox([enable, b_stop]),
        slider('dist_m', 'odstup od člověka [m]', 0.1, '.1f'),
        slider('speed', 'rychlost sledování', 0.01),
        check('reverse', 'couvat, když jsem moc blízko (dozadu robot nevidí!)'),
        widgets.HBox([b_save, save_msg]),
        panel_calib, panel_drive, panel_view, snd)
for fn in (motor_loop, loop, ui_loop):
    threading.Thread(target=fn, daemon=True).start()
print('běží. ARM je vypnutý a motory zamčené, dokud nezaškrtneš POVOLIT GESTA.')
'''),
    md(r'''
## Zastavení (spusť, až skončíš)
'''),
    code(r'''
state['run'] = False
time.sleep(0.3)
motors.set_enabled(False)
robot.stop()
camera.stop()
'''),
]

if __name__ == '__main__':
    save('1_sber_dat.ipynb', nb05)
    save('2_trenink_colab.ipynb', nb06)
    save('3_zive_gesta.ipynb', nb07)
