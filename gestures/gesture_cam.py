"""Kamera JetBota pro rozpoznávání gest (v2: rychlejší, lehčí na síť, ostřejší).

- Korekce převzatá z notebooku s Xbox/GTA ovládáním: narovnání rybího oka, vyvážení barev R/G/B,
  potlačení fialových rohů. Navíc čtvercový výřez 224x224 (to vidí model) a lehké doostření.
- Sběr dat (notebook 01) i živé rozpoznávání (notebook 03) používají stejný modul a soubor
  camera_settings.json, takže model při použití vidí totéž, co při sběru dat.
- Do prohlížeče se posílá jen zmenšený JPEG několikrát za sekundu (ui_fps), ne každý snímek:
  kamera i rozpoznávání jedou naplno, ale síť (hotspot) se nezahltí.
- Živé měření ostrosti (sharpness) pomáhá ručně naostřit objektiv.

Kompatibilní s Pythonem 3.6 (JetBot).
"""
import json
import math
import os
import threading
import time

import cv2
import numpy as np
import traitlets

CAP_W, CAP_H = 1280, 720      # režim senzoru IMX219 (16:9)
CAM_W, CAM_H = 640, 360       # velikost zpracování (škáluje HW)
CAM_FPS = 30
OUT_SIZE = 224                # co vidí model (čtverec)
PREVIEW_W, PREVIEW_H = 427, 240
SETTINGS_FILE = 'camera_settings.json'

DEFAULTS = {
    # --- geometrie a barvy (ladí se živě v panelu) ---
    'undistort': True,
    'in_fov': 120.0,          # odhad vodorovného zorného úhlu objektivu
    'out_fov': 100.0,         # zorný úhel narovnaného obrazu
    'r': 1.0, 'g': 1.0, 'b': 1.0,
    'corner': 0.0,            # potlačení fialové v rozích
    'crop_dx': 0,             # posun čtvercového výřezu doleva/doprava [px v obraze 640x360]
    'sharpen': 0.5,           # doostření výsledného čtverce (0 = vypnuto)
    # --- ISP kamery (platí po novém spuštění kamery, tj. restart kernelu) ---
    'wbmode': 1,              # 1 auto, 3 zářivka, 5 denní světlo
    'saturation': 1.0,
    'max_exposure_ms': 33.0,  # strop expozice: v šeru jinak klesá fps a obraz se rozmazává pohybem
    'tnr_mode': 0,            # 0 = časové odšumění vypnuto (jinak za pohybem ruky "duchy")
    'ee_mode': 1,             # ostření hran v ISP: 0 vypnuto, 1 rychlé, 2 kvalitní
    'ee_strength': 0.5,       # -1 = auto, jinak 0..1
}


def load_settings(path=SETTINGS_FILE):
    cfg = dict(DEFAULTS)
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            cfg.update(json.load(f))
    return cfg


def save_settings(cfg, path=SETTINGS_FILE):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=1, sort_keys=True)


def build_pipeline(cfg):
    props = ''
    if int(cfg.get('wbmode', 1)) != 1:
        props += ' wbmode=%d' % int(cfg['wbmode'])
    if abs(float(cfg.get('saturation', 1.0)) - 1.0) > 1e-6:
        props += ' saturation=%.2f' % float(cfg['saturation'])
    max_exp = float(cfg.get('max_exposure_ms', 0))
    if max_exp > 0:
        props += ' exposuretimerange="13000 %d"' % int(max_exp * 1e6)
    props += ' tnr-mode=%d' % int(cfg.get('tnr_mode', 1))
    props += ' ee-mode=%d ee-strength=%.2f' % (int(cfg.get('ee_mode', 1)), float(cfg.get('ee_strength', -1)))
    return (
        'nvarguscamerasrc%s ! '
        'video/x-raw(memory:NVMM), width=(int)%d, height=(int)%d, format=(string)NV12, framerate=(fraction)%d/1 ! '
        'nvvidconv ! '
        'video/x-raw, width=(int)%d, height=(int)%d, format=(string)BGRx ! '
        'videoconvert ! video/x-raw, format=(string)BGR ! '
        'appsink drop=true max-buffers=1 sync=false'
    ) % (props, CAP_W, CAP_H, CAM_FPS, CAM_W, CAM_H)


def float_maps(w, h, in_fov_deg, out_fov_deg):
    # fisheye (ekvidistantní model r = f*theta) -> rovný obraz (r = f*tan(theta))
    in_fov = min(max(in_fov_deg, 60.0), 220.0)
    out_fov = min(max(out_fov_deg, 20.0), 170.0)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    f_in = (w / 2.0) / math.radians(in_fov / 2.0)
    f_out = (w / 2.0) / math.tan(math.radians(out_fov / 2.0))
    u, v = np.meshgrid(np.arange(w, dtype=np.float32) - cx, np.arange(h, dtype=np.float32) - cy)
    r = np.sqrt(u * u + v * v)
    theta = np.arctan2(r, f_out)
    scale = np.where(r > 1e-6, f_in * theta / np.maximum(r, 1e-6), f_in / f_out)
    return (cx + u * scale).astype(np.float32), (cy + v * scale).astype(np.float32)


def build_lut(r, g, b):
    x = np.arange(256, dtype=np.float32)
    lut = np.empty((256, 1, 3), dtype=np.uint8)
    for channel, gain in ((0, b), (1, g), (2, r)):      # OpenCV: B, G, R
        lut[:, 0, channel] = np.clip(x * gain + 0.5, 0, 255).astype(np.uint8)
    return lut


def build_shade(x0, size, k):
    """Útlum R a B ke krajům obrazu; počítá se přímo pro čtvercový výřez a zmenšuje na 224x224."""
    if k <= 0.0:
        return None
    cx, cy = (CAM_W - 1) / 2.0, (CAM_H - 1) / 2.0
    u, v = np.meshgrid(np.arange(x0, x0 + size, dtype=np.float32) - cx, np.arange(size, dtype=np.float32) - cy)
    rn2 = (u * u + v * v) / (cx * cx + cy * cy)
    mag = (1.0 / (1.0 + k * rn2)).astype(np.float32)
    mag = cv2.resize(mag, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA)
    shade = np.ones((OUT_SIZE, OUT_SIZE, 3), dtype=np.float32)
    shade[:, :, 0] = mag
    shade[:, :, 2] = mag
    return shade


def build_full_shade(k):
    """Stejný útlum R a B ke krajům jako build_shade, ale pro celý záběr 640x360 (kostra a náhled).
    Je to tentýž vzorec (pole 1/(1+k*r^2) přes celý obraz), takže čtvercový výřez i široký záběr si odpovídají."""
    if k <= 0.0:
        return None
    cx, cy = (CAM_W - 1) / 2.0, (CAM_H - 1) / 2.0
    u, v = np.meshgrid(np.arange(CAM_W, dtype=np.float32) - cx, np.arange(CAM_H, dtype=np.float32) - cy)
    mag = (1.0 / (1.0 + k * (u * u + v * v) / (cx * cx + cy * cy))).astype(np.float32)
    shade = np.ones((CAM_H, CAM_W, 3), dtype=np.float32)
    shade[:, :, 0] = mag
    shade[:, :, 2] = mag
    return shade


class Corrector(object):
    """Čistá korekce snímku (bez kamery); jde testovat i na uloženém snímku."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._full_maps = None
        self._full_shade = None
        self.crop_maps = None
        self.lut = None
        self.shade = None
        self.rebuild_geometry()
        self.rebuild_color()

    # ---- příprava tabulek (vždy se vyměňují vcelku, běžící vlákno nikdy nevidí půlku) ----
    def crop_x0(self):
        x0 = (CAM_W - CAM_H) // 2 + int(self.cfg.get('crop_dx', 0))
        return max(0, min(CAM_W - CAM_H, x0))

    def rebuild_geometry(self):
        c = self.cfg
        self._full_maps = None                      # velké mapy pro náhled se počítají až když jsou potřeba
        if c['undistort']:
            mx, my = float_maps(CAM_W, CAM_H, c['in_fov'], c['out_fov'])
            self._float = (mx, my)
        else:
            self._float = None
        self.rebuild_crop()

    def rebuild_crop(self):
        x0 = self.crop_x0()
        if self._float is not None:
            mx, my = self._float
            self.crop_maps = cv2.convertMaps(np.ascontiguousarray(mx[:, x0:x0 + CAM_H]),
                                             np.ascontiguousarray(my[:, x0:x0 + CAM_H]), cv2.CV_16SC2)
        else:
            self.crop_maps = None
        self.shade = build_shade(x0, CAM_H, self.cfg['corner'])

    def rebuild_color(self):
        c = self.cfg
        self.lut = build_lut(c['r'], c['g'], c['b'])
        self.shade = build_shade(self.crop_x0(), CAM_H, c['corner'])
        self._full_shade = build_full_shade(float(c.get('full_corner', 0.0)))   # samostatná síla pro široký záběr (kostra, náhled)

    def _full_maps_lazy(self):
        if self._full_maps is None and self._float is not None:
            self._full_maps = cv2.convertMaps(self._float[0], self._float[1], cv2.CV_16SC2)
        return self._full_maps

    def set_full_corner(self, k):
        """Síla útlumu fialových/zelených rohů na ŠIROKÉM záběru (kostra, náhled). Čtverec pro ruce se nemění.
        Víc = méně fialové, ale při přehnání zezelená. Dá se měnit za běhu."""
        self.cfg['full_corner'] = float(k)
        self._full_shade = build_full_shade(float(k))

    # ---- výstupy ----
    def square_raw(self, frame):
        """Narovnaný čtvercový výřez zmenšený na 224x224, ještě bez barev a doostření (měří se na něm ostrost)."""
        if frame.shape[1] != CAM_W or frame.shape[0] != CAM_H:
            frame = cv2.resize(frame, (CAM_W, CAM_H))
        maps = self.crop_maps
        if maps is not None:
            sq = cv2.remap(frame, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            x0 = self.crop_x0()
            sq = frame[:, x0:x0 + CAM_H]
        return cv2.resize(sq, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA)

    def finish(self, sq):
        """Barvy, útlum fialových rohů a doostření: to vidí model."""
        out = cv2.LUT(sq, self.lut)
        shade = self.shade
        if shade is not None:
            out = cv2.multiply(out, shade, dtype=cv2.CV_8U)
        s = float(self.cfg.get('sharpen', 0.0))
        if s > 0.0:
            blur = cv2.GaussianBlur(out, (0, 0), 1.0)
            out = cv2.addWeighted(out, 1.0 + s, blur, -s, 0)
        return np.ascontiguousarray(out)

    def square(self, frame):
        return self.finish(self.square_raw(frame))

    def full(self, frame, apply_color=True):
        """Celý korigovaný záběr 640x360 (jen pro náhled a ladění)."""
        if frame.shape[1] != CAM_W or frame.shape[0] != CAM_H:
            frame = cv2.resize(frame, (CAM_W, CAM_H))
        out = frame
        maps = self._full_maps_lazy()
        if maps is not None:
            out = cv2.remap(out, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if apply_color:
            out = cv2.LUT(out, self.lut)
            shade = self._full_shade
            if shade is not None:                   # útlum fialových rohů i na širokém záběru (dřív jen na čtverci pro ruce)
                out = cv2.multiply(out, shade, dtype=cv2.CV_8U)
        return out

    def with_frame(self, full):
        """Náhled se zeleným rámečkem toho, co vidí model."""
        out = full.copy()
        x0 = self.crop_x0()
        cv2.rectangle(out, (x0, 0), (x0 + CAM_H - 1, CAM_H - 1), (0, 255, 0), 2)
        return out

    def auto_white_balance(self, frame):
        view = self.full(frame, apply_color=False)
        h, w = view.shape[:2]
        roi = view[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
        mean_b, mean_g, mean_r = [float(c) for c in cv2.mean(roi)[:3]]
        gain_r = min(max(mean_g / max(mean_r, 1.0), 0.5), 1.5)
        gain_b = min(max(mean_g / max(mean_b, 1.0), 0.5), 1.5)
        return gain_r, gain_b


def sharpness_of(sq):
    """Ostrost: rozptyl Laplaciánu ve středu čtverce (vyšší = ostřejší). Jen pro porovnání při ostření."""
    c = OUT_SIZE // 4
    g = cv2.cvtColor(sq[c:-c, c:-c], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


class GestureCamera(traitlets.HasTraits):
    """Drop-in náhrada za jetbot.Camera.

    value       korigovaný čtverec 224x224 BGR, každý snímek (pro rozpoznávání)
    ui_value    stejný čtverec jako JPEG (bytes), jen ui_fps krát za sekundu (pro widget Image)
    ui_preview  celý záběr se zeleným rámečkem jako JPEG, jen když preview_enabled
    stats       HTML s fps, ostrostí a dobou zpracování
    """

    value = traitlets.Any()
    ui_value = traitlets.Any()
    ui_preview = traitlets.Any()
    stats = traitlets.Unicode()
    _instance = None

    @classmethod
    def instance(cls, **kwargs):
        if cls._instance is None or not cls._instance.running:
            cls._instance = cls(**kwargs)
        return cls._instance

    def __init__(self, settings_file=SETTINGS_FILE, ui_fps=6, ui_quality=60, preview=True):
        super(GestureCamera, self).__init__()
        self.settings_file = settings_file
        self.cfg = load_settings(settings_file)
        self.corr = Corrector(self.cfg)
        self.ui_fps = float(ui_fps)
        self.ui_quality = int(ui_quality)
        self.ui_enabled = True
        self.square_enabled = True             # False = nepočítat čtverec 224x224 pro gesta rukou (kostra ho nepotřebuje, šetří CPU)
        self.preview_enabled = bool(preview)
        self.raw = None
        self.fps = 0.0
        self.sharpness = 0.0
        self.proc_ms = 0.0
        self.running = False
        self.cap = cv2.VideoCapture(build_pipeline(self.cfg), cv2.CAP_GSTREAMER)
        if not self.cap.isOpened():
            raise RuntimeError('Kameru se nepodařilo otevřít. Používá ji jiný notebook? '
                               '(Kernel -> Shut Down Kernel v druhém notebooku a zkus znovu.)')
        self.running = True
        self._thread = threading.Thread(target=self._loop)
        self._thread.daemon = True
        self._thread.start()
        deadline = time.time() + 8.0           # kamera může jít otevřít, ale nedodat žádný snímek (obsazená)
        while self.raw is None and time.time() < deadline:
            time.sleep(0.05)
        if self.raw is None:
            self.stop()
            raise RuntimeError('Kamera nedodala žádný snímek. Nejspíš ji drží jiný notebook nebo proces '
                               '(Kernel -> Shut Down All Kernels, případně restart nvargus-daemon) a zkus znovu.')

    def _loop(self):
        count, t0, last_ui = 0, time.time(), 0.0
        ema = 0.0
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            t1 = time.time()
            self.raw = frame
            sq_raw = sq = None
            if self.square_enabled:
                sq_raw = self.corr.square_raw(frame)
                sq = self.corr.finish(sq_raw)
                self.value = sq
            ema = 0.9 * ema + 0.1 * (time.time() - t1) * 1000.0
            self.proc_ms = ema
            count += 1
            now = time.time()
            if self.ui_enabled and sq is not None and now - last_ui >= 1.0 / max(self.ui_fps, 0.5):
                last_ui = now
                self.sharpness = sharpness_of(sq_raw)
                ok1, buf = cv2.imencode('.jpg', sq, [int(cv2.IMWRITE_JPEG_QUALITY), self.ui_quality])
                if ok1:
                    self.ui_value = buf.tobytes()
                if self.preview_enabled:
                    small = cv2.resize(self.corr.with_frame(self.corr.full(frame)), (PREVIEW_W, PREVIEW_H),
                                       interpolation=cv2.INTER_AREA)
                    ok2, buf2 = cv2.imencode('.jpg', small, [int(cv2.IMWRITE_JPEG_QUALITY), self.ui_quality])
                    if ok2:
                        self.ui_preview = buf2.tobytes()
                self.stats = ('<small>kamera <b>%.0f fps</b> · zpracování %.1f ms · ostrost <b>%.0f</b> '
                              '(vyšší = ostřejší)</small>' % (self.fps, self.proc_ms, self.sharpness))
            if now - t0 >= 1.0:
                self.fps = count / (now - t0)
                count, t0 = 0, now

    def save(self):
        save_settings(self.cfg, self.settings_file)

    def stop(self):
        self.running = False
        self._thread.join(timeout=2.0)
        if not self._thread.is_alive():
            self.cap.release()
        GestureCamera._instance = None


def correction_panel(cam, opened=True):
    """Panel pro ladění korekce (rybí oko, barvy, výřez, doostření, přenos obrazu). Vrací widget k display()."""
    import ipywidgets.widgets as widgets
    style = {'description_width': '110px'}
    layout = widgets.Layout(width='480px')
    cfg = cam.cfg
    status = widgets.HTML()
    stats = widgets.HTML()
    traitlets.dlink((cam, 'stats'), (stats, 'value'))

    def show():
        status.value = ('<small><code>R=%.2f G=%.2f B=%.2f rohy=%.2f FOV %.0f→%.0f výřez %+d doostření %.2f</code></small>' % (
            cfg['r'], cfg['g'], cfg['b'], cfg['corner'], cfg['in_fov'], cfg['out_fov'], cfg['crop_dx'], cfg['sharpen']))

    def slider(label, key, lo, hi, step, kind='color'):
        s = widgets.FloatSlider(value=float(cfg[key]), min=lo, max=hi, step=step, description=label,
                                continuous_update=False, readout_format='.2f', style=style, layout=layout)

        def on_change(change):
            cfg[key] = int(change['new']) if key == 'crop_dx' else float(change['new'])
            if kind == 'geometry':
                cam.corr.rebuild_geometry()
                cam.corr.rebuild_color()
            elif kind == 'crop':
                cam.corr.rebuild_crop()
                cam.corr.rebuild_color()
            elif kind == 'color':
                cam.corr.rebuild_color()
            show()
        s.observe(on_change, names='value')
        return s

    s_r = slider('Červená (R)', 'r', 0.5, 1.5, 0.01)
    s_g = slider('Zelená (G)', 'g', 0.5, 1.5, 0.01)
    s_b = slider('Modrá (B)', 'b', 0.5, 1.5, 0.01)
    s_corner = slider('Fialové rohy', 'corner', 0.0, 2.0, 0.05)
    s_sharp = slider('Doostření', 'sharpen', 0.0, 2.0, 0.05, kind='none')
    s_in = slider('FOV objektivu', 'in_fov', 90.0, 200.0, 1.0, kind='geometry')
    s_out = slider('FOV výstupu', 'out_fov', 40.0, 150.0, 1.0, kind='geometry')
    s_dx = slider('Výřez ← →', 'crop_dx', -140, 140, 1, kind='crop')
    box = widgets.Checkbox(value=bool(cfg['undistort']), description='Narovnat rybí oko', indent=False)

    def on_box(change):
        cfg['undistort'] = bool(change['new'])
        cam.corr.rebuild_geometry()
        cam.corr.rebuild_color()
    box.observe(on_box, names='value')

    # přenos obrazu do prohlížeče
    fps_slider = widgets.IntSlider(value=int(cam.ui_fps), min=1, max=15, description='obraz [fps]', style=style, layout=layout)
    fps_slider.observe(lambda ch: setattr(cam, 'ui_fps', float(ch['new'])), names='value')
    ui_box = widgets.Checkbox(value=True, description='Posílat obraz do prohlížeče (vypnutí šetří síť)', indent=False)
    ui_box.observe(lambda ch: setattr(cam, 'ui_enabled', bool(ch['new'])), names='value')
    prev_box = widgets.Checkbox(value=cam.preview_enabled, description='Široký náhled (jen při ladění)', indent=False)
    prev_box.observe(lambda ch: setattr(cam, 'preview_enabled', bool(ch['new'])), names='value')

    b_auto = widgets.Button(description='Auto vyvážení bílé', button_style='info')
    b_reset = widgets.Button(description='Reset korekce')
    b_save = widgets.Button(description='Uložit korekci', button_style='success')

    def on_auto(_):
        if cam.raw is None:
            status.value = '<small>Zatím není snímek z kamery.</small>'
            return
        gr, gb = cam.corr.auto_white_balance(cam.raw)
        s_g.value = 1.0
        s_r.value = gr
        s_b.value = gb

    def on_reset(_):
        for s, d in ((s_r, 1.0), (s_g, 1.0), (s_b, 1.0), (s_corner, 0.0), (s_dx, 0)):
            s.value = d

    def on_save(_):
        cam.save()
        status.value = '<small><b>Uloženo</b> do %s. Notebook 03 použije stejnou korekci.</small>' % cam.settings_file

    b_auto.on_click(on_auto)
    b_reset.on_click(on_reset)
    b_save.on_click(on_save)
    show()

    body = widgets.VBox([
        stats,
        widgets.HTML('<b>Ostření:</b> otáčej objektivem kamery tak, aby <b>ostrost</b> byla co nejvyšší '
                     '(drž ruku se vzorem ve vzdálenosti, ve které budeš dělat gesta).'),
        widgets.HTML('<b>Barvy</b> (namiř kameru na bílou nebo šedou plochu a klikni na Auto vyvážení)'),
        widgets.HBox([b_auto, b_reset, b_save]), s_r, s_g, s_b, s_corner, s_sharp,
        widgets.HTML('<b>Rybí oko a výřez</b> (zelený rámeček v širokém záběru = co vidí model)'),
        box, s_in, s_out, s_dx,
        widgets.HTML('<b>Přenos obrazu</b>'),
        fps_slider, ui_box, prev_box, status,
    ])
    acc = widgets.Accordion(children=[body])
    acc.set_title(0, 'Kamera: ostření, rybí oko, barvy, přenos obrazu')
    acc.selected_index = 0 if opened else None
    return acc
