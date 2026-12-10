# Ovládání JetBota gesty paží z kostry těla: dokumentace k obhajobě

Semestrální práce, JU 682_2026_ZS. Téma 6 (určení postavení člověka, kostra, v reálném čase) jako jádro, s ovládáním robota gesty (téma 5) a sledováním člověka (téma 3).
Stav k 4. 12. 2026. Podrobnosti: `jetbot/HANDOFF.md`, `jetbot/pose/README.md`.

---

## 1. Cíl a zadání

Zadání: stáhnout předtrénovaný model, natrénovat ho na vlastních datech a nasadit na JetBota tak, aby reagoval v reálném čase.

**Co vzniklo:** robot, který z kamery najde postavu člověka (kostra), z polohy paží pozná gesto a podle něj se chová: zapne se, sleduje člověka, otočí se o 360° nebo zastaví. Gesta se dávají ze **2–4 m**, čelem k robotu; pak se člověk otočí zády a robot ho sleduje.


---

## 2. Hardware a prostředí

- **Jetson Nano 4 GB**, JetPack 4.5 (L4T R32.5), Ubuntu 18.04, Python 3.6, **PyTorch 1.7 s CUDA**, TensorRT 7.1, OpenCV 4.1.
- Kamera CSI s rybím okem, dvě kola (diferenciální řízení), OLED s baterií.
- Software JetBota běží v Docker kontejneru `jetbot_jupyter` (Jupyter na portu 8888).
- **Trénink výhradně v Google Colabu.** JetBot slouží jen ke sběru dat a k běhu (inference).

---

## 3. Použité modely: co bylo předtrénované a co jsme trénovali my

| Model | Úloha | Předtrénovaný? | Co jsme s ním udělali |
|---|---|---|---|
| **trt_pose ResNet18 (Pose-ResNet18-Body)** | kostra těla, 18 bodů (COCO + krk) | **ano**, od NVIDIA, trénovaná na datasetu COCO; **netrénovali jsme ji** | stáhli jsme ONNX ze zrcadla jetson-inference, na JetBotu z něj postavili TensorRT FP16 engine (~2,5 min), napsali dekódování bodů a spojování lidí (PAF) |
| **MLP (naše)** | z bodů kostry určí gesto, 6 tříd | **ne, trénováno od nuly** na našich datech | viz níže |

### Naše MLP podrobně
- **Vstup:** 24 čísel = 8 bodů těla (ramena, lokty, zápěstí, boky) × (x, y, jistota).
- **Normalizace:** souřadnice vůči středu ramen a vydělené délkou trupu, takže model nezávisí na vzdálenosti od kamery ani na velikosti člověka. Strany se berou v obraze (vlevo/vpravo), ne podle názvu ze sítě.
- **Architektura:** `24 → 64 → 64 → 6`, ReLU, dropout 0,2, asi **6 150 parametrů** (ResNet18 má ~11 milionů). Záměrně malý model: běží na CPU za zlomek milisekundy a nezatíží GPU, kterou potřebuje kostra.
- **Trénink (Colab):** AdamW (lr 2e-3, weight decay 1e-4), OneCycle, label smoothing 0,05, vážení tříd, batch 128, 60 epoch (u málo dat víc, aspoň 800 kroků).
- **Augmentace bodů:** zrcadlení 50 % (prohodí se i `arm_left` a `arm_right`), rotace ±10°, měřítko ±15 %, šum 0,03, náhodné vynechání 5 % bodů.

### Proč dvě části
Kostru z obrazu hotová síť zvládá lépe, než bychom ji natrénovali z pár tisíc snímků. Co je specifické pro náš robot (která poloha paží znamená jaký příkaz), se naučit musí, a to dělá MLP. Zadání chce trénink na vlastních datech; proč netrénujeme pravidla ručně: pravidla „ruka nad hlavou" se špatně ladí a nezobecňují.

---

## 4. Řetězec zpracování

```
kamera → 640×360 → kostra těla (trt_pose, TensorRT FP16, ~12 fps) → 8 bodů (ramena, lokty, zápěstí, boky)
→ příznaky (normalizace na velikost těla) → MLP (naše) → gesto → stavový automat → řízení pohybu → motory
```

### Gesta (6 tříd)

| Třída | Gesto | Efekt |
|---|---|---|
| `none` | ruce dole | nic |
| `both_up` | obě ruce nahoře, 2 s | ARM zap/vyp (jen pípnutí) |
| `one_up` | jedna ruka nahoře ~1 s | sleduj mě |
| `t_pose` | obě ruce do stran | stůj |
| `arm_left` / `arm_right` | ruka rovně do strany ~1 s | otočka 360° daným směrem |

Levá/pravá se bere **v obraze**. Po každém gestu musí být ruce ~1 s dole, aby se další gesto nespustilo při spouštění ruky.

---

## 5. Data a výsledky

- **4 lidé (dominik, honza, jakub, milos), 4072 vzorků**, ukládají se jen souřadnice bodů, žádné fotky, tedy bez obličejů.
- **Každý člověk jednou jako test: průměr 94,4 %, od 91,6 % (Honza) do 98,2 % (Dominik).** Finální model je dotrénovaný na všech čtyřech, takže nezávislý test už nemá. To je hlavní číslo práce.
- Chyba, kterou jsme našli: načítání datasetu bralo složku `__pycache__` jako 7. třídu. Opraveno.
- Data jsou v `pose/pose_data/` na JetBotu a v záloze, nikdy se nepřepisují.
- Rychlost: kostra ~12 fps (síť sama 61 ms).


### Postup tréninku a použité nástroje

| Krok | Kde | Čím | Jak |
|---|---|---|---|
| 1. Sběr dat | JetBot, notebook `1_sber_dat` | Python, Jupyter, kamera, TensorRT kostra | dávka asi 5 s (~60 vzorků), gesto se drží, člověk se pohybuje 1,5–4 m od robota, čelem i zády; ukládají se jen souřadnice bodů |
| 2. Trénink | Google Colab, notebook `2_trenink_colab` | PyTorch, pandas, scikit-learn, matplotlib | MLP, AdamW, OneCycle, label smoothing, vážení tříd, 60 epoch; stačí CPU, trvá sekundy |
| 3. Test | Colab | scikit-learn (matice záměn) | test na člověku, který nebyl v tréninku; porovnání s Random Forest; každý člověk jednou jako testovací |
| 4. Finální model | Colab | PyTorch | dotrénováno na všech datech, uloženo ve starším formátu `.pth` (~25 kB) kvůli PyTorch 1.7 na JetBotu |
| 5. Nasazení | JetBot, notebook `3_zive_gesta` | PyTorch, TensorRT, OpenCV | model se načte na CPU, kostra běží na GPU |

**Kostra (nenatrénovali jsme ji):** Pose-ResNet18-Body (trt_pose, trénovaná na COCO), ONNX model převedený na JetBotu do TensorRT FP16 enginu (~2,5 min), vstup 224×224, výstup 18 heatmap 56×56 a mapy spojení končetin (PAF). Obraz 640×360 se do čtverce 224×224 vkládá celý (režim letterbox).

**Použité nástroje:** Python 3, PyTorch (Colab, na JetBotu 1.7 s CUDA), TensorRT 7.1, ONNX, OpenCV, NumPy, Jupyter, Google Colab, pandas, scikit-learn.

---

## 6. Řízení pohybu (to, co se ukázalo nejtěžší)

Měření na skutečném robotovi:
- krok 0,1 s při výkonu 0,2 dá ~37°, krátké impulzy jsou nespolehlivé (tření, dojezd);
- obraz je zpožděný ~0,2 s, takže plynulá zpětnovazební regulace **přestřeluje**.

Proto: **změřený krok → pauza na ustálení obrazu → nové měření.** Kroky se **kalibrují automaticky z obrazu** (18 krátkých kroků, změří se otočení), kalibrace se ukládá do `pose_config.json` (nyní `turn_power 0.15`, `spin_s 2.15 s`; 0,07 s ≈ 19°, 0,14 s ≈ 32–35°).

Stavy: `DISARMED` → (both_up 2 s) → `ARMED` → (one_up) → `FOLLOW`; `arm_left/right` = otočka 360°; `t_pose` = stop.
Dále: odhad vzdálenosti z délky trupu (posuvník, výchozí 2 m), zatáčení obloukem za jízdy, couvání při přiblížení, hledání po ztrátě (jedním směrem, po 360° konec), více lidí v záběru (zámek na toho, kdo zapnul ARM; PAF a spojování rozpadlé kostry).
Záměrně odstraněno: hra na babu a vyhýbání překážkám.

---

## 7. Obraz pro model (kamera)

Model musí při běhu vidět totéž co při sběru dat, proto je korekce kamery v jednom modulu (`gesture_cam.py`) pro sběr i živý běh.

| Problém | Příčina | Řešení |
|---|---|---|
| Rybí oko | optika kamery | obraz se v softwaru narovná a ořízne na čtverec |
| Narůžovělé barvy, fialové rohy | kamera | korekce R/G/B, potlačení rohů |
| Rozostřený obraz | objektiv ostřený do dálky | ruční ostření a doostření (ostrost z 24 na ~420) |
| Jiné barvy při běhu než při tréninku | kamera dává BGR, trénink RGB | převod před sítí |
| `Failed to create CaptureSession` | kameru drží jiný kernel | zavřít ostatní kernely |

Po sběru dat se korekce kamery nesmí měnit, jinak model vidí jiný obraz.

---

## 8. Struktura projektu a notebooky

```
~/jetbot/notebooks/pose/
  1_sber_dat.ipynb        sběr dat (JetBot)
  2_trenink_colab.ipynb   trénink (Colab)
  3_zive_gesta.ipynb      živý běh, notebook pro ukázku
  pose_*.py               moduly (engine, features, train, control, drive, odom, track, config)
  pose_config.json, paf_cfg.json, pose_view.json   nastavení a kalibrace
  pose_gesture.pth/.json  natrénovaný model
  pose_resnet18_body_fp16.engine, Pose-ResNet18-Body/   kostra
  pose_data/              naše data (nemazat)
  nastroje/               testy, diagnostika, build_engine
  archiv/                 zálohy a vzorové obrázky
```

| Notebook | Kde | Kdy |
|---|---|---|
| `1_sber_dat` | JetBot | sběr dat (hotovo) |
| `2_trenink_colab` | Google Colab (nahrát ručně) | trénink (hotovo) |
| **`3_zive_gesta`** | JetBot | **ukázka**: *Kernel → Restart & Run All*, zaškrtnout POVOLIT GESTA |

Před spuštěním zavřít ostatní kernely (kameru drží jen jeden): *Kernel → Shut Down All Kernels*.

---

## 9. Co jsme otestovali a co ne

**Otestováno:**
- automatické testy v `pose/nastroje/`: 28 řízení, 28 jízdy (simulace), 12 sledování, 3 odometrie; testy kostry a tréninku v kontejneru s torchem;
- `3_zive_gesta` spuštěn s falešnou kamerou a robotem;
- kalibrace kroků a otáčení na skutečném robotovi.


---

## 10. Scénář živé ukázky (5 minut)

**Příprava:** JetBot nabitý a zapnutý, Mac na stejné Wi-Fi (hotspot „Jakub - iPhone", IP `172.20.10.2`; doma Wi-Fi Endurance, IP `192.168.0.84`; záloha USB `192.168.55.1`). Volná místnost, za robotem volno.

1. `http://<IP>:8888` → `notebooks/pose/3_zive_gesta.ipynb` → *Kernel → Restart & Run All*.
2. **Robot na podstavci:** zkontrolovat záběr (ramena a zápěstí zelená), směr kol a STOP.
3. Zaškrtnout POVOLIT GESTA. Obě ruce nahoře 2 s → pípnutí = ARMED.
4. Ruka rovně do strany → otočka 360° (nejdřív na podstavci, pak na podlaze).
5. Jedna ruka nahoře → sledování, projít se, otočit se zády.
6. T-póza = stop; obě ruce nahoře 2 s = vypnout ARM.

**Plán B:** s vypnutými motory ukázat živý obraz kostry a rozpoznané gesto.

## 11. Pravděpodobné otázky

- **Proč MLP, a ne pravidla?** Zadání chce trénink na vlastních datech; MLP zobecňuje přes lidi (94 % při testu na člověku mimo trénink), pravidla se ručně ladí.
- **Proč jste netrénovali kostru sami?** Hotová síť je naučená na tisících obrázků COCO; z našich dat bychom ji nezlepšili. Trénujeme to, co je specifické pro náš robot.
- **Proč netrénujeme na JetBotu?** 4 GB RAM, starý PyTorch; Colab je rychlejší, JetBot dělá inferenci.
- **Co je TensorRT a proč?** Optimalizace sítě pro GPU Jetsonu (FP16): kostra ~12 fps.
- **Proč robot nerotuje plynule?** Zpoždění obrazu 0,2 s a tření kol; měřené kroky s pauzou jsou stabilnější.
- **Co když gesto udělá jiný člověk?** Zámek na toho, kdo zapnul ARM; pozná ho jen podle polohy a velikosti, ne vzhledu.
- **Jak jste měřili přesnost?** Na člověku, který nebyl v tréninku; náhodné dělení snímků téhož člověka by přesnost nafouklo.
- **Bezpečnost?** Hlavní vypínač, STOP, watchdog 0,6 s, pevná délka impulzů, test na podstavci.
