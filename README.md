# JetBot: ovládání gesty paží z kostry těla

Semestrální práce UAI/682 (Architektura počítačů II), Jihočeská univerzita. Autoři: Jakub Šnejda, Jan Chrástka.

Robot JetBot (Jetson Nano 4 GB) vidí kamerou kostru člověka, naše malé MLP z polohy paží pozná jedno ze šesti gest
(ruce dole, obě ruce nahoře = ARM zap/vyp, jedna ruka nahoře = sleduj, T-póza = stůj, ruka do strany vlevo/vpravo = otočka 360°)
a podle něj se robot zapne, sleduje člověka, otočí se nebo zastaví. Gesto se dává ze 2–4 m.

```
kamera → kostra těla (trt_pose ResNet18, TensorRT FP16) → 8 bodů těla → příznaky → MLP (24→64→64→6) → stavový automat → motory
```

- Kostra: hotový model **trt_pose ResNet18** (NVIDIA, předtrénovaný na COCO), netrénovali jsme ho.
- Naše: sběr dat, MLP klasifikátor gest (trénink v Google Colabu), stavový automat, řízení pohybu a sledování.
- Výsledek: průměr 94,4 % přes čtyři lidi (každý jednou jako testovací, 91,6–98,2 %).

## Struktura
| Složka | Obsah |
|---|---|
| `pose/` | hlavní práce: kostra, příznaky, trénink MLP, stavový automat, řízení, notebooky (`1_sber_dat`, `2_trenink_colab`, `3_zive_gesta`), testy v `pose/nastroje/` |
| `pose/models/` | natrénovaný klasifikátor gest (`pose_gesture.pth` + `.json`, ~25 kB) |
| `pose/data/pose_data.zip` | **náš dataset**: 4 072 vzorků od 4 lidí (dominik 900, honza 972, jakub 1 000, miloš 1 200), šest gest; jen souřadnice bodů kostry, žádné fotky ani obličeje (~420 kB) |
| `gestures/gesture_cam.py` | modul kamery `gesture_cam.py` (korekce rybího oka, barev, přenos náhledu), který sdílí i `pose/` |
| `docs/DOKUMENTACE.md` | dokumentace projektu |

Podrobnosti o spuštění a řízení: [pose/README.md](pose/README.md).

## Co v repozitáři není
Model kostry (`Pose-ResNet18-Body` ONNX a TensorRT engine, stahuje se ze zrcadla jetson-inference a staví na JetBotu skriptem `pose/nastroje/build_engine.py`) a Wi-Fi/systémová nastavení JetBota.

## Testy
```bash
cd pose
PYTHONPATH=. python3 nastroje/test_pose_control.py   # stavový automat
PYTHONPATH=. python3 nastroje/test_pose_drive.py     # řízení (simulace)
PYTHONPATH=. python3 nastroje/test_pose_track.py     # sledování více lidí
```
