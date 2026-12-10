# JetBot: gesta na dálku (kostra těla)

Vedle `gestures/` (gesta rukou na 50 cm). Tady se ovládá JetBot **gesty paží z 2–4 m** a **sleduje tě**, i když se otočíš zády.
Stav k 26. 11. 2026: řízení pohybu je přepsané (viz *Pohyb*). Otestované **jen v simulaci** (falešný robot a kamera); nová verze se na skutečném robotovi s člověkem **zatím nezkoušela**.

```
kamera (nastavení z gestures/camera_settings.json) → narovnaný záběr 640×360 → kostra těla (ResNet18 trt_pose, TensorRT)
→ 8 bodů těla (ramena, lokty, zápěstí, boky) → příznaky → MLP (naše natrénované) → gesto → stavový automat → motory
```

## Který notebook spustit (Jupyter `http://<IP>:8888` → `notebooks/pose/`)
| Notebook | Kde | Kdy |
|---|---|---|
| `1_sber_dat.ipynb` | JetBot | sbíráš data gest (hotovo, 4 lidé) |
| `2_trenink_colab.ipynb` | Google Colab (nahrát ručně) | trénink modelu (hotovo) |
| **`3_zive_gesta.ipynb`** | JetBot | **ukázka / obhajoba**: *Kernel → Restart & Run All*, zaškrtnout POVOLIT GESTA |

Před spuštěním 3 zavři ostatní kernely (kameru drží jen jeden): *Kernel → Shut Down All Kernels*.

## Gesta (6 tříd, jedna sada dat)
| Třída | Gesto | Co udělá |
|---|---|---|
| `none` | ruce dole | nic (při sledování jede dál) |
| `both_up` | obě ruce nahoře, držet 2 s | zapne ARM (jen pípnutí, robot se nehýbe) / vypne ARM |
| `one_up` | jedna ruka nahoře (kterákoliv), držet ~1 s | sleduj mě |
| `t_pose` | obě ruce do stran | stůj (konec sledování i otáčení) |
| `arm_left` / `arm_right` | jedna ruka rovně do strany, držet ~1 s | **otočka o 360°** tím směrem (strana **v obraze robota**) a docentrování na toho, kdo gesto dal |

Po zapnutí/vypnutí ARM, po otočce i po T-póze musí být ruce ~1 s dole, než se přijme další gesto (ruka cestou dolů nebo nahoru by jinak robota rozjela).
Strana se bere v obraze, ne podle ruky (síť si ze zad plete levou a pravou). Při tréninku se data zrcadlí (prohodí se i `arm_left`/`arm_right`).
Gesto dáš čelem, otočíš se a robot sleduje dál; stop (`both_up` 2 s, `t_pose`) jde z obou stran.

## Pohyb (`pose_drive.py`)
Robot neumí točit pomalu (už impulz 0,1 s při výkonu 0,2 dělal při měření 20. 11. asi 37°) a obraz je zpožděný ~0,2 s. Na místě se proto
neřídí plynule: **změřený krok → pauza na ustálený obraz (`settle_s`) → nové měření**. Krok míří na 70 % chyby; když člověka přeskočí,
další je kratší. Snímky z doby kroku se na člověka nepoužijí.

| Režim | Chování |
|---|---|
| ARMED | natočí se, jen když je člověk dál než ±25° od středu (čáry v obraze) a nedává zrovna gesto |
| Sledování | jede-li, zatáčí obloukem (přibrzdí vnitřní kolo); nad 30° od středu (stojící robot nad 25°) zastaví a udělá krok. Zrychlení při velké vzdálenosti přidává oběma kolům stejně. |
| Couvání | jen při sledování, jde vypnout (`reverse`). Začne pod 75 % nastaveného odstupu (po 3 snímcích), skončí na 90 %, nejdéle 3 s v kuse. Když člověk zblízka a ze středu vyjede ze záběru, couvne ještě nejvýš 0,8 s rovně. |
| Hledání | po 1,5 s krokuje jedním směrem (tam, kde člověk zmizel), po každém kroku se ~1 s rozhlíží, po 360° skončí. Když člověk zmizel těsně před robotem (ramena nahoře mimo záběr), netočí se. |
| Otočka 360° | rychlá část na čas (75 % času celé otočky), pak kroky na kostru; bez kostry pomáhá porovnání se snímkem před otočkou (`pose_odom.py`) |

**Kalibrace** (notebook `3_zive_gesta`, *kalibrovat kroky*): robot na podlaze udělá 18 krátkých kroků a z obrazu změří, o kolik se otočil, zvlášť vlevo a vpravo.
Potřebuje světlo a detaily v záběru. **Uložit konfiguraci** zapíše kalibraci i všechna nastavení do `pose_config.json`; načtou se samy.
Hlavní vypínač se neukládá.

**Odstup** je jeden posuvník v metrech (odhad z délky trupu, výchozí 2 m). Bez boků se bere šířka ramen a "vzdálení" se uznává jen pomalu,
aby se robot po natočení člověka bokem nerozjel.
**Více lidí:** kostry se skládají z PAF. Když síť nezachytí krk, rozpadne se kostra na dvě půlky; `pose_engine.py` je teď spojuje, a když ani pak
není nikdo s oběma rameny, použije režim pro jednoho. Robot poslouchá toho, kdo zapnul ARM. Pozná ho jen podle polohy a velikosti (ne podle vzhledu):
když je v záběru **jediný** člověk, který na zámek nesedí, po chvíli (~2 s, při hledání hned po 3 snímcích) ho přijme.
**Překážky robot nehlídá** (pojistka z roztahování obrazu byla 26. 11. odstraněna).

## Postup
1. `./deploy.sh` (před tím zavři karty notebooků 1_sber_dat a 3_zive_gesta) nahraje moduly a notebooky `1_sber_dat` a `3_zive_gesta` na JetBota do `~/jetbot/notebooks/pose/` (v Jupyteru `notebooks/pose`). Složku `gestures` nemění.
2. **1_sber_dat** (JetBot): jedna sada dat, hýbej se při dávce (vzdálenost, čelem i zády). Ukládají se jen čísla bodů, žádné fotky. Na konci buňka se zipem.
3. `./fetch-data.sh` → `data/pose_data.zip`.
4. **2_trenink_colab** (Colab, CPU stačí): nahraj notebook a zip. Test na člověku, který nebyl v tréninku (`TEST_PERSON`); jinak se dělí celé dávky.
5. `./push-model.sh` → `pose_gesture.pth` + `pose_gesture.json` na JetBota.
6. **3_zive_gesta** (JetBot): motory se nehýbou, dokud nezaškrtneš **POVOLIT GESTA**.
   a) s vypnutým vypínačem zkontroluj záběr (ramena ✓, zápěstí ✓); b) **na podstavci** ověř směr kol a STOP;
   c) na podlaze *kalibrovat kroky*; d) zkušební otočky a čas otočky; e) **Uložit konfiguraci**; f) ARMED, pak sledování s nízkou rychlostí.

## Soubory
| Soubor | K čemu |
|---|---|
| `pose_engine.py` | načte TensorRT engine, najde 18 bodů těla (jeden člověk) |
| `pose_features.py` | příznaky z kostry, načtení dat (sdílí sběr, trénink i jízda) |
| `pose_train.py` | augmentace a trénink MLP (numpy + torch) |
| `pose_control.py` | stavový automat gest (ARM, sledování, otočka 360°, hledání), čistý Python |
| `pose_drive.py` | motory a watchdog, kroky natáčení, odhad vzdálenosti, sledování, hledání, otočka, kalibrace (čistý Python) |
| `pose_config.py` | uložení a načtení `pose_config.json` |
| `pose_odom.py` | o kolik se robot otočil, z porovnání dvou ustálených snímků (numpy + cv2) |
| `1_sber_dat`, `2_trenink_colab`, `3_zive_gesta` (`.ipynb`) | notebooky; **generuje je `make_notebooks.py`** (zdroj pravdy: upravuj tam a znovu spusť) |
| `nastroje/test_pose_*.py` | testy (spouštět z `pose/` s `PYTHONPATH=.`, např. `PYTHONPATH=. python3 nastroje/test_pose_control.py`): `control`, `track`, `drive` (simulace pohybu) běží kdekoliv; `engine`, `odom`, `train` v JetBot kontejneru (numpy, torch, cv2): `docker exec -w /workspace/jetbot/notebooks/pose -e PYTHONPATH=. jetbot_jupyter python3 nastroje/test_pose_engine.py` |
| `pose_track.py` | výběr cílového člověka mezi více lidmi (zámek na toho, kdo zapnul ARM) |
| `nastroje/check_pose.py`, `check_multi.py`, `build_engine.py` (spouštět z `pose/`: `python3 nastroje/build_engine.py`) | diagnostika kostry na živém obraze, převod ONNX → engine |
| `deploy.sh`, `fetch-data.sh`, `push-model.sh` | přenos na/z JetBota (`JETBOT_IP=<ip>`) |

Na JetBotu (`~/jetbot/notebooks/pose/`) jsou navíc `archiv/` (zálohy, vzorové obrázky, zdrojové tar.gz) a **velké soubory**, které nejsou v projektu: `Pose-ResNet18-Body/` (ONNX, 83 MB), `pose_resnet18_body_fp16.engine` (75 MB, vznikl z ONNX přes `build_engine.py`, ~2,5 min). Stažené ze zrcadla jetson-inference (odkaz z trt_pose na Google Drive už nefunguje).

## Bezpečnost
- Hlavní vypínač „POVOLIT GESTA“ (výchozí vypnuto) a tlačítko STOP v notebooku `3_zive_gesta`.
- Při nenalezeném těle robot nikdy nejede dopředu; naslepo jen krátce couvne (viz *Couvání*). **Překážky nehlídá a dozadu nevidí**: za robotem musí být volno.
- Watchdog: bez snímku > 0,6 s se jízda zastaví; impulzy mají vždy pevný konec. Chyba v kódu = stop.

## Co zbývá / neověřeno
- **Živý test nové verze** na skutečném robotovi: kalibrace z obrazu (rozmazání, náklon, poskočení), délka a přesnost otočky, centrování, sledování, hledání.
- Spojování rozpadlé kostry je otestované na umělých datech, ne na živém obraze.
- Kostra zblízka: kamera je obvykle lehce nakloněná nahoru; posuvník *šířka záběru pro kostru* (až 120°) zatím nikdo nezkoušel.
- Nezávislý test modelu gest na dalším člověku a zpráva.
