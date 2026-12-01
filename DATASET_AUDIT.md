# Dataset Audit

Audit date: 2026-11-19. All numbers below come from `tools/prepare_construction_ppe.py` → `reports/dataset_stats.json`.

## 1. Construction-PPE (Ultralytics) — USED (primary)

| Item | Value |
|---|---|
| Source | Ultralytics NDJSON manifest `construction-ppe.ndjson` (signed CDN URLs, expire ~2026-11-23) |
| Licence | **CC BY 4.0** (attribution: Ultralytics Construction-PPE, https://docs.ultralytics.com/datasets/detect/construction-ppe/) |
| Images | 1,000 (official: 800 train / 200 val), 2048×1360 typical |
| Download | 635 MB, 1,000/1,000 images downloaded, **0 corrupt, 0 exact duplicates** (MD5) |
| Annotation | YOLO boxes (class, cx, cy, w, h normalised), 12 classes, verified against manifest `class_names` |
| Classes | helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots, forklift, no_vest |
| Provenance note | Manifest states images are a mix of **human-collected and generated** images, annotated by experts + AI auto-annotation. Generated images can inflate in-domain scores vs real CCTV. |

### Splits (seed 42, `data/splits/construction_ppe_splits.json`)
| Split | Images | Origin |
|---|---|---|
| train | 720 | official train minus test |
| val | 200 | official val (unchanged) |
| test | 80 | deterministic 10% of official train, held out from all training and model selection |

Leakage caveat: images are not grouped by site/scene in the manifest, so near-duplicate scenes across splits cannot be ruled out (only exact duplicates were checked).

### Boxes per class
| Class | train | val | test |
|---|---|---|---|
| helmet | 1122 | 294 | 160 |
| gloves | 1392 | 381 | 156 |
| vest | 1297 | 340 | 179 |
| boots | 1744 | 481 | 259 |
| goggles | 556 | 139 | 56 |
| Person | 1737 | 481 | 225 |
| no_helmet | 578 | 179 | 56 |
| no_goggle | 245 | 82 | 20 |
| no_gloves | 743 | 203 | 96 |
| no_boots | 525 | 178 | 44 |
| forklift | 257 | 73 | 18 |
| no_vest | 400 | 130 | 37 |

Imbalance: `no_*` classes and forklift are 3–7× rarer than their positive counterparts.

### Derived datasets
* **PPE crops** (`tools/export_crops.py`): helmet / no_helmet / vest / no_vest boxes, padded 15 %, letterboxed to 64×64 (aspect ratio preserved), boxes < 8 px dropped. Crops inherit the split of their image.
  train 3,389 (1120 / 572 / 1297 / 400), val 941, test 431.
* **Box-derived semantic masks** (`tools/train_segmentation.py`): person / vest / helmet rectangles painted at 384×256. These are *weak* labels, not pixel annotations.

## 2. SHWD — Safety Helmet Wearing Dataset — NOT DOWNLOADED
* Licence: MIT. 7,581 images, Pascal VOC, classes `hat` (helmet worn) and `person` (bare **head** — despite the name).
* Head-level boxes only; no worker/vest labels. Hosted on Google Drive / Baidu only.
* Reason not used today: time budget; would require class harmonisation (`hat`→helmet, `person`→no_helmet *head* box) and source-specific evaluation. Recommended next step for cross-dataset helmet robustness.

## 3. CIS — Construction Instance Segmentation — NOT DOWNLOADED
* Licence: **CC BY-NC 4.0** (non-commercial research only). ~50k (v1) / 61k (v2) images, 10 categories (workers with/without helmet, precast components, 7 machine types).
* Hosted on Alipan (may need VPN outside China); README does not confirm mask format. Not accessed, so its masks are **not** used anywhere.
* Consequence: no ground-truth instance masks exist in this project; mask AP is reported as not measurable.

## 4. Custom CCTV / restricted-zone clips — NOT AVAILABLE
* No consented site footage exists yet. The temporal LSTM is trained on **simulated** worker trajectories (`csm/events.py`), clearly labelled SIMULATED in every report and in the dashboard.
* Annotation plan for real clips: record 10–20 staged clips (30–120 s) with consenting participants; run `app` in video mode to get tracks; annotate event start/end + zone polygon per camera; split **by recording session/camera**, never by frame.

## Ethics & licensing
* Construction-PPE (CC BY 4.0) requires attribution — included in README and here.
* Faces of workers appear in images: data stays local; review screenshots are stored only under `data/` (git-ignored).
* System outputs are potential-compliance observations for human review; no disciplinary or legal use.
