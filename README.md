# Construction Site Safety Compliance Monitor

CSAI3027P Deep Learning — PBL Project 09. A Python computer-vision system that detects workers and PPE, links each helmet/vest to the right worker, tracks workers across frames, monitors operator-drawn restricted zones, forecasts zone-entry risk with an LSTM, and turns all of it into explainable, reviewable alerts on a live dashboard.

> Implementation language: **Python** (by project-owner decision). The PBL brief asks for C/C++/Java; confirm with the instructor that Python is accepted.

## Quick start

```bat
run_dashboard.bat        :: starts the dashboard and opens http://127.0.0.1:8000
train_all.bat            :: re-creates every dataset step, experiment and model (≈2–3 h on RTX 3050 4 GB)
python -m pytest -q tests
python tools\export_predictions.py   :: re-run the trained models on the test data, save raw predictions
python toolsuild_metrics.py        :: recalculate every metric from them -> reports/metrics.json (dashboard + slides)
```

Requirements: Windows, Python 3.11, `pip install -r requirements.txt` (the launcher does this automatically if packages are missing). NVIDIA GPU optional — set `CSM_DEVICE=cpu` to force CPU.

## Running on another Windows PC (no GPU needed)

1. Install **Python 3.11** from python.org — tick **"Add python.exe to PATH"**.
2. Unzip the package anywhere and double-click `run_dashboard.bat`.
3. First run only: it installs the packages (needs internet, ~1 GB, 5–15 min). Without an NVIDIA GPU it uses `requirements-cpu.txt` automatically.
4. The dashboard opens at http://127.0.0.1:8000. Try **Demo** (80 test images) or **Webcam**.

On CPU expect roughly 3–6 FPS instead of ~20; everything else works the same.

The portable package also contains the full prepared dataset (`data/processed/`: 1,000 images + labels, same splits), so `train_all.bat` and every Research Lab button work offline — the download step is skipped automatically. **On a CPU-only PC, full retraining is very slow** (YOLO and RetinaNet take many hours each — run it overnight or train on a GPU). The labs, LSTM, classifier and tests take minutes.

## Dashboard pages

| Page | What it does |
|---|---|
| **Live Monitor** | Webcam / CCTV video / image / demo-playlist sources; annotated MJPEG stream; KPIs (workers, helmet & vest compliance, zone occupancy, active alerts, FPS + p95 latency, model confidence); active alerts; camera health; risk & compliance trends; tracked-worker table; instance-segmentation overlay; annotated video/image export |
| **Zone Designer** | Draw/edit restricted-zone polygons on a live or uploaded frame; saved per camera (`configs/zones_<camera>.json`) |
| **Incidents** | Worker × time incident timeline, filterable alert log with evidence screenshots, acknowledge, review verdict, CSV + PDF report |
| **Review Queue** | Uncertain observations (occlusion, low confidence, detector/classifier disagreement) → confirm / false alert / correct class; verified crops saved to `data/review/verified/` |
| **Model Performance** | **Model metrics** (every metric recalculated from stored test predictions and checked against the reported values; task → metric → why → file table; shaded confusion matrix; weakest class; accuracy-vs-majority-baseline example), YOLO11s vs RetinaNet benchmark, per-class AP, robustness, classifier + confusion matrix + ablations, segmentation, LSTM vs baselines, CVAE augmentation experiment |
| **Code Map** | Search a topic ("backpropagation", "F1", "leakage", "seed" …) → every file:line that implements it (`configs/code_map.yaml`, lines found live); view the file with the line highlighted; *Open in VS Code*. Read-only, project source files only |
| **Research Lab** | Units I–III results and figures; buttons to re-run labs and the unit-test suite |
| **Explainability** | Grad-CAM on PPE crops (upload any image) + deletion-test faithfulness |
| **Settings** | Live-editable compliance policy (windows, thresholds, tolerance, cooldown), system info, responsible-use notes |

## Architecture

```
frame ─► camera health (blur / low light / frozen / scene change / disconnect)
      ─► YOLO11s PPE detector (12 classes) + ByteTrack worker IDs
      ─► PPE crop CNN second opinion (disagreement ⇒ uncertain)
      ─► person↔PPE association (head band 0–35 %, torso band 15–70 % of person box)
      ─► rule engine A–E per track: windowed evidence, uncertain state, zone entry via ground-contact
         point + tolerance + persistence, severity, cooldown, acknowledgement
      ─► 2-layer LSTM risk (position, velocity, zone distance, PPE, confidence, crowding)
      ─► annotation + SQLite incident store + review queue ─► FastAPI ─► dashboard
```

| Module | File |
|---|---|
| From-scratch NN (McCulloch-Pitts, sigmoid neuron, MLP, BGD/SGD/Momentum/Nesterov, gradient check) | `csm/nn_numpy.py`, `tools/lab_unit1.py` |
| Tensor maths lab | `tools/lab_unit2.py` |
| Learning rules, 2D/3D convolution | `tools/lab_unit3.py` |
| ResNet-style PPE classifier, CVAE, LSTM, Grad-CAM | `csm/models.py`, `tools/train_classifier.py`, `tools/train_cvae.py`, `tools/train_lstm.py` |
| YOLO11s detector / RetinaNet-R50 benchmark / shared COCO evaluator | `tools/train_yolo.py`, `tools/train_retinanet.py`, `csm/detect_eval.py`, `tools/evaluate_detectors.py` |
| U-Net semantic + YOLO-seg instance segmentation | `tools/train_segmentation.py` |
| Safety rules, zones, camera health | `csm/safety.py` |
| Temporal features, simulator, event metrics | `csm/events.py` |
| Live engine | `csm/engine.py` |
| Dashboard | `app/server.py`, `app/static/` |

## Data

Construction-PPE (Ultralytics, **CC BY 4.0**) — 1,000 images, 12 classes. Splits: train 720 / val 200 / test 80 (seed 42). See `DATASET_AUDIT.md`. SHWD and CIS were audited but not downloaded; no real CCTV clips exist yet.

## Results

See `EXPERIMENT_LOG.md` (all numbers come from the scripts' JSON outputs in `reports/`) and the dashboard's *Model Performance* and *Research Lab* pages.

## Limitations & responsible use

* Alerts are **potential** compliance observations for human review — never legal or disciplinary determinations.
* Missing evidence (head/torso not visible) is *uncertain*, not non-compliant.
* Restricted zones are operator-drawn polygons, not learned segmentation.
* The LSTM is trained and evaluated on **simulated** trajectories; its numbers say nothing about real sites until real, consented, session-split CCTV is annotated.
* Semantic-segmentation labels are box-derived; instance masks come from a COCO-pretrained model; mask AP is not measurable.
* Construction-PPE contains generated images; expect lower accuracy on real CCTV (domain shift).

## Viva material

`docs/PRESENTATION.pptx` (16 slides with speaker notes) is generated from `reports/*.json` by `docs/build_presentation.js` (`npm install pptxgenjs@3.12.0`, then `node docs/build_presentation.js`). Dashboard screenshots: `docs/figures/`.
