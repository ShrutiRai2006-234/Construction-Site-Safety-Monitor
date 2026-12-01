# Project Progress

Date: 2026-11-19 (single-day build). Status per item: see `REQUIREMENTS_TRACEABILITY.md`; numbers: `EXPERIMENT_LOG.md`.

## Done
* Dataset: Construction-PPE downloaded (1,000 images, 0 corrupt / 0 duplicates), leakage-safe splits, PPE crop export, audit.
* Units I–III labs: from-scratch NumPy MLP + optimizers + gradient check, tensor sandbox, learning rules / energy models / 2D-3D convolution.
* Models trained: YOLO11s (60 epochs), PPE crop classifier + 3 ablations, CVAE + augmentation experiment, U-Net, LSTM (simulated data), RetinaNet-R50-FPN (6 epochs).
* Shared COCO-style evaluator, detector benchmark (accuracy, latency, FPS, memory, size, robustness).
* Live system: detection → tracking → association → rule engine A–E → LSTM risk → SQLite incidents → review queue.
* Dashboard (FastAPI + web UI): live monitor, zone designer, incidents + CSV/PDF, review queue, model performance, research lab, Grad-CAM, settings. Launcher `run_dashboard.bat`; full rebuild `train_all.bat`.
* 29 unit tests (pytest).

## Deviations and decisions
| Decision | Reason |
|---|---|
| Whole project in **Python** (brief asks for C/C++/Java) | Project owner's decision — confirm with instructor |
| RetinaNet trained 6 epochs vs YOLO 60 | 4 GB GPU: epochs slowed from 5 to >15 min (memory spill); comparison is therefore not equal-budget |
| YOLO trained in two parts (epochs 1–30, resumed 30–60) | OS stopped the first run for low RAM (`cache="ram"`); resumed with `cache=False` |
| Restricted zones are drawn by the operator, not segmented | No zone ground truth exists; a learned zone would be unverifiable |
| LSTM on simulated trajectories | No consented CCTV footage available |
| Segmentation labels derived from boxes | No pixel masks in the dataset; CIS (masks) not downloaded |

## Negative / cautionary results (kept, not hidden)
* CVAE synthetic crops *lowered* minority-class recall (no_vest 0.81 → 0.65).
* Grad-CAM deletion test: not more faithful than random-pixel deletion (0.147 vs 0.169 confidence drop).
* LSTM gives earlier warnings than the threshold rule but 42.6 false alerts/hour on simulated data.

## Not done (next steps)
1. Record and annotate 10–20 consented, staged CCTV clips → real event metrics and tracking metrics (MOTA/IDF1).
2. Add SHWD for cross-dataset helmet evaluation.
3. Multiple seeds + confidence intervals; equal-budget RetinaNet run on a larger GPU.
4. Technical report, architecture diagram, demo video, presentation, model/dataset cards, contribution record.
