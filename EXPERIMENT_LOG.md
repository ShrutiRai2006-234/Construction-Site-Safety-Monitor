# Experiment Log

Every number below is copied from a JSON written by the script named next to it (`reports/*.json`). Nothing is estimated or hand-entered.
Hardware: Ryzen 5 5600H, 15.4 GB RAM, RTX 3050 Laptop 4 GB, Windows 11. Python 3.11, PyTorch 2.11 (CUDA 12.8), Ultralytics 8.4.
Data: Construction-PPE (CC BY 4.0), splits train 720 / val 200 / test 80 images, seed 42 (`DATASET_AUDIT.md`). **Test** = held out from all training and model selection.

## 1. Detection — YOLO11s (main model) vs RetinaNet-R50-FPN

`tools/train_yolo.py`, `tools/train_retinanet.py`, `tools/evaluate_detectors.py` → `reports/detection.json`

YOLO11s training (COCO-pretrained, transfer learning): 60 epochs, imgsz 832, batch 8, cosine LR, seed 42.
Run history: the first run was stopped by the OS at epoch 30 (low RAM with `cache="ram"`); it was resumed from `last.pt` with `cache=False`, so epoch 30 appears twice in `experiments/yolo/ppe_yolo11s/results.csv`.
Validation (Ultralytics evaluator, epoch 60 = best): precision 0.869, recall 0.780, **mAP@0.5 0.829, mAP@0.5:0.95 0.601**.

RetinaNet-R50-FPN (torchvision, COCO-pretrained, new 12-class head): **6 epochs** only, batch 2, SGD + AMP, min side 832. A 15-epoch run slowed from 5 to >15 min/epoch on the 4 GB GPU (memory spill) and was stopped, so **the comparison is not equal-budget** (YOLO 60 epochs).

**Test split (80 images), shared evaluator `csm/detect_eval.py` (COCO 101-point AP; P/R/false positives at confidence ≥ 0.25):**

| Metric | YOLO11s | RetinaNet-R50-FPN |
|---|---|---|
| mAP@0.5 | **0.805** | 0.589 |
| mAP@0.5:0.95 | **0.592** | 0.436 |
| Precision / recall | **0.866** / **0.819** | 0.336 / 0.763 |
| False positives | **165** | 1,965 |
| Latency mean / p95 (ms, RTX 3050) | **23.8 / 33.1** | 121.4 / 136.9 |
| FPS | **42.0** | 8.2 |
| Peak GPU memory (MB) | **140** | 398 |
| Size (MB) / parameters (M) | **18.3 / 9.4** | 124.0 / 32.4 |

Per-class AP@0.5 (YOLO11s / RetinaNet): helmet 0.91 / 0.77 · gloves 0.83 / 0.70 · vest 0.95 / 0.86 · boots 0.83 / 0.67 · goggles 0.90 / 0.91 · Person 0.95 / 0.91 · **no_helmet 0.58 / 0.33** · no_goggle 0.78 / 0.03 · no_gloves 0.61 / 0.48 · no_boots 0.78 / 0.67 · forklift 0.93 / 0.62 · **no_vest 0.61 / 0.12**.

Findings: YOLO11s wins on every aggregate metric (RetinaNet is level only on goggles and Person) at 1/7 of the size and 5× the speed. RetinaNet's low precision at 0.25 means its scores are calibrated differently (many low-confidence boxes) — a per-model threshold would raise its precision but not its AP. The weakest classes for both models are the *violation* classes (`no_helmet`, `no_vest`, `no_gloves`) — exactly the ones that matter for alerts — which is why alerts need windowed evidence and human review. Val → test drop for YOLO: 0.829 → 0.805 mAP@0.5.

**Robustness — YOLO11s on synthetically degraded test images:**

| Condition | mAP@0.5 | Recall |
|---|---|---|
| Clean | 0.805 | 0.819 |
| Low light (brightness × 0.35) | 0.790 | 0.810 |
| Gaussian blur σ = 3 | 0.744 | 0.730 |
| Occlusion (6 black patches, 8–18 % of each side) | 0.702 | 0.731 |
| Small / distant (scene shrunk to 50 % on padded canvas) | 0.670 | 0.700 |

Small/distant workers are the biggest weakness (−13.5 mAP points) — relevant for wide CCTV views.

## 2. PPE crop classifier (ResNet-style CNN, 620k parameters)

`tools/train_classifier.py` → `reports/classifier.json`. 64×64 crops of helmet / no_helmet / vest / no_vest; 15 epochs AdamW + OneCycle.

| Variant | Test accuracy | Test macro-F1 | Best val macro-F1 |
|---|---|---|---|
| **Full (BatchNorm + dropout + augmentation)** | **0.926** | **0.881** | 0.915 |
| No BatchNorm | 0.900 | 0.835 | 0.900 |
| No dropout | 0.926 | 0.883 | 0.912 |
| No augmentation | 0.923 | 0.875 | 0.907 |

Per-class test (full model): helmet P 0.934 / R 0.969 · no_helmet P 0.839 / R 0.855 · vest P 0.977 / R 0.944 · no_vest P 0.778 / R 0.757.
Confusion matrix (rows = truth: helmet, no_helmet, vest, no_vest): `[[155,4,0,1],[5,47,1,2],[3,2,169,5],[3,3,3,28]]`.
Latency 2.27 ms / crop (GPU).

Findings: BatchNorm is the only ablation with a clear effect (−4.6 macro-F1 points). Dropout and augmentation differences are within run-to-run noise on a 431-crop test set (single seed, no confidence intervals). `no_vest` is the weakest class — it is also the rarest (400 training crops).

**Grad-CAM faithfulness (deletion test, n = 100 test crops):** removing the top-20 % Grad-CAM pixels lowers confidence by 0.147 on average; removing 20 % *random* pixels lowers it by 0.169. **The maps are not shown to be more faithful than random.** Caveat: scattered random pixels act like salt noise (out-of-distribution), which can inflate the random baseline; a contiguous-region baseline would be a fairer test. The dashboard displays this result and warns to interpret the maps with caution.

## 3. CVAE augmentation (z = 16, 60 epochs)

`tools/train_cvae.py` → `reports/vae.json`. Same classifier trained three ways; evaluated on the same **real** test crops.

| Training set | Size | Test acc. | Macro-F1 | no_helmet recall | no_vest recall |
|---|---|---|---|---|---|
| Original | 3,389 | 0.933 | **0.891** | 0.855 | 0.811 |
| Class-balanced sampling | 3,389 | 0.923 | 0.883 | **0.873** | **0.892** |
| Class-balanced + CVAE synthetic (725 no_helmet, 897 no_vest) | 5,011 | 0.916 | 0.851 | 0.800 | 0.649 |

**Negative result:** CVAE samples *hurt* the minority classes (no_vest recall −16 points). The 64×64 CVAE produces blurry crops that do not carry the fine cues separating vest from no_vest. Class-balanced sampling alone is the better fix for imbalance. (The "original" row here differs slightly from §2 because it is a separate training run.)

## 4. Segmentation

`tools/train_segmentation.py` → `reports/segmentation.json`

**Semantic — U-Net** (384×256, 25 epochs) on **box-derived weak masks** (person / vest / helmet rectangles; no pixel ground truth exists):

| Class | IoU | Dice |
|---|---|---|
| background | 0.882 | 0.937 |
| person | 0.666 | 0.799 |
| vest | 0.819 | 0.900 |
| helmet | 0.720 | 0.837 |
| **mean** | **0.772** | **0.869** |

These scores measure agreement with rectangles, not true object outlines.

**Instance — YOLO11n-seg**, COCO-pretrained, not fine-tuned: person-instance **box** AP50 0.912, AP50-95 0.721 on the test split. **Mask AP is not measurable** — the dataset has no instance-mask ground truth.

## 5. Temporal event model — LSTM (SIMULATED data)

`tools/train_lstm.py` → `reports/lstm.json`. 2-layer LSTM, hidden 64, 10 features per frame, predicts zone entry 10 frames (1 s) ahead. Trajectories are **simulated** (600 train / 150 val / 200 test sequences); these numbers say nothing about real sites.

| Method | Precision | Recall | Event F1 | False alerts / h | Mean delay (s) |
|---|---|---|---|---|---|
| LSTM (p > 0.5 for 3 frames) | 0.797 | **0.996** | 0.885 | 42.6 | **−0.20** (early) |
| Threshold (inside zone, 3 frames) | **1.000** | 0.885 | **0.939** | **0.0** | +0.21 |
| Moving average (proximity, 5 frames) | 0.726 | 0.771 | 0.748 | 48.6 | −0.50 |

The LSTM warns ~0.2 s *before* entry and misses almost nothing, but raises 42.6 false alerts/hour. The simple threshold rule has the best F1 and no false alerts but is always late. That is why the live system uses the **rule engine for alerts** and shows the LSTM only as an **experimental risk score**.

## 6. Unit I — from-scratch NumPy MLP

`tools/lab_unit1.py` → `reports/unit1.json`. Data: 16×16 grayscale PPE crops (256 features), 4 classes, train 3,389 / val 941.

* McCulloch-Pitts AND / OR / NAND / NOT truth tables reproduced exactly.
* Backprop gradient check: max relative error **3.8 × 10⁻⁷**.

| Experiment | Setting → val accuracy |
|---|---|
| Optimizer | Batch GD 0.706 · SGD (batch 1) 0.727 · mini-batch SGD 0.726 · Momentum 0.713 · **Nesterov 0.729** |
| Initialisation | **zero 0.360** (symmetry never breaks) · small 0.718 · Xavier 0.708 · He 0.695 |
| Activation | sigmoid 0.707 · tanh 0.709 · ReLU 0.728 |
| Loss | cross-entropy 0.713 · MSE 0.740 |
| Learning rate | 0.001 → 0.722 · 0.01 → 0.713 · 0.1 → 0.685 · **0.5 → 0.487** (diverges) |
| Batch size | 8 → 0.717 · 32 → 0.733 · 128 → 0.722 · 512 → 0.725 |
| Regularisation (overfitting setup, train acc = 1.0 in all) | none 0.659 · L2 0.668 · dropout 0.675 · L2 + dropout 0.680 |
| Augmentation | none 0.659 · horizontal flip 0.678 |
| SVD features | 44 components keep 90 % variance; MLP on them: val **0.750** |

Differences under ~1–2 points are single-seed noise. Clear effects: zero init and too-high LR fail; regularisation and augmentation each narrow the overfitting gap.

## 7. Unit II — tensor sandbox

`tools/lab_unit2.py` → `reports/unit2.json`. Creation, reshape, slicing, broadcasting, inner products, matmul vs einsum (match), NumPy vs PyTorch expression (match).
Gradient of ½‖σ(XW) − Y‖²: analytical vs numerical relative error **3.2 × 10⁻¹⁰**; analytical vs autograd **7.3 × 10⁻¹⁷**.
SVD of a 1000×256 matrix: rank-16 keeps 7.9 % of storage at 0.43 relative error; rank-64 keeps 31 % at 0.21.

## 8. Unit III — learning rules, energy models, convolution

`tools/lab_unit3.py` → `reports/unit3.json`

| Rule | Result |
|---|---|
| Plain Hebbian | weight norm explodes to 4.7 × 10¹³ (direction still → PC1, cos 0.9996) |
| Oja (modified Hebbian) | norm → 1.0006, cos to PC1 0.9996 |
| Competitive | 4 prototypes find the 4 clusters; quantisation error converges in 3 epochs |
| Error-correction (perceptron) | errors per epoch 25 → 6 over 20 epochs (not yet zero) |
| Hopfield | energy −10.25 → −35.63, monotone non-increasing, recall overlap 1.0 |
| Boltzmann (annealed) | same energy −35.63 but overlap −1.0: it settled in the *inverted* pattern, an equally deep minimum |

2-D convolution 64×64 → 62×62; 3-D convolution (time × H × W) 5×64×64 with a 2×3×3 kernel → 4×62×62.

## Known gaps

* Single seed everywhere; no confidence intervals.
* Test split is 80 images; per-class AP for rare classes (forklift 18 boxes, no_goggle 20) is noisy.
* No real CCTV: no tracking metrics (MOTA/IDF1), no real event metrics.
* Construction-PPE includes generated images; expect lower scores on real footage.
