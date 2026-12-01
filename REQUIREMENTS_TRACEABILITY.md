# Requirements Traceability

Status: **Done** = implemented, run, results in `reports/`; **Partial** = implemented with a stated limitation; **Pending** = not done.
Language decision: the whole project is Python (owner's decision). The PBL brief requires C/C++/Java — flagged as a **deviation** to confirm with the instructor.

| # | PBL requirement | Implementation | Evidence | Status |
|---|---|---|---|---|
| 1 | Industry use case, measurable requirements | README, dashboard KPIs, rule policy | `README.md`, `configs/policy.json` | Done |
| 2 | Acquire data, provenance, licensing, dedupe, leakage-safe splits | `tools/prepare_construction_ppe.py` | `DATASET_AUDIT.md`, `reports/dataset_stats.json`, `data/splits/` | Done (Construction-PPE only) |
| 3 | Tensor sandbox: broadcasting, inner products, reshape, SVD, numerical gradient check, visuals | `tools/lab_unit2.py` | `reports/unit2.json`, `u2_*.png` | Done (NumPy/PyTorch, not C++) |
| 4 | McCulloch-Pitts, sigmoid neuron, MLP, backprop, loss, parameters vs hyperparameters | `csm/nn_numpy.py`, `tools/lab_unit1.py` | `reports/unit1.json`, `tests/test_core.py` | Done (from-scratch NumPy, not C++) |
| 5 | BGD vs SGD vs Momentum vs Nesterov; initialisation, normalisation, regularisation, augmentation, overfitting, LR, batch size | `tools/lab_unit1.py`, `tools/train_classifier.py` (BatchNorm/dropout/augmentation ablations) | `u1_*.png`, `reports/classifier.json` | Done |
| 6 | Hebbian, modified Hebbian, competitive, error-correction, Boltzmann/energy | `tools/lab_unit3.py` | `reports/unit3.json`, `u3_*.png` | Done |
| 7a | Classify risk / PPE | ResNet-style crop CNN | `reports/classifier.json` | Done |
| 7b | Detect PPE with YOLO or RetinaNet + ResNet | YOLO11s (transfer learning) | `reports/detection.json` | Done |
| 7c | Segment restricted zones | Operator-drawn polygons (Zone Designer) — explicitly *not* learned | `configs/zones_*.json` | Partial (by design) |
| 7d | Model unsafe sequences | Rule engine + LSTM | `reports/lstm.json` | Partial (simulated data) |
| 7e | Visualise 2D and 3D convolution | `tools/lab_unit3.py` | `u3_conv2d.png`, `u3_conv3d.png` | Done |
| 8 | Benchmark ≥ 2 architectures (classification, semantic seg, instance, detection) | YOLO11s (60 ep) vs RetinaNet-R50-FPN (6 ep, not equal budget) on the same split + evaluator; U-Net semantic; YOLO-seg instance | `reports/detection.json`, `reports/segmentation.json` | Done / Partial (seg labels are box-derived; no mask AP) |
| 9 | LSTM event model + GAN/VAE augmentation, latent space, step/sigmoid/tanh | `EventLSTM`, `CVAE`, `u1_activations.png` | `reports/lstm.json`, `reports/vae.json`, `vae_latent.png` | Done (LSTM on simulated data; CVAE augmentation was a negative result) |
| 10 | Integrated application; mAP, event F1, IoU, false alarms, latency, robustness, error analysis, responsible use | `app/`, `csm/engine.py` | Dashboard, `reports/*.json`, `EXPERIMENT_LOG.md`, `PROJECT_PROGRESS.md` | Done |
| — | Train main deep model through a C/C++/Java API | — | — | **Deviation** (Python/PyTorch) |
| — | CMake/Maven/Gradle build | `requirements.txt`, `train_all.bat`, `run_dashboard.bat` | — | **Deviation** (Python tooling) |
| — | Unit tests | `tests/test_core.py` (pytest) | `experiments/logs/tests.log` | Done |
| — | Inference benchmark (latency, FPS, memory, size) | `tools/evaluate_detectors.py`, live p95 latency in dashboard | `reports/detection.json` | Done |
| — | Tracking (stable IDs, occlusion, trajectories, zone entry/exit) | ByteTrack via Ultralytics, `RuleEngine` trajectories | Live dashboard | Partial (no identity GT → no MOTA/IDF1) |
| — | Human review queue, incident timeline, camera health, Grad-CAM, zone designer | `app/` | Dashboard pages | Done (Grad-CAM failed the deletion faithfulness test) |
| — | Technical report, architecture diagram, demo video, presentation, model/dataset cards, contribution record | README covers architecture/dataset; others | — | Pending |
