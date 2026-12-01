"""Benchmark YOLO11s vs RetinaNet-R50 on the held-out TEST split with the same evaluator, + YOLO robustness tests.
Writes reports/detection.json, reports/figures/det_*.png."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import numpy as np
import torch
from torchvision.transforms.functional import to_tensor
from ultralytics import YOLO
from csm.data import FIGS, MODELS, PPE_NAMES, REPORTS, ypath
from csm.detect_eval import evaluate
from tools.train_retinanet import build, load_split, to_target

DEV = "cuda" if torch.cuda.is_available() else "cpu"
test = load_split("test")
GTS = []
for p, rows in test:
    H, W = cv2.imread(str(p)).shape[:2]; t = to_target(rows, W, H); GTS.append({k: v.numpy() for k, v in t.items()})


def yolo_predict(model, img):
    r = model.predict(img, conf=0.001, iou=0.6, imgsz=832, max_det=300, verbose=False, device=0 if DEV == "cuda" else "cpu")[0]
    return {"boxes": r.boxes.xyxy.cpu().numpy(), "labels": r.boxes.cls.cpu().numpy().astype(int), "scores": r.boxes.conf.cpu().numpy()}


def retina_predict(model, img):
    with torch.no_grad(), torch.autocast(DEV, enabled=DEV == "cuda"):
        o = model([to_tensor(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).to(DEV)])[0]
    return {k: o[k].float().cpu().numpy() if k != "labels" else o[k].cpu().numpy() for k in ("boxes", "labels", "scores")}


def bench(name, fn, model, path):
    imgs = [cv2.imread(str(p)) for p, _ in test]
    for im in imgs[:3]: fn(model, im)  # warm-up
    if DEV == "cuda": torch.cuda.reset_peak_memory_stats()
    preds, lat = [], []
    for im in imgs:
        if DEV == "cuda": torch.cuda.synchronize()
        t = time.perf_counter(); preds.append(fn(model, im))
        if DEV == "cuda": torch.cuda.synchronize()
        lat.append((time.perf_counter() - t) * 1000)
    r = evaluate(preds, GTS, len(PPE_NAMES))
    r.update(latency_ms_mean=float(np.mean(lat)), latency_ms_p95=float(np.percentile(lat, 95)), fps=1000 / float(np.mean(lat)),
             peak_gpu_mem_mb=torch.cuda.max_memory_allocated() / 2 ** 20 if DEV == "cuda" else None,
             model_size_mb=path.stat().st_size / 2 ** 20, device=DEV, test_images=len(imgs))
    print(f"{name}: mAP50={r['mAP50']:.3f} mAP50-95={r['mAP50_95']:.3f} P={r['precision']:.3f} R={r['recall']:.3f} {r['fps']:.1f} FPS")
    return r, imgs


def perturb(img, kind, rng):
    if kind == "low_light": return (img * 0.35).astype(np.uint8)
    if kind == "blur": return cv2.GaussianBlur(img, (0, 0), 3)
    if kind == "occlusion":
        im = img.copy(); H, W = im.shape[:2]
        for _ in range(6):
            w, h = int(W * rng.uniform(.08, .18)), int(H * rng.uniform(.08, .18)); x, y = rng.integers(0, W - w), rng.integers(0, H - h)
            im[y:y + h, x:x + w] = 0
        return im
    if kind == "small_distant":  # shrink scene to 50% on a padded canvas -> every worker is half size
        H, W = img.shape[:2]; c = np.full_like(img, 114); c[:H // 2, :W // 2] = cv2.resize(img, (W // 2, H // 2)); return c
    return img


if __name__ == "__main__":
    R = {"split": "test (80 images held out from official train, seed 42)", "classes": PPE_NAMES}
    yolo = YOLO(ypath(MODELS / "ppe_yolo11s.pt"))
    R["YOLO11s"], imgs = bench("YOLO11s", yolo_predict, yolo, MODELS / "ppe_yolo11s.pt")
    R["YOLO11s"]["params_M"] = sum(p.numel() for p in yolo.model.parameters()) / 1e6
    if (MODELS / "ppe_retinanet.pt").exists():
        rn = build(pretrained=False); rn.load_state_dict(torch.load(MODELS / "ppe_retinanet.pt", map_location=DEV)); rn.to(DEV).eval()
        rn.score_thresh, rn.detections_per_img = 0.001, 300
        R["RetinaNet-R50-FPN"], _ = bench("RetinaNet", retina_predict, rn, MODELS / "ppe_retinanet.pt")
        R["RetinaNet-R50-FPN"]["params_M"] = sum(p.numel() for p in rn.parameters()) / 1e6
        del rn; torch.cuda.empty_cache()
    rng = np.random.default_rng(0); R["robustness_YOLO11s"] = {"clean": {"mAP50": R["YOLO11s"]["mAP50"], "recall": R["YOLO11s"]["recall"]}}
    for kind in ("low_light", "blur", "occlusion", "small_distant"):
        preds = []
        for im in imgs:
            p = yolo_predict(yolo, perturb(im, kind, rng))
            if kind == "small_distant": p["boxes"] = p["boxes"] * 2  # map back to original coordinates
            preds.append(p)
        r = evaluate(preds, GTS, len(PPE_NAMES)); R["robustness_YOLO11s"][kind] = {"mAP50": r["mAP50"], "recall": r["recall"]}
        print(kind, R["robustness_YOLO11s"][kind])
    (REPORTS / "detection.json").write_text(json.dumps(R, indent=1))

    models = [k for k in ("YOLO11s", "RetinaNet-R50-FPN") if k in R]; x = np.arange(len(PPE_NAMES)); w = .8 / len(models)
    plt.figure(figsize=(11, 3.6))
    for i, k in enumerate(models): plt.bar(x + i * w, np.nan_to_num(R[k]["per_class_AP50"]), w, label=k)
    plt.xticks(x + w / 2, PPE_NAMES, rotation=30); plt.ylabel("AP@0.5"); plt.title("per-class AP (test split)"); plt.legend(); plt.tight_layout()
    plt.savefig(FIGS / "det_per_class_ap.png", dpi=110); plt.close()
    rb = R["robustness_YOLO11s"]; plt.figure(figsize=(6, 3.2)); plt.bar(list(rb), [v["mAP50"] for v in rb.values()], color="#d9822b")
    plt.ylabel("mAP@0.5"); plt.title("YOLO11s robustness (test split)"); plt.tight_layout(); plt.savefig(FIGS / "det_robustness.png", dpi=110); plt.close()
