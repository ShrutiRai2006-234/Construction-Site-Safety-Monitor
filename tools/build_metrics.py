"""Recalculate every model metric from the stored TEST predictions (reports/predictions/*.npz, from
tools/export_predictions.py) with the project's own metric code, and compare each value with what the training /
evaluation scripts reported in reports/*.json. Writes reports/metrics.json (read by the dashboard and the slides)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from csm.data import CROP_NAMES, PPE_NAMES, REPORTS
from csm.detect_eval import evaluate, iou
from csm.events import alert_methods, event_metrics

PRED = REPORTS / "predictions"
TOL = 0.005  # GPU inference is not bit-exact between runs; any larger difference fails the check

GUIDE = [  # task -> metrics -> why -> file that computes them
    {"task": "PPE crop classification (4 classes)", "metrics": "accuracy, macro & weighted precision/recall/F1, per-class P/R/F1, confusion matrix",
     "why": "Classes are imbalanced (no_vest is the rarest), so accuracy alone hides the rare violation classes; macro-F1 weights every class equally.",
     "file": "tools/train_classifier.py (metrics), tools/build_metrics.py (weighted/per-class F1)"},
    {"task": "PPE object detection (12 classes)", "metrics": "IoU of matched boxes, AP per class, mAP@0.5, mAP@0.5:0.95, best-F1 point per class, P/R/FP at conf 0.25",
     "why": "A detection is only right if the box overlaps the truth (IoU); AP summarises precision over all recall levels; mAP@0.5:0.95 also rewards tight boxes.",
     "file": "csm/detect_eval.py"},
    {"task": "Semantic segmentation (U-Net, box-derived masks)", "metrics": "IoU and Dice per class, mean IoU, pixel accuracy",
     "why": "Background covers most pixels, so pixel accuracy is inflated; per-class IoU/Dice show how well each small object class is covered.",
     "file": "tools/train_segmentation.py (seg_metrics), tools/build_metrics.py (pixel accuracy)"},
    {"task": "Zone-entry alerts (LSTM vs rules, SIMULATED)", "metrics": "event TP/FP/FN, frame-level 2x2 TP/FP/FN/TN, precision, recall, F1, false alerts/hour, delay",
     "why": "An alert system is judged by missed events (recall) and false alarms (precision, false alerts/hour), not by per-frame accuracy.",
     "file": "csm/events.py (event_metrics, alert_methods)"},
    {"task": "Regression / forecasting of a number", "metrics": "MAE, MSE, RMSE, bias — NOT APPLICABLE",
     "why": "The project has no model that predicts a continuous value (the LSTM forecasts a yes/no zone entry).", "file": "—"},
    {"task": "Open-set / anomaly detection", "metrics": "AUROC, false-rejection rate — NOT APPLICABLE",
     "why": "The project has no open-set or anomaly-detection component.", "file": "—"},
]


def cls_table(cm, names):
    """Per-class, macro and weighted precision/recall/F1 from a confusion matrix (rows = true, cols = predicted)."""
    cm = np.asarray(cm); sup = cm.sum(1); tp = cm.diagonal()
    p = tp / np.maximum(cm.sum(0), 1); r = tp / np.maximum(sup, 1); f = 2 * p * r / np.maximum(p + r, 1e-9); w = sup / sup.sum()
    return {"accuracy": float(tp.sum() / cm.sum()),
            "per_class": {n: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(sup[i])} for i, n in enumerate(names)},
            "macro": {"precision": float(p.mean()), "recall": float(r.mean()), "f1": float(f.mean())},
            "weighted": {"precision": float(p @ w), "recall": float(r @ w), "f1": float(f @ w)}}


def weakest(cm, names, score):
    """Lowest-scoring class, what its true samples are mistaken for (row), and what is mistaken for it (column). Ties are all listed."""
    cm = np.asarray(cm); k = int(np.argmin(score)); row, col = cm[k].copy(), cm[:, k].copy(); row[k] = col[k] = 0
    top = lambda v: [names[j] for j in np.flatnonzero(v == v.max())] if v.max() > 0 else []
    return {"class": names[k], "score": float(score[k]), "missed": int(row.sum()), "confused_as": top(row), "confused_as_count": int(row.max()),
            "false_from": top(col), "false_from_count": int(col.max())}


def check(name, reported, recalculated, tol=TOL):
    return {"name": name, "reported": reported, "recalculated": recalculated, "abs_diff": abs(reported - recalculated), "ok": abs(reported - recalculated) <= tol}


def classification(rep):
    from tools.train_classifier import metrics
    d = np.load(PRED / "classifier_test.npz"); y, pred = d["y"], d["probs"].argmax(1)
    m = metrics(y, pred); t = cls_table(m["confusion_matrix"], CROP_NAMES); t["confusion_matrix"] = m["confusion_matrix"]
    f1 = np.array([t["per_class"][n]["f1"] for n in CROP_NAMES])
    t["weakest"] = weakest(m["confusion_matrix"], CROP_NAMES, f1)
    major = int(np.argmax(rep["train_counts"]))  # most common TRAINING class, predicted for every test crop
    b = metrics(y, np.full_like(y, major))
    t["majority_baseline"] = {"always_predict": CROP_NAMES[major], "accuracy": b["accuracy"], "macro_f1": b["macro_f1"]}
    t["n_test"] = int(len(y))
    r = rep["test"]
    checks = [check("classifier accuracy", r["accuracy"], m["accuracy"]), check("classifier macro-F1", r["macro_f1"], m["macro_f1"])]
    checks += [check(f"classifier {k} {n}", r[k][n], m[k][n]) for k in ("precision", "recall") for n in CROP_NAMES]
    checks += [check("classifier confusion matrix (sum |diff|)", 0, float(np.abs(np.array(r["confusion_matrix"]) - m["confusion_matrix"]).sum()), 0)]
    return t, checks


def det_confusion(preds, gts, n, conf=0.25, thr=0.5):
    """Rows = true class, cols = predicted class + 'missed'. Each GT box takes the class of the best-overlapping prediction
    (IoU >= thr, score >= conf). shortcut: not one-to-one matching, so one prediction can explain two GT boxes; fine for error analysis."""
    cm = np.zeros((n, n + 1), int)
    for p, g in zip(preds, gts):
        k = p["scores"] >= conf; pb, pl = p["boxes"][k], p["labels"][k]
        I = iou(g["boxes"], pb) if len(pb) and len(g["boxes"]) else np.zeros((len(g["boxes"]), len(pb)))
        for i, c in enumerate(g["labels"].astype(int)):
            j = int(np.argmax(I[i])) if I.shape[1] else -1
            cm[c, int(pl[j]) if j >= 0 and I[i, j] >= thr else n] += 1
    return cm.tolist()


def detection(rep):
    d = np.load(PRED / "detection_test.npz"); n_img = int(d["n_images"])
    split = lambda pre, keys: [{k: d[f"{pre}_{k}"][d[f"{pre}_img"] == i] for k in keys} for i in range(n_img)]
    gts = split("gt", ("boxes", "labels")); out, checks = {}, []
    for key, name in (("yolo", "YOLO11s"), ("retinanet", "RetinaNet-R50-FPN")):
        if f"{key}_boxes" not in d: continue
        preds = split(key, ("boxes", "labels", "scores")); e = evaluate(preds, gts, len(PPE_NAMES))
        e["confusion"] = det_confusion(preds, gts, len(PPE_NAMES)); ap = np.nan_to_num(e["per_class_AP50"], nan=1.0)
        e["weakest"] = weakest(np.array(e["confusion"])[:, :len(PPE_NAMES)], PPE_NAMES, ap)
        e["weakest"]["missed_entirely"] = int(np.array(e["confusion"])[int(np.argmin(ap)), -1])
        out[name] = e; r = rep[name]
        checks += [check(f"{name} {k}", r[k], e[k]) for k in ("mAP50", "mAP50_95", "precision", "recall")]
        checks += [check(f"{name} false positives (count)", r["false_positives"], e["false_positives"], tol=max(5, 0.02 * r["false_positives"]))]
        checks += [check(f"{name} AP50 {c}", r["per_class_AP50"][i], e["per_class_AP50"][i], tol=0.02) for i, c in enumerate(PPE_NAMES)]
    return out, checks


def segmentation(rep):
    from tools.train_segmentation import SEG_NAMES, seg_metrics
    d = np.load(PRED / "segmentation_test.npz"); m = seg_metrics(d["pred"], d["gt"])
    m["pixel_accuracy"] = float((d["pred"] == d["gt"]).mean()); m["classes"] = SEG_NAMES
    r = rep["semantic_unet"]["test"]
    checks = [check("U-Net mIoU", r["mIoU"], m["mIoU"]), check("U-Net mean Dice", r["mean_Dice"], m["mean_Dice"])]
    checks += [check(f"U-Net IoU {c}", r["per_class_IoU"][c], m["per_class_IoU"][c]) for c in SEG_NAMES]
    return m, checks


def alerts(rep):
    d = np.load(PRED / "lstm_test.npz"); y = d["y"] > 0.5; out, checks = {}, []
    for name, masks in alert_methods(d["p"], d["zone_dist"]).items():
        a = np.stack(masks); ev = event_metrics(list(d["inside"]), masks)
        tp, fp, fn, tn = int((a & y).sum()), int((a & ~y).sum()), int((~a & y).sum()), int((~a & ~y).sum())
        P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        out[name] = {"event": ev, "frame_2x2": {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": P, "recall": R, "f1": 2 * P * R / max(P + R, 1e-9)}}
        r = rep["results"][name]
        checks += [check(f"{name} event {k}", r[k], ev[k]) for k in ("precision", "recall", "f1", "false_alerts_per_hour")]
    return out, checks


def build():
    rep = {k: json.loads((REPORTS / f"{k}.json").read_text()) for k in ("classifier", "detection", "segmentation", "lstm")}
    R, checks = {"source": "recalculated from reports/predictions/*.npz (test split)", "guide": GUIDE}, []
    for key, fn in (("classification", classification), ("detection", detection), ("segmentation", segmentation), ("alerts", alerts)):
        R[key], c = fn(rep[key if key not in ("classification", "alerts") else {"classification": "classifier", "alerts": "lstm"}[key]]); checks += c
    R["detection_classes"] = PPE_NAMES; R["crop_classes"] = CROP_NAMES; R["checks"] = checks
    R["all_checks_ok"] = all(c["ok"] for c in checks)
    return R


if __name__ == "__main__":
    R = build(); (REPORTS / "metrics.json").write_text(json.dumps(R, indent=1))
    bad = [c for c in R["checks"] if not c["ok"]]
    print(f"{len(R['checks'])} checks, {len(bad)} mismatches")
    for c in bad: print("  MISMATCH", c)
    sys.exit(1 if bad else 0)
