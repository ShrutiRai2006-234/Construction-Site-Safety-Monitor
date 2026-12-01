"""Shared COCO-style detection evaluator (101-point interpolated AP, IoU 0.50:0.95) used for BOTH detectors."""
import numpy as np


def iou(a, b):
    """a: (N,4), b: (M,4) xyxy -> (N,M)"""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def evaluate(preds, gts, n_classes, conf_thr=0.25):
    """preds/gts: list per image of dicts {'boxes': (N,4), 'labels': (N,), 'scores': (N,)} (gts without scores).
    Returns mAP50, mAP50-95, per-class AP50 / AP50-95, and precision/recall/FP at conf_thr, IoU 0.5."""
    ths = np.linspace(.5, .95, 10); ap = np.full((n_classes, len(ths)), np.nan)
    pr = {"tp": 0, "fp": 0, "fn": 0}; best_f1 = [None] * n_classes; tp_iou = [[] for _ in range(n_classes)]
    for c in range(n_classes):
        recs, n_gt = [], 0
        for p, g in zip(preds, gts):
            gb = g["boxes"][g["labels"] == c]; n_gt += len(gb)
            m = p["labels"] == c; pb, ps = p["boxes"][m], p["scores"][m]
            o = np.argsort(-ps); pb, ps = pb[o], ps[o]
            I = iou(pb, gb) if len(pb) and len(gb) else np.zeros((len(pb), len(gb)))
            tp = np.zeros((len(pb), len(ths)), bool)
            for t, th in enumerate(ths):
                used = np.zeros(len(gb), bool)
                for i in range(len(pb)):
                    if not len(gb): break
                    cand = np.where(~used & (I[i] >= th))[0]
                    if len(cand):
                        j = cand[np.argmax(I[i, cand])]; used[j] = True; tp[i, t] = True
                        if t == 0 and ps[i] >= conf_thr: tp_iou[c].append(float(I[i, j]))
            recs.append((ps, tp))
            keep = ps >= conf_thr; hit = tp[keep, 0].sum()
            pr["tp"] += int(hit); pr["fp"] += int(keep.sum() - hit); pr["fn"] += int(len(gb) - hit)
        if n_gt == 0: continue
        scores = np.concatenate([r[0] for r in recs]); tps = np.concatenate([r[1] for r in recs]) if recs else np.zeros((0, 10))
        o = np.argsort(-scores); tps = tps[o]; scores = scores[o]
        for t in range(len(ths)):
            ctp = np.cumsum(tps[:, t]); cfp = np.cumsum(~tps[:, t])
            rec = ctp / n_gt; prec = ctp / np.maximum(ctp + cfp, 1e-9)
            if t == 0 and len(prec):  # best-F1 operating point on the IoU-0.5 precision-recall curve
                f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9); b = int(np.argmax(f1))
                best_f1[c] = {"f1": float(f1[b]), "precision": float(prec[b]), "recall": float(rec[b]), "score_threshold": float(scores[b])}
            prec = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
            rs = np.linspace(0, 1, 101); idx = np.searchsorted(rec, rs, side="left")
            ap[c, t] = np.mean([prec[i] if i < len(prec) else 0 for i in idx])
    P = pr["tp"] / max(pr["tp"] + pr["fp"], 1); R = pr["tp"] / max(pr["tp"] + pr["fn"], 1)
    return {"mAP50": float(np.nanmean(ap[:, 0])), "mAP50_95": float(np.nanmean(ap)), "precision": P, "recall": R,
            "false_positives": pr["fp"], "per_class_AP50": ap[:, 0].tolist(), "per_class_AP50_95": np.nanmean(ap, 1).tolist(),
            "tp": pr["tp"], "fn": pr["fn"], "per_class_best_f1": best_f1,
            "mean_iou_tp": float(np.mean(sum(tp_iou, []))) if any(tp_iou) else None,
            "per_class_mean_iou_tp": [float(np.mean(v)) if v else None for v in tp_iou]}


if __name__ == "__main__":
    g = [{"boxes": np.array([[0, 0, 10, 10.]]), "labels": np.array([0])}]
    p = [{"boxes": np.array([[0, 0, 10, 10.], [50, 50, 60, 60]]), "labels": np.array([0, 0]), "scores": np.array([.9, .8])}]
    r = evaluate(p, g, 1)
    assert abs(r["mAP50"] - 1.0) < 1e-6 and r["false_positives"] == 1, r
    print("detect_eval self-check ok")
