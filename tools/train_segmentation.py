"""Semantic segmentation (lightweight U-Net) + instance segmentation check (YOLO11n-seg, COCO-pretrained).
LIMITATION: Construction-PPE has boxes only. Semantic masks are BOX-DERIVED weak labels (person < vest < helmet paint order);
mIoU/Dice are measured against box-derived test masks. Instance masks come from a COCO-pretrained model (not fine-tuned);
we report box AP of its person instances vs ground-truth Person boxes because no GT instance masks exist.
Writes models/ppe_unet.pt, reports/segmentation.json, reports/figures/seg_*.png."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import truststore; truststore.inject_into_ssl()
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO
from csm.data import FIGS, MODELS, REPORTS, ypath
from csm.detect_eval import evaluate
from tools.train_retinanet import load_split, to_target

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEG_NAMES = ["background", "person", "vest", "helmet"]
PAINT = [(5, 1), (2, 2), (0, 3)]  # (dataset class -> seg class); later entries overwrite earlier. Only positive PPE is painted.
W_, H_ = 384, 256


def load(split):
    X, Y = [], []
    for p, rows in load_split(split):
        im = cv2.imread(str(p)); H, W = im.shape[:2]; m = np.zeros((H_, W_), np.uint8)
        t = to_target(rows, W, H); b = t["boxes"].numpy() * [W_ / W, H_ / H, W_ / W, H_ / H]; c = t["labels"].numpy()
        for dc, sc in PAINT:
            for x1, y1, x2, y2 in b[c == dc].astype(int): m[y1:y2, x1:x2] = sc
        X.append(cv2.cvtColor(cv2.resize(im, (W_, H_)), cv2.COLOR_BGR2RGB)); Y.append(m)
    return torch.from_numpy(np.stack(X)).permute(0, 3, 1, 2), torch.from_numpy(np.stack(Y)).long()


def block(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU())


class UNet(nn.Module):
    def __init__(self, n=len(SEG_NAMES), c=(32, 64, 128, 256)):
        super().__init__()
        self.d = nn.ModuleList([block(3, c[0])] + [block(c[i], c[i + 1]) for i in range(3)])
        self.u = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, 2) for i in reversed(range(3))])
        self.ub = nn.ModuleList([block(c[i] * 2, c[i]) for i in reversed(range(3))]); self.out = nn.Conv2d(c[0], n, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.d):
            x = d(x if i == 0 else F.max_pool2d(x, 2)); skips.append(x)
        for up, b, s in zip(self.u, self.ub, reversed(skips[:-1])): x = b(torch.cat([up(x), s], 1))
        return self.out(x)


def seg_metrics(pred, gt, k=len(SEG_NAMES)):
    iou, dice = [], []
    for c in range(k):
        p, g = pred == c, gt == c; inter = (p & g).sum(); union = (p | g).sum()
        iou.append(float(inter / union) if union else float("nan")); dice.append(float(2 * inter / (p.sum() + g.sum())) if union else float("nan"))
    return {"per_class_IoU": dict(zip(SEG_NAMES, iou)), "mIoU": float(np.nanmean(iou)), "per_class_Dice": dict(zip(SEG_NAMES, dice)), "mean_Dice": float(np.nanmean(dice))}


if __name__ == "__main__":
    torch.manual_seed(42)
    (Xtr, Ytr), (Xva, Yva), (Xte, Yte) = load("train"), load("val"), load("test")
    freq = torch.bincount(Ytr.flatten(), minlength=4).float(); wts = (freq.sum() / freq).sqrt(); wts /= wts.mean()
    m = UNet().to(DEV); opt = torch.optim.AdamW(m.parameters(), 2e-3); E = 25
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=E * ((len(Xtr) + 7) // 8)); best = (-1, None); hist = []
    pre = lambda x: x.to(DEV).float() / 127.5 - 1

    def infer(X):
        m.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(X), 16): out.append(m(pre(X[i:i + 16])).argmax(1).cpu())
        return torch.cat(out).numpy()
    for ep in range(E):
        m.train()
        for b in torch.randperm(len(Xtr)).split(8):
            x, y = pre(Xtr[b]), Ytr[b].to(DEV)
            if torch.rand(1) < .5: x, y = x.flip(-1), y.flip(-1)
            loss = F.cross_entropy(m(x), y, weight=wts.to(DEV)); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        v = seg_metrics(infer(Xva), Yva.numpy()); hist.append({"epoch": ep + 1, "loss": loss.item(), "val_mIoU": v["mIoU"]}); print(hist[-1], flush=True)
        if v["mIoU"] > best[0]: best = (v["mIoU"], {k: t.clone() for k, t in m.state_dict().items()})
    m.load_state_dict(best[1]); torch.save(m.state_dict(), MODELS / "ppe_unet.pt")
    P = infer(Xte); R = {"semantic_unet": {"labels": "BOX-DERIVED weak masks", "input": [H_, W_], "test": seg_metrics(P, Yte.numpy()), "history": hist}}

    # instance segmentation: COCO-pretrained YOLO11n-seg, person class only
    seg = YOLO(ypath(MODELS / "pretrained/yolo11n-seg.pt")); preds, gts = [], []; samples = []
    for i, (p, rows) in enumerate(load_split("test")):
        im = cv2.imread(str(p)); H, W = im.shape[:2]; r = seg.predict(im, conf=0.001, classes=[0], imgsz=832, verbose=False)[0]
        preds.append({"boxes": r.boxes.xyxy.cpu().numpy(), "labels": np.zeros(len(r.boxes), int), "scores": r.boxes.conf.cpu().numpy()})
        t = to_target(rows, W, H); keep = t["labels"].numpy() == 5
        gts.append({"boxes": t["boxes"].numpy()[keep], "labels": np.zeros(keep.sum(), int)})
        if i < 3: samples.append(seg.predict(im, conf=0.35, classes=[0], imgsz=832, verbose=False)[0].plot(boxes=False))
    e = evaluate(preds, gts, 1)
    R["instance_yolo11n_seg"] = {"weights": "COCO-pretrained, not fine-tuned (no GT masks available)",
                                 "person_instance_box_AP50": e["mAP50"], "person_instance_box_AP50_95": e["mAP50_95"],
                                 "mask_AP": "not measurable: dataset has no instance-mask ground truth"}
    (REPORTS / "segmentation.json").write_text(json.dumps(R, indent=1))
    print(json.dumps({k: (v["test"]["mIoU"] if "test" in v else v["person_instance_box_AP50"]) for k, v in R.items()}))

    pal = np.array([[0, 0, 0], [66, 135, 245], [255, 200, 0], [235, 64, 52]], np.uint8)
    fig, ax = plt.subplots(3, 4, figsize=(13, 6.6))
    for j in range(3):
        img = Xte[j].permute(1, 2, 0).numpy()
        ax[j, 0].imshow(img); ax[j, 1].imshow(pal[Yte[j].numpy()]); ax[j, 2].imshow(pal[P[j]]); ax[j, 3].imshow(cv2.cvtColor(samples[j], cv2.COLOR_BGR2RGB))
    for a, t in zip(ax[0], ("image", "box-derived GT", "U-Net prediction", "YOLO-seg instances")): a.set_title(t)
    [a.axis("off") for a in ax.ravel()]; plt.tight_layout(); plt.savefig(FIGS / "seg_examples.png", dpi=100); plt.close()
