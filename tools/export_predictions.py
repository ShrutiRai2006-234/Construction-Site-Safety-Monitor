"""Run every trained model once on its held-out TEST data and store the raw predictions, so all metrics can be
recalculated later without a GPU (tools/build_metrics.py). Same inference settings as the original evaluation scripts.
Writes reports/predictions/{classifier,detection,segmentation,lstm}_test.npz."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from csm.data import MODELS, REPORTS, load_crops, ypath
from csm.events import FEATS, simulate
from csm.models import EventLSTM, PPENet

OUT = REPORTS / "predictions"; OUT.mkdir(exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def classifier():
    from tools.train_classifier import predict
    X, y = load_crops("test"); m = PPENet().to(DEV)
    m.load_state_dict(torch.load(MODELS / "ppe_classifier.pt", map_location=DEV))
    np.savez_compressed(OUT / "classifier_test.npz", probs=predict(m, torch.from_numpy(X)).numpy(), y=y)


def detection():
    import cv2
    from ultralytics import YOLO
    from tools.evaluate_detectors import GTS, retina_predict, test, yolo_predict
    from tools.train_retinanet import build
    imgs = [cv2.imread(str(p)) for p, _ in test]
    flat = lambda ds, keys: {k: np.concatenate([d[k] for d in ds]) for k in keys} | {"img": np.concatenate([[i] * len(d["labels"]) for i, d in enumerate(ds)]).astype(int)}
    out = {f"gt_{k}": v for k, v in flat(GTS, ("boxes", "labels")).items()}
    runs = [("yolo", yolo_predict, YOLO(ypath(MODELS / "ppe_yolo11s.pt")))]
    if (MODELS / "ppe_retinanet.pt").exists():
        rn = build(pretrained=False); rn.load_state_dict(torch.load(MODELS / "ppe_retinanet.pt", map_location=DEV)); rn.to(DEV).eval()
        rn.score_thresh, rn.detections_per_img = 0.001, 300; runs.append(("retinanet", retina_predict, rn))
    for name, fn, model in runs:
        out |= {f"{name}_{k}": v for k, v in flat([fn(model, im) for im in imgs], ("boxes", "labels", "scores")).items()}
    np.savez_compressed(OUT / "detection_test.npz", n_images=len(imgs), **out)


def segmentation():
    from tools.train_segmentation import UNet, load
    X, Y = load("test"); m = UNet().to(DEV); m.load_state_dict(torch.load(MODELS / "ppe_unet.pt", map_location=DEV)); m.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(X), 16): P.append(m(X[i:i + 16].to(DEV).float() / 127.5 - 1).argmax(1).cpu())
    np.savez_compressed(OUT / "segmentation_test.npz", pred=torch.cat(P).numpy().astype(np.uint8), gt=Y.numpy().astype(np.uint8))


def lstm():
    X, Y = simulate(200, seed=3)  # same SIMULATED test sequences as tools/train_lstm.py
    m = EventLSTM(len(FEATS)); m.load_state_dict(torch.load(MODELS / "event_lstm.pt", map_location="cpu")); m.eval()
    with torch.no_grad(): p = torch.sigmoid(m(torch.from_numpy(X))[0]).numpy()
    np.savez_compressed(OUT / "lstm_test.npz", p=p, y=Y, zone_dist=X[:, :, FEATS.index("zone_dist")], inside=X[:, :, FEATS.index("inside")] > 0.5)


if __name__ == "__main__":
    for step in (classifier, detection, segmentation, lstm):
        step(); print("saved", step.__name__, flush=True)
