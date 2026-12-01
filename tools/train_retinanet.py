"""Second architecture: RetinaNet ResNet-50-FPN (COCO-pretrained, torchvision) fine-tuned on the same Construction-PPE
train split. Usage: python tools/train_retinanet.py [epochs]. Writes models/ppe_retinanet.pt."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import truststore; truststore.inject_into_ssl()
import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import retinanet_resnet50_fpn, RetinaNet_ResNet50_FPN_Weights
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
from torchvision.transforms.functional import to_tensor
from csm.data import MODELS, PPE_NAMES, REPORTS, ROOT

DS = ROOT / "data/processed/construction_ppe"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_split(split):
    items = []
    for lbl in sorted((DS / "labels" / split).glob("*.txt")):
        rows = [r.split() for r in lbl.read_text().split("\n") if r.strip()]
        items.append((DS / "images" / split / (lbl.stem + ".jpg"), np.array(rows, float).reshape(-1, 5)))
    return items


def to_target(rows, W, H):
    c, x, y, w, h = rows.T
    boxes = np.stack([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H], 1)
    return {"boxes": torch.tensor(boxes, dtype=torch.float32), "labels": torch.tensor(c, dtype=torch.int64)}


def build(n_classes=len(PPE_NAMES), pretrained=True):
    m = retinanet_resnet50_fpn(weights=RetinaNet_ResNet50_FPN_Weights.COCO_V1 if pretrained else None,
                                weights_backbone=None, min_size=832, max_size=1280)
    na = m.head.classification_head.num_anchors
    m.head.classification_head = RetinaNetClassificationHead(256, na, n_classes)
    return m


if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 6  # 15 epochs slowed to >15 min/epoch on a 4 GB GPU (memory spill); 6 fits the time budget
    torch.manual_seed(42); rng = np.random.default_rng(42)
    train = load_split("train"); m = build().to(DEV)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda"); log = []
    for ep in range(epochs):
        m.train(); t0 = time.time(); losses = []
        for i in range(0, len(train), 2):
            imgs, tgts = [], []
            for path, rows in train[i:i + 2]:  # train list is reshuffled each epoch
                im = Image.open(path).convert("RGB"); W, H = im.size; x = to_tensor(im); t = to_target(rows, W, H)
                if rng.random() < .5: x = x.flip(-1); t["boxes"][:, [0, 2]] = W - t["boxes"][:, [2, 0]]
                imgs.append(x.to(DEV)); tgts.append({k: v.to(DEV) for k, v in t.items()})
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                ld = m(imgs, tgts); loss = sum(ld.values())
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0); scaler.step(opt); scaler.update(); losses.append(loss.item())
        sched.step(); rng.shuffle(train)
        log.append({"epoch": ep + 1, "loss": float(np.mean(losses)), "seconds": round(time.time() - t0, 1)})
        print(log[-1], flush=True)
        torch.save(m.state_dict(), MODELS / "ppe_retinanet.pt")
    (REPORTS / "retinanet_train.json").write_text(json.dumps(log, indent=1))
