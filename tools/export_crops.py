"""Export letterboxed 64x64 PPE crops (helmet, no_helmet, vest, no_vest) per split to a raw binary file
read by the C++ labs/LibTorch trainer and the Python VAE.
Format: int32 N, C, H, W | uint8 N*C*H*W (RGB, CHW) | uint8 N labels.
Crops inherit the split of their source image (no leakage)."""
import struct
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "data/processed/construction_ppe"
OUT = ROOT / "data/processed/ppe_crops"
SRC_IDS = {0: 0, 6: 1, 2: 2, 11: 3}  # dataset class id -> crop label
NAMES = ["helmet", "no_helmet", "vest", "no_vest"]
S = 64


def letterbox(im):
    w, h = im.size
    s = S / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    canvas = Image.new("RGB", (S, S), (114, 114, 114))
    canvas.paste(im, ((S - im.size[0]) // 2, (S - im.size[1]) // 2))
    return canvas


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        X, Y = [], []
        for lbl in sorted((DS / "labels" / split).glob("*.txt")):
            im = Image.open(DS / "images" / split / (lbl.stem + ".jpg")).convert("RGB")
            W, H = im.size
            for row in lbl.read_text().split("\n"):
                if not row.strip():
                    continue
                c, x, y, w, h = row.split()
                if int(c) not in SRC_IDS:
                    continue
                x, y, w, h = float(x) * W, float(y) * H, float(w) * W * 1.15, float(h) * H * 1.15
                if w < 8 or h < 8:  # too small to carry visual evidence
                    continue
                box = tuple(int(v) for v in (max(0, x - w / 2), max(0, y - h / 2), min(W, x + w / 2), min(H, y + h / 2)))
                X.append(np.asarray(letterbox(im.crop(box))).transpose(2, 0, 1))
                Y.append(SRC_IDS[int(c)])
        X, Y = np.stack(X).astype(np.uint8), np.array(Y, np.uint8)
        with open(OUT / f"crops_{split}.bin", "wb") as f:
            f.write(struct.pack("<4i", len(X), 3, S, S)); f.write(X.tobytes()); f.write(Y.tobytes())
        print(split, len(X), {n: int((Y == i).sum()) for i, n in enumerate(NAMES)})


if __name__ == "__main__":
    main()
