"""Download Construction-PPE (CC BY 4.0) from the Ultralytics NDJSON manifest and build a YOLO dataset.

Splits: official 'val' is kept as val. A deterministic 10% of official 'train' (seed 42) becomes test.
Raw images are never modified; corrupt/duplicate images are reported and excluded.
Usage: python tools/prepare_construction_ppe.py
"""
import hashlib, json, random, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "construction-ppe.ndjson"
RAW = ROOT / "data/raw/construction_ppe/images"
OUT = ROOT / "data/processed/construction_ppe"
SEED = 42


def fetch(rec):
    dst = RAW / rec["file"]
    if not dst.exists():
        for attempt in range(3):
            try:
                dst.write_bytes(urlopen(rec["url"], timeout=60).read())
                break
            except Exception as e:  # network errors: retry, then report
                if attempt == 2:
                    return rec["file"], f"download failed: {e}"
    try:
        with Image.open(dst) as im:
            im.verify()
    except Exception as e:
        return rec["file"], f"corrupt: {e}"
    return rec["file"], None


def main():
    if (OUT / "data.yaml").exists():  # shipped/portable copy: dataset already built, manifest URLs may have expired
        print("dataset already prepared in data/processed/construction_ppe - delete that folder to rebuild"); return
    lines =[json.loads(l) for l in MANIFEST.read_text(encoding="utf8").splitlines() if l.strip()]
    meta, recs = lines[0], [l for l in lines[1:] if l["type"] == "image"]
    names = [meta["class_names"][str(i)] for i in range(len(meta["class_names"]))]
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(16) as ex:
        results = dict(ex.map(fetch, recs))
    bad = {k: v for k, v in results.items() if v}

    seen, dups = {}, []
    for r in recs:
        if r["file"] in bad:
            continue
        h = hashlib.md5((RAW / r["file"]).read_bytes()).hexdigest()
        if h in seen:
            dups.append((r["file"], seen[h]))
        else:
            seen[h] = r["file"]
    dupset = {d for d, _ in dups}

    rng = random.Random(SEED)
    train = sorted(r["file"] for r in recs if r["split"] == "train")
    test = set(rng.sample(train, k=len(train) // 10))
    counts = {s: [0] * len(names) for s in ("train", "val", "test")}
    split_files = {"train": [], "val": [], "test": []}
    for r in recs:
        if r["file"] in bad or r["file"] in dupset:
            continue
        split = "test" if r["file"] in test else r["split"]
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        img_link = OUT / "images" / split / r["file"]
        if not img_link.exists():
            img_link.write_bytes((RAW / r["file"]).read_bytes())  # copy; raw stays untouched
        rows = []
        for c, x, y, w, h in r["annotations"]["boxes"]:
            rows.append(f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
            counts[split][int(c)] += 1
        (OUT / "labels" / split / (Path(r["file"]).stem + ".txt")).write_text("\n".join(rows))
        split_files[split].append(r["file"])

    (OUT / "data.yaml").write_text(
        f"train: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    (ROOT / "data/splits").mkdir(parents=True, exist_ok=True)
    (ROOT / "data/splits/construction_ppe_splits.json").write_text(json.dumps(split_files, indent=1))
    report = {"classes": names, "images": {k: len(v) for k, v in split_files.items()},
              "boxes_per_class": {s: dict(zip(names, c)) for s, c in counts.items()},
              "excluded_bad": bad, "excluded_duplicates": dups, "seed": SEED, "license": "CC BY 4.0"}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/dataset_stats.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("images", "excluded_bad")}, indent=1), f"dups={len(dups)}")
    return 0 if len(bad) < len(recs) else 1


if __name__ == "__main__":
    sys.exit(main())
