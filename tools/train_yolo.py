"""Fine-tune YOLO11s (COCO-pretrained, transfer learning) on Construction-PPE. GPU if available.
Usage: python tools/train_yolo.py [epochs | resume]"""
import shutil, sys
from pathlib import Path
import truststore; truststore.inject_into_ssl()  # this laptop's Python lacks the system CA chain
from ultralytics import YOLO
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csm.data import ypath

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":  # required on Windows: dataloader workers re-import this module
    if sys.argv[1:] == ["resume"]:  # continue an interrupted run; cache=False keeps RAM low
        last = ypath(ROOT / "experiments/yolo/ppe_yolo11s/weights/last.pt")
        try:
            YOLO(last).train(resume=last, data=ypath(ROOT / "data/processed/construction_ppe/data.yaml"),
                             save_dir="experiments/yolo/ppe_yolo11s", cache=False, workers=2)
        except FileNotFoundError as e:  # Ultralytics' closing re-eval drops the "'" from the folder name; weights are already saved
            print("final re-eval skipped:", e)
        shutil.copy(ROOT / "experiments/yolo/ppe_yolo11s/weights/best.pt", ROOT / "models/ppe_yolo11s.pt")
        print("saved models/ppe_yolo11s.pt"); sys.exit()
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    model = YOLO(ypath(ROOT / "models/pretrained/yolo11s.pt"))
    try:
        model.train(data=str(ROOT / "data/processed/construction_ppe/data.yaml"), epochs=epochs, imgsz=832, batch=8,
                    seed=42, deterministic=True, workers=4, cache=False, patience=20, cos_lr=True,
                    project=str(ROOT / "experiments/yolo"), name="ppe_yolo11s", exist_ok=True, plots=True)
    except FileNotFoundError as e:  # see note above
        print("final re-eval skipped:", e)
    shutil.copy(ROOT / "experiments/yolo/ppe_yolo11s/weights/best.pt", ROOT / "models/ppe_yolo11s.pt")
    print("saved models/ppe_yolo11s.pt")
