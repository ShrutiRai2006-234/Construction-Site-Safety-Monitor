"""Recalculated metrics (tools/build_metrics.py) must equal what the training/evaluation scripts reported."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from csm.data import REPORTS
from tools.build_metrics import PRED, build, cls_table, weakest
from tools.train_classifier import metrics

need_preds = pytest.mark.skipif(not (PRED / "detection_test.npz").exists(), reason="run tools/export_predictions.py first")


@pytest.fixture(scope="module")
def built():
    return build()


@need_preds
def test_every_recalculated_value_matches_report(built):
    bad = [c for c in built["checks"] if not c["ok"]]
    assert len(built["checks"]) >= 60 and not bad, bad


@need_preds
def test_confusion_matrix_and_headline_numbers_equal_classifier_report(built):
    rep = json.loads((REPORTS / "classifier.json").read_text())["test"]
    assert built["classification"]["confusion_matrix"] == rep["confusion_matrix"]
    assert built["classification"]["accuracy"] == pytest.approx(rep["accuracy"], abs=1e-12)
    assert built["classification"]["macro"]["f1"] == pytest.approx(rep["macro_f1"], abs=1e-12)


@need_preds
def test_detection_and_segmentation_equal_reports(built):
    det = json.loads((REPORTS / "detection.json").read_text()); seg = json.loads((REPORTS / "segmentation.json").read_text())
    assert built["detection"]["YOLO11s"]["mAP50"] == pytest.approx(det["YOLO11s"]["mAP50"], abs=5e-3)
    assert built["segmentation"]["mIoU"] == pytest.approx(seg["semantic_unet"]["test"]["mIoU"], abs=5e-3)


@need_preds
def test_dashboard_file_is_up_to_date(built):
    stored = json.loads((REPORTS / "metrics.json").read_text())
    assert stored["classification"]["confusion_matrix"] == built["classification"]["confusion_matrix"]
    assert stored["all_checks_ok"]


def test_hand_made_confusion_matrix_table():
    # 3 classes, labels chosen by hand: rows = true, cols = predicted
    y = [0, 0, 0, 0, 1, 1, 2, 2, 2, 2]
    p = [0, 0, 0, 1, 1, 0, 2, 2, 2, 1]
    cm = metrics(np.array(y), np.array(p), k=3)["confusion_matrix"]
    assert cm == [[3, 1, 0], [1, 1, 0], [0, 1, 3]]
    t = cls_table(cm, ["a", "b", "c"])
    assert t["accuracy"] == pytest.approx(0.7)
    assert t["per_class"]["a"]["precision"] == pytest.approx(3 / 4) and t["per_class"]["a"]["recall"] == pytest.approx(3 / 4)
    assert t["per_class"]["b"]["precision"] == pytest.approx(1 / 3) and t["per_class"]["b"]["recall"] == pytest.approx(1 / 2)
    assert t["per_class"]["c"]["precision"] == pytest.approx(1.0) and t["per_class"]["c"]["recall"] == pytest.approx(3 / 4)
    assert t["per_class"]["b"]["f1"] == pytest.approx(0.4)
    assert t["weighted"]["recall"] == pytest.approx(t["accuracy"])  # weighted recall always equals accuracy
    w = weakest(cm, ["a", "b", "c"], [t["per_class"][n]["f1"] for n in "abc"])
    assert w["class"] == "b" and w["confused_as"] == ["a"] and w["false_from"] == ["a", "c"]
