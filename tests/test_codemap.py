"""Code map: every place still points at a line containing its text, required topics exist, refused paths are refused
over HTTP, and the editor is launched with the right file and line (process launch mocked). Loads only the code-map
router, not the full dashboard (no models needed)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from app import codemap
from app.codemap import ROOT, find_line, load_topics, resolve

api = FastAPI(); api.include_router(codemap.router)
client = TestClient(api, base_url="http://127.0.0.1:8000")
REQUIRED = ["problem", "dataset_audit", "split_leakage", "preprocessing", "augmentation", "imbalance", "synthetic",
            "arch_classifier", "arch_detector", "arch_unet", "arch_lstm", "arch_cvae", "arch_mlp", "activations", "hyperparameters",
            "forward", "loss", "backprop", "optimizers", "lr_schedule", "training_loop", "regularisation", "convolution",
            "train_pipeline", "inference_pipeline", "pretrained", "checkpoints", "libraries", "metrics_classification",
            "metrics_detection", "metrics_segmentation", "metrics_events", "baselines", "error_analysis", "reproducibility",
            "explainability", "human_review", "open_set"]


def test_required_topics_exist_and_are_complete():
    topics = {t["id"]: t for t in load_topics()}
    assert not set(REQUIRED) - set(topics)
    for t in topics.values():
        assert t["title"] and t["group"] and t["summary"] and t["keywords"] and t["places"], t["id"]


@pytest.mark.parametrize("place", [p for t in load_topics() for p in t["places"]], ids=lambda p: f"{p['file']}:{p['text'][:30]}")
def test_every_place_points_at_its_text(place):
    r = resolve(place); assert r["line"], f"text not found: {place}"
    assert place["text"] in (ROOT / place["file"]).read_text(encoding="utf8").splitlines()[r["line"] - 1]


def test_find_line_with_after():
    lines = ["def a():", "  return 1", "def b():", "  return 1"]
    assert find_line(lines, "return 1") == 2 and find_line(lines, "return 1", after="def b") == 4 and find_line(lines, "x") is None


@pytest.mark.parametrize("q,topic", [("forward propagation", "forward"), ("backpropagation", "backprop"), ("F1", "metrics_classification"),
                                     ("leakage", "split_leakage"), ("seed", "reproducibility")])
def test_search_finds_topics(q, topic):
    r = client.get("/api/codemap", params={"q": q}).json()
    assert topic in [t["id"] for t in r["topics"]] and all(p["line"] for t in r["topics"] for p in t["places"])


def test_search_falls_back_to_plain_text():
    r = client.get("/api/codemap", params={"q": "zone_persistence_frames"}).json()
    assert not r["topics"] and any(h["file"] == "csm/safety.py" for h in r["fallback"])


def test_file_view_returns_lines():
    r = client.get("/api/codemap/file", params={"path": "csm/models.py"}).json()
    assert r["path"] == "csm/models.py" and any("class PPENet" in l for l in r["lines"])


@pytest.mark.parametrize("path", ["../outside.py", "/etc/passwd", "C:/Windows/win.ini", "data/splits/construction_ppe_splits.json",
                                  "data/processed/construction_ppe/data.yaml", "models/ppe_classifier.pt", "reports/classifier.json",
                                  "experiments/yolo/ppe_yolo11s/args.yaml", ".git/config", "app/static/app.js", "csm/../../x.py", ""])
def test_refused_paths(path):
    assert client.get("/api/codemap/file", params={"path": path}).status_code in (403, 422)
    assert client.post("/api/codemap/open", json={"path": path, "line": 1}).status_code in (403, 422)


def test_non_local_host_and_foreign_origin_refused():
    assert TestClient(api, base_url="http://evil.example").get("/api/codemap").status_code == 403
    assert client.post("/api/codemap/open", json={"path": "csm/models.py", "line": 3}, headers={"Origin": "http://evil.example"}).status_code == 403


def test_open_launches_vscode_with_file_and_line(monkeypatch):
    calls = []
    monkeypatch.setattr(codemap.shutil, "which", lambda n: "C:/fake/code.cmd" if n == "code" else None)
    monkeypatch.setattr(codemap.subprocess, "Popen", lambda args, **kw: calls.append(args))
    r = client.post("/api/codemap/open", json={"path": "csm/nn_numpy.py", "line": 82}, headers={"Origin": "http://127.0.0.1:8000"})
    assert r.status_code == 200 and r.json()["editor"] == "code"
    assert calls == [["C:/fake/code.cmd", "--goto", f"{ROOT / 'csm/nn_numpy.py'}:82"]]


def test_open_falls_back_to_notepad(monkeypatch):
    calls = []
    monkeypatch.setattr(codemap.shutil, "which", lambda n: None)
    monkeypatch.setattr(codemap.subprocess, "Popen", lambda args, **kw: calls.append(args))
    r = client.post("/api/codemap/open", json={"path": "README.md", "line": 5})
    assert r.json()["editor"] == "notepad" and calls == [["notepad.exe", str(ROOT / "README.md")]]
