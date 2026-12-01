"""Live safety-monitoring engine: detection + ByteTrack tracking + PPE association + classifier second opinion
+ rule engine + zone monitoring + LSTM risk + camera health + annotation + incident storage (SQLite)."""
import json, os, sqlite3, threading, time
from collections import deque
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from .data import CROP_NAMES, MODELS, PPE_NAMES, ROOT, ypath
from .events import FEATS
from .models import EventLSTM, PPENet, preprocess
from .safety import CameraHealth, RuleEngine, associate, ground_point, zone_distance

DEV = os.environ.get("CSM_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")  # CSM_DEVICE=cpu forces CPU
CFG = ROOT / "configs"; INC = ROOT / "data/incidents"; REVIEW = ROOT / "data/review"
for d in (CFG, INC, REVIEW): d.mkdir(parents=True, exist_ok=True)
COL = {"compliant": (80, 200, 120), "violation": (60, 60, 235), "uncertain": (0, 190, 255), "observing": (170, 170, 170)}
CROP_FROM = {"helmet": 0, "no_helmet": 1, "vest": 2, "no_vest": 3}


class Store:
    """SQLite incident + review store (thread-safe via a lock)."""
    def __init__(self, path=INC / "incidents.db"):
        self.db = sqlite3.connect(path, check_same_thread=False); self.lock = threading.Lock()
        self.db.execute("""CREATE TABLE IF NOT EXISTS alerts(uid INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT, id INT, type TEXT,
            track_id INT, camera TEXT, severity TEXT, start REAL, end REAL, confidence REAL, message TEXT, status TEXT,
            review TEXT, screenshot TEXT)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS review(uid INTEGER PRIMARY KEY AUTOINCREMENT, created REAL, camera TEXT,
            track_id INT, kind TEXT, predicted TEXT, confidence REAL, image TEXT, verdict TEXT DEFAULT 'pending', corrected TEXT)""")
        self.db.commit()

    def q(self, sql, args=(), fetch=False):
        with self.lock:
            cur = self.db.execute(sql, args); self.db.commit()
            if fetch:
                cols = [c[0] for c in cur.description]; return [dict(zip(cols, r)) for r in cur.fetchall()]
            return cur.lastrowid


def load_zones(camera):
    f = CFG / f"zones_{camera}.json"
    return json.loads(f.read_text()) if f.exists() else {"camera": camera, "coords": "normalised image coordinates", "zones": []}


def load_policy():
    f = CFG / "policy.json"
    return json.loads(f.read_text()) if f.exists() else {}


class Engine:
    def __init__(self, store):
        self.store = store; self.session = time.strftime("%Y%m%d-%H%M%S")
        # fine-tuned PPE detector; falls back to the in-progress training checkpoint. COCO weights would mislabel classes.
        cands = [MODELS / "ppe_yolo11s.pt", ROOT / "experiments/yolo/ppe_yolo11s/weights/last.pt"]
        self.det_path = next((p for p in cands if p.exists()), None)
        if self.det_path is None: raise FileNotFoundError("No PPE detector found - run: python tools/train_yolo.py")
        self.det = YOLO(ypath(self.det_path))
        self.cls = None
        if (MODELS / "ppe_classifier.pt").exists():
            self.cls = PPENet().to(DEV).eval(); self.cls.load_state_dict(torch.load(MODELS / "ppe_classifier.pt", map_location=DEV))
        self.lstm = None
        if (MODELS / "event_lstm.pt").exists():
            self.lstm = EventLSTM(len(FEATS)).eval(); self.lstm.load_state_dict(torch.load(MODELS / "event_lstm.pt", map_location="cpu"))
        self.seg = YOLO(ypath(MODELS / "pretrained/yolo11n-seg.pt")) if (MODELS / "pretrained/yolo11n-seg.pt").exists() else None
        self.reset("cam0")

    def reset(self, camera):
        self.camera = camera; self.rules = RuleEngine(load_policy(), camera); self.health = CameraHealth()
        self.zones = load_zones(camera)["zones"]; self.lstm_state = {}; self.last_review = {}; self._synced = set()
        self.session = time.strftime("%Y%m%d-%H%M%S")  # alert ids restart per source -> new session key
        self.lat = deque(maxlen=200); self.frames = 0; self.t0 = time.time(); self.tracks_view = []
        self.trend = deque(maxlen=300); self.last_health = {"status": "idle", "issues": []}; self.mean_conf = 0.0
        if hasattr(self.det, "predictor") and self.det.predictor is not None and hasattr(self.det.predictor, "trackers"):
            del self.det.predictor.trackers  # fresh ByteTrack state for a new source

    # ---- helpers
    def _second_opinion(self, frame, items):
        """Re-classify PPE crops with the CNN; disagreement at high confidence -> evidence demoted to uncertain."""
        idx = [i for i, (_, n, _) in enumerate(items) if n in CROP_FROM]
        if self.cls is None or not idx: return items
        crops = []
        for i in idx:
            x1, y1, x2, y2 = [int(v) for v in items[i][0]]; c = frame[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]
            h, w = c.shape[:2]; s = 64 / max(h, w); c = cv2.resize(c, (max(1, int(w * s)), max(1, int(h * s))))
            pad = np.full((64, 64, 3), 114, np.uint8); pad[(64 - c.shape[0]) // 2:(64 - c.shape[0]) // 2 + c.shape[0], (64 - c.shape[1]) // 2:(64 - c.shape[1]) // 2 + c.shape[1]] = c
            crops.append(cv2.cvtColor(pad, cv2.COLOR_BGR2RGB).transpose(2, 0, 1))
        with torch.no_grad():
            p = self.cls(preprocess(torch.from_numpy(np.stack(crops)).to(DEV))).softmax(1).cpu().numpy()
        out = list(items)
        for k, i in enumerate(idx):
            b, n, c = items[i]; pred = int(p[k].argmax())
            if pred != CROP_FROM[n] and p[k, pred] > 0.8 and (pred // 2) == (CROP_FROM[n] // 2):
                out[i] = (b, n, min(c, 0.2))  # conflicting evidence -> below rule-engine min_confidence -> uncertain
        return out

    def _risk(self, tid, gp, W, H, d, ppe, conf, n):
        if self.lstm is None: return None
        t = self.rules.tracks[tid]; pts = list(t.traj)
        x, y = gp[0] / W, gp[1] / H
        if len(pts) > 1: vx, vy = (pts[-1][1] - pts[-2][1]) / W * 10, (pts[-1][2] - pts[-2][2]) / H * 10
        else: vx = vy = 0.0
        zd = max(-1.0, d / max(W, H) * 5) if d > -1e8 else -1.0
        f = torch.tensor([[[x, y, vx, vy, zd, float(zd >= 0), float(ppe["helmet"][0] == "missing"), float(ppe["vest"][0] == "missing"), conf, n / 10]]], dtype=torch.float32)
        with torch.no_grad():
            o, st = self.lstm(f, self.lstm_state.get(tid)); self.lstm_state[tid] = st
        return float(torch.sigmoid(o)[0, 0])

    def _queue_review(self, frame, tid, kind, pred, conf, box, now):
        if box[3] - box[1] < 48: return  # too small for a human to judge
        if now - self.last_review.get((tid, kind), -1e9) < 10 or now - self.last_review.get("any", -1e9) < 2: return
        self.last_review[(tid, kind)] = self.last_review["any"] = now
        x1, y1, x2, y2 = [int(v) for v in box]; crop = frame[max(0, y1):y2, max(0, x1):x2]
        if crop.size == 0: return
        p = REVIEW / f"{self.session}_{self.camera}_{tid}_{kind}_{int(now * 1000)}.jpg"; cv2.imwrite(str(p), crop)
        self.store.q("INSERT INTO review(created,camera,track_id,kind,predicted,confidence,image) VALUES(?,?,?,?,?,?,?)",
                     (time.time(), self.camera, tid, kind, pred, conf, p.name))

    # ---- main step
    def process(self, frame, now=None, track=True, show_seg=False):
        now = time.time() if now is None else now; t0 = time.perf_counter()
        self.last_health = self.health.check(frame)
        H, W = frame.shape[:2]
        kw = dict(conf=0.25, iou=0.5, imgsz=832, verbose=False, device=0 if DEV == "cuda" else "cpu")
        r = (self.det.track(frame, persist=True, tracker="bytetrack.yaml", **kw) if track else self.det.predict(frame, **kw))[0]
        b = r.boxes; boxes, cls, confs = b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy()
        ids = b.id.cpu().numpy().astype(int) if b.id is not None else np.arange(1, len(boxes) + 1)
        persons = [(boxes[i], confs[i], ids[i]) for i in range(len(boxes)) if PPE_NAMES[cls[i]] == "Person"]
        items = [(boxes[i], PPE_NAMES[cls[i]], float(confs[i])) for i in range(len(boxes)) if PPE_NAMES[cls[i]] != "Person"]
        items = self._second_opinion(frame, items)
        ppe = associate([(p[0], p[1]) for p in persons], items)
        zones_px = [[(x * W, y * H) for x, y in z["points"]] for z in self.zones]
        out = frame.copy()
        if show_seg and self.seg is not None:
            sr = self.seg.predict(frame, classes=[0], conf=0.35, imgsz=640, verbose=False)[0]
            if sr.masks is not None:
                for k, m in enumerate(sr.masks.data.cpu().numpy()):
                    m = cv2.resize(m, (W, H)) > 0.5; colr = np.array([(k * 67) % 255, 180, (k * 131) % 255], np.uint8)
                    out[m] = (out[m] * 0.5 + colr * 0.5).astype(np.uint8)
        overlay = out.copy()
        for zp in zones_px:
            cv2.fillPoly(overlay, [np.int32(zp)], (40, 40, 220))
        out = cv2.addWeighted(overlay, 0.25, out, 0.75, 0)
        sc = max(1.0, W / 1280); lw = max(1, round(2 * sc)); fs = 0.5 * sc  # scale overlay with resolution
        for zp in zones_px: cv2.polylines(out, [np.int32(zp)], True, (40, 40, 240), lw)
        new_alerts, view = [], []
        for (pbox, pc, tid), st in zip(persons, ppe):
            summ, na = self.rules.update(int(tid), pbox, st, zones_px, now); new_alerts += na
            risk = self._risk(int(tid), ground_point(pbox), W, H, summ["zone_dist"], st, float(pc), len(persons))
            summ.update(conf=float(pc), risk=risk); view.append(summ)
            for kind in ("helmet", "vest"):
                if summ[kind] == "uncertain": self._queue_review(frame, int(tid), kind, st[kind][0], st[kind][1], pbox, now)
            worst = "violation" if "violation" in (summ["helmet"], summ["vest"]) or summ["in_zone"] else \
                    "uncertain" if "uncertain" in (summ["helmet"], summ["vest"]) else \
                    "observing" if "observing" in (summ["helmet"], summ["vest"]) else "compliant"
            col = COL[worst]; x1, y1, x2, y2 = map(int, pbox)
            cv2.rectangle(out, (x1, y1), (x2, y2), col, lw)
            sym = {"compliant": "OK", "violation": "NO", "uncertain": "?", "observing": ".."}
            label = f"#{tid} H:{sym[summ['helmet']]} V:{sym[summ['vest']]}" + (f" R:{risk:.2f}" if risk is not None else "")
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, lw // 2 + 1)
            cv2.rectangle(out, (x1, y1 - th - int(8 * sc)), (x1 + tw + int(6 * sc), y1), col, -1)
            cv2.putText(out, label, (x1 + int(3 * sc), y1 - int(5 * sc)), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), lw // 2 + 1, cv2.LINE_AA)
            tr = [(int(a), int(c)) for _, a, c in self.rules.tracks[int(tid)].traj]
            if len(tr) > 1: cv2.polylines(out, [np.int32(tr)], False, col, lw)
        for bx, n, c in items:
            x1, y1, x2, y2 = map(int, bx); bad = n.startswith("no_")
            cv2.rectangle(out, (x1, y1), (x2, y2), (60, 60, 235) if bad else (230, 200, 90), max(1, lw // 2))
        self.rules.expire(now)
        for a in new_alerts:
            shot = INC / f"{self.session}_{self.camera}_{a.id}.jpg"; a.screenshot = shot.name
            s = min(1.0, 1280 / out.shape[1]); cv2.imwrite(str(shot), cv2.resize(out, None, fx=s, fy=s) if s < 1 else out, [cv2.IMWRITE_JPEG_QUALITY, 85])
            self.store.q("INSERT INTO alerts(session,id,type,track_id,camera,severity,start,end,confidence,message,status,review,screenshot) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (self.session, a.id, a.type, a.track_id, a.camera, a.severity, a.start, a.end, a.confidence, a.message, a.status, a.review, a.screenshot))
        for a in self.rules.alerts:  # sync open alerts each frame, closed ones exactly once
            if a.id in self._synced: continue
            if a.status != "active": self._synced.add(a.id)
            if a.status != "active" or a.end == now:
                self.store.q("UPDATE alerts SET end=?, status=CASE WHEN status='acknowledged' THEN status ELSE ? END WHERE session=? AND id=?",
                             (a.end, a.status, self.session, a.id))
        self.lat.append((time.perf_counter() - t0) * 1000); self.frames += 1; self.tracks_view = view
        self.mean_conf = float(confs.mean()) if len(confs) else 0.0
        n = len(view); hc = sum(v["helmet"] == "compliant" for v in view); vc = sum(v["vest"] == "compliant" for v in view)
        risks = [v["risk"] for v in view if v["risk"] is not None]
        self.trend.append({"t": now, "workers": n, "helmet_ok": hc, "vest_ok": vc, "in_zone": sum(v["in_zone"] for v in view),
                           "risk": max(risks) if risks else 0.0, "active_alerts": sum(a.status == "active" for a in self.rules.alerts)})
        lat = self.lat[-1]; cv2.putText(out, f"{self.camera}  {1000 / max(lat, 1e-3):.1f} FPS  {lat:.0f} ms", (10, int(28 * sc)), cv2.FONT_HERSHEY_SIMPLEX, 1.2 * fs, (255, 255, 255), lw, cv2.LINE_AA)
        return out

    def stats(self):
        lat = np.array(self.lat) if self.lat else np.array([0.0]); v = self.tracks_view
        def pct(k): s = [x[k] for x in v if x[k] in ("compliant", "violation")]; return (sum(x == "compliant" for x in s) / len(s)) if s else None
        return {"camera": self.camera, "frames": self.frames, "workers": len(v), "helmet_compliance": pct("helmet"), "vest_compliance": pct("vest"),
                "uncertain": sum("uncertain" in (x["helmet"], x["vest"]) for x in v), "in_zone": sum(x["in_zone"] for x in v),
                "fps": 1000 / float(lat.mean()) if lat.mean() > 0 else 0, "latency_ms": float(lat.mean()), "latency_p95_ms": float(np.percentile(lat, 95)),
                "model_confidence": self.mean_conf, "health": self.last_health, "tracks": v, "trend": list(self.trend)[-120:],
                "active_alerts": [a.dict() for a in self.rules.alerts if a.status == "active"][-20:],
                "gpu_mem_mb": torch.cuda.memory_allocated() / 2 ** 20 if DEV == "cuda" else None, "device": DEV,
                "detector": self.det_path.name, "zones": len(self.zones)}
