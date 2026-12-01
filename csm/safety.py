"""PPE association, restricted-zone geometry, compliance rule engine (Rules A-E), camera health.
Outputs are *potential* compliance observations for human review, never disciplinary determinations."""
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field, asdict
import cv2
import numpy as np

# ---------- PPE-to-person association ----------
HEAD = (0.0, 0.35)    # vertical fraction of the person box where a helmet/head is expected
TORSO = (0.15, 0.70)  # vertical fraction where a vest is expected


def _in_region(item, person, band):
    x1, y1, x2, y2 = person; h = y2 - y1
    cx, cy = (item[0] + item[2]) / 2, (item[1] + item[3]) / 2
    return x1 <= cx <= x2 and y1 + band[0] * h <= cy <= y1 + band[1] * h


def associate(persons, items):
    """persons: list of (box, conf). items: list of (box, cls_name, conf).
    Returns per person {'helmet': ('present'|'missing'|'unknown', conf), 'vest': ...}.
    'unknown' = no evidence either way (occluded / not visible) -> must not be treated as a violation."""
    out = []
    for pbox, _ in persons:
        st = {}
        for key, pos, neg, band in (("helmet", "helmet", "no_helmet", HEAD), ("vest", "vest", "no_vest", TORSO)):
            cands = [(c, n) for b, n, c in items if n in (pos, neg) and _in_region(b, pbox, band)]
            if not cands:
                st[key] = ("unknown", 0.0)
            else:
                c, n = max(cands)
                st[key] = ("present" if n == pos else "missing", float(c))
        out.append(st)
    return out


# ---------- restricted zones (operator-drawn polygons, NOT learned segmentation) ----------
def ground_point(box):
    return ((box[0] + box[2]) / 2.0, float(box[3]))  # bottom-centre = foot contact estimate


def zone_distance(poly, pt):
    """Signed pixel distance: >0 inside, <0 outside."""
    return cv2.pointPolygonTest(np.asarray(poly, np.float32).reshape(-1, 1, 2), (float(pt[0]), float(pt[1])), True)


# ---------- rule engine ----------
DEFAULT_POLICY = {
    "require_helmet": True, "require_vest": True,
    "window_frames": 15,            # Rule D: observation window
    "violation_fraction": 0.6,      # fraction of window with 'missing' evidence to raise
    "min_confidence": 0.35,         # Rule E: below this, evidence counts as uncertain
    "uncertain_fraction": 0.6,      # fraction of window 'unknown' -> uncertain status
    "zone_tolerance_px": 8,         # Rule C: boundary tolerance
    "zone_persistence_frames": 5,
    "cooldown_s": 30,
    "severity": {"helmet": "high", "vest": "medium", "zone": "critical"},
}


@dataclass
class Alert:
    id: int
    type: str
    track_id: int
    camera: str
    severity: str
    start: float
    end: float
    confidence: float
    message: str
    status: str = "active"        # active | acknowledged | resolved
    review: str = "pending"       # pending | confirmed | false_alert | corrected
    screenshot: str = ""
    def dict(self): return asdict(self)


@dataclass
class TrackState:
    helmet: deque = field(default_factory=lambda: deque(maxlen=60))
    vest: deque = field(default_factory=lambda: deque(maxlen=60))
    zone_in: int = 0
    in_zone: bool = False
    traj: deque = field(default_factory=lambda: deque(maxlen=120))
    last_seen: float = 0.0


class RuleEngine:
    def __init__(self, policy=None, camera="cam0"):
        self.p = {**DEFAULT_POLICY, **(policy or {})}; self.camera = camera
        self.tracks = defaultdict(TrackState); self.alerts = []; self._last = {}; self._open = {}

    def _status(self, hist):
        w = list(hist)[-self.p["window_frames"]:]
        if len(w) < max(3, self.p["window_frames"] // 3): return "observing", 0.0
        miss = [c for s, c in w if s == "missing" and c >= self.p["min_confidence"]]
        pres = [c for s, c in w if s == "present" and c >= self.p["min_confidence"]]
        unk = len(w) - len(miss) - len(pres)
        if unk / len(w) >= self.p["uncertain_fraction"]: return "uncertain", 0.0          # Rule E
        if len(miss) / len(w) >= self.p["violation_fraction"]: return "violation", float(np.mean(miss))  # Rule A/B + D
        return "compliant", float(np.mean(pres)) if pres else 0.0

    def _raise(self, kind, tid, now, conf, msg):
        key = (tid, kind)
        if key in self._open: return None
        if now - self._last.get(key, -1e9) < self.p["cooldown_s"]: return None
        a = Alert(len(self.alerts) + 1, kind, tid, self.camera, self.p["severity"][kind], now, now, conf, msg)
        self.alerts.append(a); self._open[key] = a; self._last[key] = now
        return a

    def _close(self, kind, tid, now):
        a = self._open.pop((tid, kind), None)
        if a: a.end = now; a.status = "resolved" if a.status == "active" else a.status

    def update(self, tid, box, ppe, zones, now):
        """ppe: {'helmet': (status, conf), 'vest': ...}; zones: list of polygons. Returns (per-track summary, new alerts)."""
        t = self.tracks[tid]; t.last_seen = now; new = []
        t.helmet.append(ppe["helmet"]); t.vest.append(ppe["vest"]); gp = ground_point(box); t.traj.append((now, *gp))
        summ = {"track_id": tid, "box": [float(v) for v in box]}
        for kind, hist, req in (("helmet", t.helmet, "require_helmet"), ("vest", t.vest, "require_vest")):
            s, c = self._status(hist); summ[kind] = s
            if s == "violation" and self.p[req]:
                a = self._raise(kind, tid, now, c, f"Worker #{tid}: required {kind} not observed (potential issue)")
                if a: new.append(a)
            elif s == "compliant":
                self._close(kind, tid, now)
            if (tid, kind) in self._open: self._open[(tid, kind)].end = now
        d = max([zone_distance(z, gp) for z in zones], default=-1e9)
        summ["zone_dist"] = float(d)
        t.zone_in = t.zone_in + 1 if d >= -self.p["zone_tolerance_px"] else 0
        was = t.in_zone; t.in_zone = t.zone_in >= self.p["zone_persistence_frames"]
        summ["in_zone"] = t.in_zone
        if t.in_zone:
            if not was:
                a = self._raise("zone", tid, now, 1.0, f"Worker #{tid} entered restricted zone")
                if a: new.append(a)
            if (tid, "zone") in self._open: self._open[(tid, "zone")].end = now
        elif was:
            self._close("zone", tid, now)
        return summ, new

    def expire(self, now, ttl=3.0):
        """Close alerts of tracks not seen for ttl seconds."""
        for tid, t in list(self.tracks.items()):
            if now - t.last_seen > ttl:
                for k in ("helmet", "vest", "zone"): self._close(k, tid, now)
                del self.tracks[tid]

    def acknowledge(self, alert_id):
        for a in self.alerts:
            if a.id == alert_id: a.status = "acknowledged"; return True
        return False


# ---------- camera health ----------
class CameraHealth:
    def __init__(self, blur_thr=60.0, dark_thr=40.0, frozen_frames=30, scene_thr=0.5):
        self.blur_thr, self.dark_thr, self.frozen_frames, self.scene_thr = blur_thr, dark_thr, frozen_frames, scene_thr
        self.prev, self.static, self.ref_hist, self.n = None, 0, None, 0

    def check(self, frame):
        if frame is None: return {"status": "disconnected", "issues": ["no frame"], "reliable": False}
        g = cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2GRAY)
        blur = float(cv2.Laplacian(g, cv2.CV_64F).var()); bright = float(g.mean())
        self.static = self.static + 1 if self.prev is not None and float(cv2.absdiff(g, self.prev).mean()) < 0.3 else 0
        self.prev = g; self.n += 1
        hist = cv2.calcHist([g], [0], None, [32], [0, 256]); cv2.normalize(hist, hist)
        if self.ref_hist is None: self.ref_hist = hist  # reference = first frame after (re)connect / zone setup
        scene = float(cv2.compareHist(self.ref_hist, hist, cv2.HISTCMP_CORREL))
        issues = [m for cond, m in ((blur < self.blur_thr, "severe blur"), (bright < self.dark_thr, "low light"),
                                    (self.static >= self.frozen_frames, "frozen frame"), (scene < self.scene_thr, "scene change"))
                  if cond]
        return {"status": "degraded" if issues else "ok", "issues": issues, "reliable": not issues,
                "blur": round(blur, 1), "brightness": round(bright, 1), "scene_similarity": round(scene, 3)}


if __name__ == "__main__":  # self-check
    persons = [((100, 100, 200, 400), .9)]
    items = [((130, 100, 170, 140), "helmet", .8), ((120, 200, 180, 260), "no_vest", .7)]
    r = associate(persons, items)
    assert r[0]["helmet"][0] == "present" and r[0]["vest"][0] == "missing", r
    assert associate(persons, [])[0]["helmet"][0] == "unknown"
    sq = [(0, 0), (100, 0), (100, 100), (0, 100)]
    assert zone_distance(sq, (50, 50)) > 0 > zone_distance(sq, (150, 50))
    eng = RuleEngine({"window_frames": 6, "zone_persistence_frames": 2}); alerts = []
    for i in range(10):
        _, a = eng.update(1, (40, 0, 60, 50), {"helmet": ("missing", .9), "vest": ("unknown", 0)}, [sq], float(i)); alerts += a
    kinds = sorted(a.type for a in alerts)
    assert kinds == ["helmet", "zone"], kinds  # vest is 'unknown' -> uncertain, not a violation
    print("safety self-check ok")
