"""Temporal features, worker-trajectory simulator, and event-level metrics for the LSTM unsafe-event model.

IMPORTANT: no real annotated CCTV clips exist yet. The simulator generates SYNTHETIC worker tracks (kinematic
random walks, some goal-directed toward a restricted zone, flickering PPE detections). Results trained/evaluated on
it are labelled SIMULATED everywhere. Replace with tracks extracted from real, consented site recordings."""
import numpy as np

FPS = 10
HORIZON = 10  # frames (1 s) ahead: label = inside zone now or within HORIZON frames
FEATS = ["x", "y", "vx", "vy", "zone_dist", "inside", "helmet_missing", "vest_missing", "det_conf", "n_workers"]


def features(traj_xy, zone_dist, helmet_missing, vest_missing, conf, n_workers):
    """All inputs per frame, coordinates normalised to [0,1], zone_dist normalised (>0 inside)."""
    xy = np.asarray(traj_xy, np.float32); v = np.vstack([np.zeros((1, 2)), np.diff(xy, axis=0)]) * FPS
    zd = np.asarray(zone_dist, np.float32)
    return np.column_stack([xy, v, zd, (zd >= 0).astype(np.float32), helmet_missing, vest_missing, conf, n_workers]).astype(np.float32)


def _dist_rect(p, r):
    """Signed distance to axis-aligned rectangle r=(x1,y1,x2,y2); >0 inside."""
    dx = max(r[0] - p[0], 0, p[0] - r[2]); dy = max(r[1] - p[1], 0, p[1] - r[3])
    if dx == 0 and dy == 0: return min(p[0] - r[0], r[2] - p[0], p[1] - r[1], r[3] - p[1])
    return -np.hypot(dx, dy)


def simulate(n_seq, T=300, seed=0):
    rng = np.random.default_rng(seed); X, Y = [], []
    for _ in range(n_seq):
        w, h = rng.uniform(.15, .3, 2); x1, y1 = rng.uniform(.1, .9 - w), rng.uniform(.1, .9 - h); zone = (x1, y1, x1 + w, y1 + h)
        p = rng.uniform(0, 1, 2); vel = rng.normal(0, .01, 2); goal = rng.random() < .5
        tgt = np.array([rng.uniform(zone[0], zone[2]), rng.uniform(zone[1], zone[3])]) if goal else rng.uniform(0, 1, 2)
        t_go = rng.integers(0, T // 2)
        hm_rate, vm_rate = rng.choice([0, .7], p=[.7, .3]), rng.choice([0, .7], p=[.75, .25])
        n_w = rng.integers(1, 8); xy, zd, hm, vm, cf = [], [], [], [], []
        for t in range(T):
            pull = (tgt - p) * (.02 if t >= t_go else 0)
            vel = .85 * vel + pull + rng.normal(0, .004, 2); p = np.clip(p + vel, 0, 1)
            if rng.random() < .01: tgt = rng.uniform(0, 1, 2)  # change of mind
            xy.append(p.copy() + rng.normal(0, .003, 2)); zd.append(_dist_rect(p, zone))
            c = rng.uniform(.3, .95); cf.append(c)
            hm.append(float(rng.random() < hm_rate * c)); vm.append(float(rng.random() < vm_rate * c))
        inside = np.array(zd) >= 0
        y = np.array([inside[t:t + HORIZON + 1].any() for t in range(T)], np.float32)
        X.append(features(xy, np.array(zd) * 5, hm, vm, cf, [n_w / 10] * T)); Y.append(y)
    return np.stack(X), np.stack(Y)


def runs(mask):
    """Contiguous True runs -> list of (start, end_exclusive)."""
    m = np.r_[0, np.asarray(mask, int), 0]; d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def event_metrics(inside_seqs, alert_seqs, fps=FPS):
    """Event = contiguous inside-zone run. Alert segment = contiguous alert run.
    TP event if an alert segment overlaps [start-HORIZON, end). FP = alert segment overlapping no event window.
    Delay = first overlapping alert frame - event start (negative = early warning)."""
    tp = fn = fp = 0; delays = []; frames = 0
    for ins, al in zip(inside_seqs, alert_seqs):
        frames += len(ins); segs = runs(al); used = set(); ev = []
        for s, e in runs(ins):  # boundary jitter: visits separated by < HORIZON frames are one event
            if ev and s - ev[-1][1] < HORIZON: ev[-1] = (ev[-1][0], e)
            else: ev.append((s, e))
        for s, e in ev:
            hit = [(a, b) for a, b in segs if a < e and b > s - HORIZON]
            if hit: tp += 1; delays.append(min(a for a, _ in hit) - s); used.update(hit)
            else: fn += 1
        fp += sum(1 for sg in segs if sg not in used and not any(sg[0] < e and sg[1] > s - HORIZON for s, e in ev))
    P = tp / max(tp + fp, 1); Rc = tp / max(tp + fn, 1)
    return {"events": tp + fn, "tp": tp, "fp": fp, "fn": fn, "precision": P, "recall": Rc, "f1": 2 * P * Rc / max(P + Rc, 1e-9),
            "false_alerts_per_hour": fp / (frames / fps / 3600), "mean_delay_s": float(np.mean(delays)) / fps if delays else None}


def persist(mask, k=3):
    """Alert only after k consecutive positive frames."""
    out = np.zeros(len(mask), bool); c = 0
    for i, m in enumerate(mask):
        c = c + 1 if m else 0; out[i] = c >= k
    return out


def alert_methods(p, zd):
    """Per-frame alert masks of the LSTM and the two baselines. p: (N,T) LSTM probabilities, zd: (N,T) zone distance."""
    return {
        "LSTM (p>0.5, 3 frames)": [persist(q > .5) for q in p],
        "Threshold (inside, 3 frames)": [persist(z >= 0) for z in zd],
        "Moving average (proximity, 5 frames)": [persist(np.convolve(1 / (1 + np.exp(z * -20 - 2)), np.ones(5) / 5, "full")[:len(z)] > .5) for z in zd],
    }


if __name__ == "__main__":
    ins = [np.array([0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], bool)]
    al = [np.array([0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0], bool)]
    m = event_metrics(ins, al)
    assert (m["tp"], m["fn"], m["fp"]) == (2, 0, 0), m  # 2nd alert is within HORIZON before the last event
    assert runs([1, 1, 0, 1]) == [(0, 2), (3, 4)] and persist([1, 1, 1, 0], 3).tolist() == [False, False, True, False]
    print("events self-check ok")
