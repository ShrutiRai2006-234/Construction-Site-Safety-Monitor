"""Train the 2-layer LSTM unsafe-event (zone-entry forecast) model vs threshold and moving-average baselines.
DATA IS SIMULATED (see csm/events.py). Sequence-level splits with separate seeds (analogue of recording-level splits).
Writes models/event_lstm.pt, reports/lstm.json, reports/figures/lstm_*.png."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from csm.data import FIGS, MODELS, REPORTS
from csm.events import FEATS, FPS, HORIZON, alert_methods, event_metrics, simulate
from csm.models import EventLSTM

torch.manual_seed(42)
Xtr, Ytr = simulate(600, seed=1); Xva, Yva = simulate(150, seed=2); Xte, Yte = simulate(200, seed=3)
inside_te = Xte[:, :, FEATS.index("inside")] > 0.5
m = EventLSTM(len(FEATS)); opt = torch.optim.Adam(m.parameters(), 3e-3)
tX, tY, vX = map(torch.from_numpy, (Xtr, Ytr, Xva))
hist, best = [], (1e9, None)
for ep in range(40):
    m.train()
    for b in torch.randperm(len(tX)).split(32):
        loss = F.binary_cross_entropy_with_logits(m(tX[b])[0], tY[b]); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad(): vl = float(F.binary_cross_entropy_with_logits(m(vX)[0], torch.from_numpy(Yva)))
    hist.append((loss.item(), vl))
    if vl < best[0]: best = (vl, {k: v.clone() for k, v in m.state_dict().items()})
m.load_state_dict(best[1]); torch.save(m.state_dict(), MODELS / "event_lstm.pt")

with torch.no_grad(): p_te = torch.sigmoid(m(torch.from_numpy(Xte))[0]).numpy()
zd = Xte[:, :, FEATS.index("zone_dist")]
methods = alert_methods(p_te, zd)
R = {"data": "SIMULATED worker trajectories (not real CCTV)", "fps": FPS, "horizon_frames": HORIZON, "features": FEATS,
     "splits": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)}, "best_val_bce": best[0],
     "frame_auc_proxy_acc": float(((p_te > .5) == (Yte > .5)).mean()),
     "results": {k: event_metrics(inside_te, v) for k, v in methods.items()}}
(REPORTS / "lstm.json").write_text(json.dumps(R, indent=1))
for k, v in R["results"].items():
    print(f"{k:38s} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} FA/h={v['false_alerts_per_hour']:.1f} delay={v['mean_delay_s']}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].plot([h[0] for h in hist], label="train"); ax[0].plot([h[1] for h in hist], label="val"); ax[0].set_title("LSTM BCE loss"); ax[0].legend()
i = int(np.argmax(inside_te.sum(1) > 0)); t = np.arange(Xte.shape[1]) / FPS
ax[1].plot(t, p_te[i], label="LSTM p(unsafe)"); ax[1].fill_between(t, 0, inside_te[i], alpha=.2, label="inside zone (GT)")
ax[1].plot(t, 1 / (1 + np.exp(-zd[i] * 20 - 2)), "--", lw=.8, label="proximity score"); ax[1].set_xlabel("s"); ax[1].legend(fontsize=7)
ax[1].set_title("test sequence (SIMULATED)"); plt.tight_layout(); plt.savefig(FIGS / "lstm_eval.png", dpi=110); plt.close()
