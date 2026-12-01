"""Conditional VAE on PPE crops + rare-class augmentation experiment.
Compares classifier trained on (1) original, (2) class-balanced sampling, (3) balanced + CVAE synthetic minority crops.
Synthetic images are ONLY added to training; val/test are untouched real crops.
Writes models/ppe_cvae.pt, reports/vae.json, reports/figures/vae_*.png."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from csm.data import CROP_NAMES, FIGS, MODELS, REPORTS, load_crops
from csm.models import CVAE, preprocess, vae_loss
from tools.train_classifier import DEV, fit, metrics, predict

torch.manual_seed(42)
(Xtr, ytr), (Xva, yva), (Xte, yte) = [map(torch.from_numpy, load_crops(s)) for s in ("train", "val", "test")]
vae = CVAE().to(DEV); opt = torch.optim.Adam(vae.parameters(), 1e-3); hist = []
Xg, yg = preprocess(Xtr).to(DEV), ytr.to(DEV)
EPOCHS = 60
for ep in range(EPOCHS):
    vae.train(); beta = min(1.0, (ep + 1) / 15)  # KL warm-up
    for b in torch.randperm(len(Xg), device=DEV).split(128):
        rec, mu, lv = vae(Xg[b], yg[b]); loss, r, kl = vae_loss(rec, Xg[b], mu, lv, beta)
        opt.zero_grad(); loss.backward(); opt.step()
    vae.eval()
    with torch.no_grad():
        xv = preprocess(Xva).to(DEV); rec, mu, lv = vae(xv, yva.to(DEV)); _, r, kl = vae_loss(rec, xv, mu, lv)
    hist.append({"epoch": ep + 1, "val_recon": r.item(), "val_kl": kl.item()})
    if ep % 10 == 0: print(hist[-1], flush=True)
torch.save(vae.state_dict(), MODELS / "ppe_cvae.pt")

# latent space (2-D PCA of posterior means on real validation crops)
with torch.no_grad(): mu = vae.encode(preprocess(Xva).to(DEV), yva.to(DEV))[0].cpu().numpy()
mu_c = mu - mu.mean(0); _, _, Vt = np.linalg.svd(mu_c, full_matrices=False); Z2 = mu_c @ Vt[:2].T
plt.figure(figsize=(5, 4))
for c, n in enumerate(CROP_NAMES): plt.scatter(*Z2[yva.numpy() == c].T, s=5, label=n)
plt.legend(); plt.title("CVAE latent space (PCA of mu, val)"); plt.tight_layout(); plt.savefig(FIGS / "vae_latent.png", dpi=110); plt.close()
with torch.no_grad():
    zs = torch.randn(8, vae.z, device=DEV)
    grid = torch.cat([vae.decode(zs, torch.full((8,), c, device=DEV)) for c in range(4)])
    recon = vae(preprocess(Xva[:8]).to(DEV), yva[:8].to(DEV))[0]
to_img = lambda t: ((t.clamp(-1, 1) + 1) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()
fig, ax = plt.subplots(6, 8, figsize=(10, 7.6))
rows = [("real", to_img(preprocess(Xva[:8])))] + [("recon", to_img(recon))] + [(f"gen {n}", to_img(grid[c * 8:(c + 1) * 8])) for c, n in enumerate(CROP_NAMES)]
for r, (t, ims) in enumerate(rows):
    for j in range(8): ax[r, j].imshow(ims[j]); ax[r, j].axis("off")
    ax[r, 0].set_title(t, fontsize=8, loc="left")
plt.tight_layout(); plt.savefig(FIGS / "vae_samples.png", dpi=110); plt.close()

# augmentation experiment
counts = np.bincount(ytr.numpy(), minlength=4); target = counts.max()
synth_X, synth_y = [], []
with torch.no_grad():
    for c in (1, 3):  # minority classes: no_helmet, no_vest
        n = int(target - counts[c]); y = torch.full((n,), c, device=DEV)
        synth_X.append(torch.from_numpy(to_img(vae.decode(torch.randn(n, vae.z, device=DEV), y))).permute(0, 3, 1, 2)); synth_y.append(y.cpu())
Xaug, yaug = torch.cat([Xtr] + synth_X), torch.cat([ytr] + synth_y)
balanced_w = torch.tensor(1.0 / counts, dtype=torch.float)[ytr]
res = {}
for name, (X, y, w) in {"original": (Xtr, ytr, None), "class-balanced": (Xtr, ytr, balanced_w),
                        "class-balanced + CVAE synthetic": (Xaug, yaug, None)}.items():
    m, _ = fit(X, y, Xva, yva, epochs=15, sampler_weights=w)
    t = metrics(yte.numpy(), predict(m, Xte).argmax(1).numpy())
    res[name] = {"train_size": len(X), "test_accuracy": t["accuracy"], "test_macro_f1": t["macro_f1"], "test_recall": t["recall"]}
    print(name, res[name], flush=True)
(REPORTS / "vae.json").write_text(json.dumps({"latent_dim": vae.z, "epochs": EPOCHS, "history": hist, "train_counts": counts.tolist(),
                                              "synthetic_added": {CROP_NAMES[c]: int(target - counts[c]) for c in (1, 3)},
                                              "augmentation_experiment": res,
                                              "note": "synthetic crops used for training only; evaluated on real held-out test crops"}, indent=1))
