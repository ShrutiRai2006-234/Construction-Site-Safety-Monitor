"""Unit III learning rules + convolution visualisation. Writes reports/unit3.json and reports/figures/u3_*.png.
Hebbian / Oja (modified Hebbian) / competitive / error-correction (delta rule) / Hopfield energy + Boltzmann sampling.
2D convolution on a real PPE crop; 3D convolution on a short stack of frames (educational, not a trained 3D CNN)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from csm.data import FIGS, REPORTS, load_crops

rng = np.random.default_rng(42)
R = {}


def hebbian_vs_oja():
    C = np.array([[3, 1.2], [1.2, 1]]); X = rng.multivariate_normal([0, 0], C, 2000)
    pc1 = np.linalg.eigh(np.cov(X.T))[1][:, -1]
    w_h, w_o, eta, norms_h, norms_o = rng.normal(0, .1, 2), rng.normal(0, .1, 2), 0.005, [], []
    for x in X:
        y = w_h @ x; w_h = w_h + eta * y * x                  # plain Hebb: dw = eta*y*x  (unbounded growth)
        y = w_o @ x; w_o = w_o + eta * y * (x - y * w_o)      # Oja: Hebb + decay term -> unit norm, converges to PC1
        norms_h.append(np.linalg.norm(w_h)); norms_o.append(np.linalg.norm(w_o))
    cos = lambda w: float(abs(w @ pc1) / np.linalg.norm(w))
    R["hebbian"] = {"final_norm": norms_h[-1], "cos_to_pc1": cos(w_h), "behaviour": "weight norm grows without bound"}
    R["oja_modified_hebbian"] = {"final_norm": norms_o[-1], "cos_to_pc1": cos(w_o), "behaviour": "norm -> 1, direction -> first principal component"}
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].semilogy(norms_h, label="Hebbian"); ax[0].semilogy(norms_o, label="Oja"); ax[0].legend(); ax[0].set_title("|w| over updates")
    ax[1].scatter(*X[:500].T, s=3, alpha=.4);
    for w, c, l in ((w_o, "r", "Oja w"), (pc1, "k", "PC1")): ax[1].arrow(0, 0, *(2 * w / np.linalg.norm(w)), color=c, width=.03, label=l)
    ax[1].legend(); ax[1].set_title("Oja converges to PC1"); plt.tight_layout(); plt.savefig(FIGS / "u3_hebbian_oja.png", dpi=110); plt.close()


def competitive():
    centers = np.array([[0, 0], [4, 4], [0, 5], [5, 0]])
    X = np.concatenate([c + rng.normal(0, .7, (250, 2)) for c in centers]); rng.shuffle(X)
    W = X[rng.choice(len(X), 4, replace=False)].copy(); err = []
    for ep in range(10):
        for x in X:
            k = np.argmin(((W - x) ** 2).sum(1)); W[k] += 0.05 * (x - W[k])   # winner-take-all: only the winner learns
        err.append(float(np.mean(np.min(((X[:, None] - W[None]) ** 2).sum(2), 1))))
    R["competitive"] = {"prototypes": W.round(2).tolist(), "quantisation_error_per_epoch": err, "behaviour": "unsupervised clustering"}
    plt.figure(figsize=(4, 3.6)); a = np.argmin(((X[:, None] - W[None]) ** 2).sum(2), 1)
    plt.scatter(*X.T, c=a, s=4, cmap="tab10"); plt.scatter(*W.T, c="k", marker="X", s=120); plt.title("competitive learning")
    plt.tight_layout(); plt.savefig(FIGS / "u3_competitive.png", dpi=110); plt.close()


def error_correction():
    X = rng.normal(size=(400, 2)); y = (X @ [1.5, -1] + .3 > 0).astype(float); Xb = np.c_[X, np.ones(len(X))]
    w = np.zeros(3); errs = []
    for ep in range(20):
        e = 0
        for xi, ti in zip(Xb, y):
            out = float(w @ xi >= 0); w += 0.1 * (ti - out) * xi; e += out != ti   # perceptron / delta: learns from error
        errs.append(int(e))
    R["error_correction"] = {"errors_per_epoch": errs, "final_weights": w.round(3).tolist(), "behaviour": "supervised; updates only on error"}


def hopfield_boltzmann():
    # three 8x8 binary glyphs: a 'helmet' dome, a 'vest' V and a warning X
    P = np.zeros((3, 8, 8))
    yy, xx = np.mgrid[:8, :8]
    P[0] = ((yy - 6) ** 2 + (xx - 3.5) ** 2 < 14) & (yy < 6)
    P[1] = (np.abs(xx - 3.5) <= (yy * .5)) | (yy > 5)
    P[2] = (xx == yy) | (xx == 7 - yy)
    S = P.reshape(3, -1) * 2 - 1; n = S.shape[1]
    W = (S.T @ S) / n; np.fill_diagonal(W, 0)  # Hebbian storage
    E = lambda s: float(-0.5 * s @ W @ s)
    probe = S[0].copy(); flip = rng.choice(n, 14, replace=False); probe[flip] *= -1
    s, energies = probe.copy(), [E(probe)]
    for _ in range(5):
        for i in rng.permutation(n): s[i] = 1 if W[i] @ s >= 0 else -1; energies.append(E(s))
    # Boltzmann machine dynamics: stochastic units with annealed temperature T
    b, bE, T = probe.copy(), [E(probe)], 2.0
    for sweep in range(40):
        for i in rng.permutation(n):
            b[i] = 1 if rng.random() < 1 / (1 + np.exp(-2 * (W[i] @ b) / T)) else -1
        bE.append(E(b)); T = max(0.05, T * 0.88)
    R["hopfield_energy"] = {"start_energy": energies[0], "final_energy": energies[-1], "recall_overlap": float(s @ S[0] / n),
                            "energy_monotone_nonincreasing": bool(np.all(np.diff(energies) <= 1e-9))}
    R["boltzmann_annealing"] = {"final_energy": bE[-1], "recall_overlap": float(b @ S[0] / n),
                                "behaviour": "stochastic; can climb energy at high T, settles as T anneals"}
    fig, ax = plt.subplots(1, 5, figsize=(12, 2.6))
    for a, img, t in zip(ax[:3], (S[0], probe, s), ("stored", "noisy probe", "recalled")): a.imshow(img.reshape(8, 8), cmap="gray"); a.set_title(t); a.axis("off")
    ax[3].plot(energies); ax[3].set_title("Hopfield energy"); ax[4].plot(bE); ax[4].set_title("Boltzmann (annealed)")
    plt.tight_layout(); plt.savefig(FIGS / "u3_energy.png", dpi=110); plt.close()


def conv2d(img, k):
    kh, kw = k.shape; H, W = img.shape
    return np.array([[(img[i:i + kh, j:j + kw] * k).sum() for j in range(W - kw + 1)] for i in range(H - kh + 1)])


def conv3d(vol, k):
    d, h, w = k.shape; D, H, W = vol.shape
    return np.array([[[(vol[t:t + d, i:i + h, j:j + w] * k).sum() for j in range(W - w + 1)] for i in range(H - h + 1)] for t in range(D - d + 1)])


def convolutions():
    X, y = load_crops("train"); img = X[np.where(y == 0)[0][5]].mean(0) / 255.0
    K = {"sobel_x": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]), "sobel_y": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]),
         "laplacian": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]]), "blur": np.ones((3, 3)) / 9}
    out = {n: conv2d(img, k) for n, k in K.items()}
    fig, ax = plt.subplots(1, 5, figsize=(12, 2.6)); ax[0].imshow(img, cmap="gray"); ax[0].set_title("helmet crop")
    for a, (n, o) in zip(ax[1:], out.items()): a.imshow(o, cmap="RdBu"); a.set_title(n)
    [a.axis("off") for a in ax]; plt.tight_layout(); plt.savefig(FIGS / "u3_conv2d.png", dpi=110); plt.close()
    # 3D: 5-frame clip of a crop shifting right by 2px/frame; temporal-difference kernel highlights motion
    vol = np.stack([np.roll(img, 2 * t, axis=1) for t in range(5)])
    k3 = np.zeros((2, 3, 3)); k3[0], k3[1] = -np.ones((3, 3)) / 9, np.ones((3, 3)) / 9
    o3 = conv3d(vol, k3)
    fig, ax = plt.subplots(1, 4, figsize=(10, 2.6))
    for t in range(4): ax[t].imshow(o3[t], cmap="RdBu"); ax[t].set_title(f"3D conv out t={t}"); ax[t].axis("off")
    plt.tight_layout(); plt.savefig(FIGS / "u3_conv3d.png", dpi=110); plt.close()
    R["convolution"] = {"conv2d_input": img.shape, "conv2d_output": out["sobel_x"].shape, "conv3d_input": vol.shape,
                        "conv3d_kernel": k3.shape, "conv3d_output": o3.shape,
                        "note": "valid convolution: out = in - k + 1 per axis; 3D adds a temporal axis (motion-sensitive)"}


if __name__ == "__main__":
    hebbian_vs_oja(); competitive(); error_correction(); hopfield_boltzmann(); convolutions()
    R["comparison"] = {"Hebbian": "unsupervised, correlation-driven, unstable without normalisation",
                       "Oja": "Hebbian + forgetting term, extracts principal component",
                       "Competitive": "unsupervised, winner-take-all prototypes (clustering)",
                       "Error-correction": "supervised, weight change proportional to output error (perceptron/delta/backprop)",
                       "Boltzmann/energy": "network relaxes to low-energy states; stochastic units at temperature T"}
    (REPORTS / "unit3.json").write_text(json.dumps(R, indent=1, default=str))
    print(json.dumps({k: v for k, v in R.items() if k in ("hebbian", "oja_modified_hebbian", "hopfield_energy", "boltzmann_annealing")}, indent=1))
