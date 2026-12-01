"""Unit I + Unit III ablations with the from-scratch NumPy MLP on real PPE crops (helmet/no_helmet/vest/no_vest).
Writes reports/unit1.json and reports/figures/u1_*.png."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from csm.data import FIGS, REPORTS, gray_features, load_crops
from csm.nn_numpy import ACTS, GATES, MLP, Optimizer, SigmoidNeuron, gradient_check, train

SEED = 42
R = {}


def fig(name, curves, title, ylabel="validation loss"):
    plt.figure(figsize=(6, 3.6))
    for k, v in curves.items(): plt.plot(v, label=k)
    plt.title(title); plt.xlabel("epoch"); plt.ylabel(ylabel); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(FIGS / f"u1_{name}.png", dpi=110); plt.close()


def run(name, X, y, Xv, yv, sizes=None, act="relu", init="he", l2=0, dropout=0, loss="ce", opt="momentum",
        lr=0.05, batch=64, epochs=25, augment=None):
    m = MLP(sizes or [X.shape[1], 64, 4], act, init, l2, dropout, loss, seed=SEED)
    t = time.time(); h = train(m, X, y, Xv, yv, Optimizer(opt, lr), epochs, batch, SEED, augment)
    h.update(final_val_acc=h["val_acc"][-1], final_train_acc=h["train_acc"][-1], seconds=round(time.time() - t, 2))
    print(f"{name:28s} train={h['final_train_acc']:.3f} val={h['final_val_acc']:.3f} ({h['seconds']}s)")
    return h


def hflip(xb, rng):  # 16x16 images flattened; flip half the batch horizontally
    xb = xb.copy(); m = rng.random(len(xb)) < 0.5
    xb[m] = xb[m].reshape(-1, 16, 16)[:, :, ::-1].reshape(m.sum(), -1); return xb


def main():
    # McCulloch-Pitts gates
    R["mcculloch_pitts"] = {g: {str(x): n(list(x) if g != "NOT" else [x[0]]) for x in ([0, 0], [0, 1], [1, 0], [1, 1])}
                            for g, n in GATES.items()}
    # Sigmoid neuron + activation comparison (step vs sigmoid vs tanh vs relu)
    n = SigmoidNeuron([0.8, -0.4], 0.1)
    R["sigmoid_neuron"] = {"x": [1.0, 2.0], "output": float(n([1.0, 2.0])), "grad_w": n.grad([1.0, 2.0])[0].tolist()}
    z = np.linspace(-6, 6, 200)
    fig_, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for k, (f, df) in ACTS.items(): ax[0].plot(z, f(z), label=k); ax[1].plot(z, df(z), label=k)
    ax[0].set_title("activation"); ax[1].set_title("derivative"); ax[0].legend(); [a.grid(alpha=.3) for a in ax]
    plt.tight_layout(); plt.savefig(FIGS / "u1_activations.png", dpi=110); plt.close()

    Xtr, ytr = load_crops("train"); Xva, yva = load_crops("val")
    Xtr, Xva = gray_features(Xtr), gray_features(Xva)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6  # statistics from train only
    Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
    R["data"] = {"train": len(Xtr), "val": len(Xva), "features": Xtr.shape[1], "source": "Construction-PPE crops 16x16 gray"}

    m = MLP([256, 32, 4], "tanh", "xavier", seed=SEED)
    R["gradient_check_max_rel_error"] = float(gradient_check(m, Xtr[:50], ytr[:50]))
    print("gradcheck", R["gradient_check_max_rel_error"])

    ex = {}
    ex["optimizers"] = {"Batch GD": run("batchGD", Xtr, ytr, Xva, yva, opt="gd", lr=0.5, batch=len(Xtr)),
                        "SGD (batch=1)": run("SGD", Xtr, ytr, Xva, yva, opt="gd", lr=0.002, batch=1, epochs=10),
                        "Mini-batch SGD": run("minibatch", Xtr, ytr, Xva, yva, opt="gd", lr=0.05),
                        "Momentum": run("momentum", Xtr, ytr, Xva, yva, opt="momentum", lr=0.01),
                        "Nesterov": run("nesterov", Xtr, ytr, Xva, yva, opt="nesterov", lr=0.01)}
    ex["initialization"] = {i: run(f"init_{i}", Xtr, ytr, Xva, yva, sizes=[256, 64, 64, 4], act="tanh", init=i, lr=0.01)
                            for i in ("zero", "small", "xavier", "he")}
    ex["activation"] = {a: run(f"act_{a}", Xtr, ytr, Xva, yva, act=a, init="xavier", lr=0.01) for a in ("sigmoid", "tanh", "relu")}
    ex["loss_function"] = {"cross-entropy": run("ce", Xtr, ytr, Xva, yva, lr=0.01),
                           "MSE": run("mse", Xtr, ytr, Xva, yva, loss="mse", lr=0.01)}
    ex["learning_rate"] = {f"lr={lr}": run(f"lr{lr}", Xtr, ytr, Xva, yva, lr=lr) for lr in (0.001, 0.01, 0.1, 0.5)}
    ex["batch_size"] = {f"batch={b}": run(f"b{b}", Xtr, ytr, Xva, yva, batch=b, lr=0.01) for b in (8, 32, 128, 512)}
    # Overfitting regime: small train subset, wide net. Compare regularisers.
    sub = np.random.default_rng(SEED).choice(len(Xtr), 300, replace=False)
    big = [256, 512, 4]
    ex["regularization"] = {k: run(f"reg_{k}", Xtr[sub], ytr[sub], Xva, yva, sizes=big, epochs=60, lr=0.01, **kw)
                            for k, kw in {"none": {}, "L2=1e-2": {"l2": 1e-2}, "dropout=0.5": {"dropout": .5},
                                          "L2+dropout": {"l2": 1e-2, "dropout": .5}}.items()}
    ex["augmentation"] = {"no augmentation": run("noaug", Xtr[sub], ytr[sub], Xva, yva, sizes=big, epochs=60, lr=0.01),
                          "horizontal flip": run("hflip", Xtr[sub], ytr[sub], Xva, yva, sizes=big, epochs=60, lr=0.01, augment=hflip)}
    for k, v in ex.items():
        fig(k, {n: h["val_loss"] for n, h in v.items()}, f"{k.replace('_', ' ')} (val loss)")
    fig("overfitting", {"train loss": ex["regularization"]["none"]["train_loss"], "val loss": ex["regularization"]["none"]["val_loss"],
                        "val loss (L2+dropout)": ex["regularization"]["L2+dropout"]["val_loss"]}, "overfitting on 300 samples", "loss")
    R["experiments"] = {k: {n: {kk: h[kk] for kk in ("final_train_acc", "final_val_acc", "seconds")} for n, h in v.items()} for k, v in ex.items()}

    # SVD feature analysis
    U, S, Vt = np.linalg.svd(Xtr, full_matrices=False)
    ev = (S ** 2) / (S ** 2).sum()
    R["svd"] = {"singular_values_top20": S[:20].round(3).tolist(), "components_for_90pct": int(np.searchsorted(ev.cumsum(), .9) + 1),
                "recon_rel_error": {k: float(np.linalg.norm(Xtr - (U[:, :k] * S[:k]) @ Vt[:k]) / np.linalg.norm(Xtr)) for k in (8, 16, 32, 64)}}
    k = R["svd"]["components_for_90pct"]
    R["svd"]["mlp_on_svd_features"] = {"k": k, **{kk: v for kk, v in run("svd_mlp", Xtr @ Vt[:k].T, ytr, Xva @ Vt[:k].T, yva, sizes=[k, 64, 4], lr=0.01).items() if kk.startswith("final")}}
    fig_, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].semilogy(S, "o-", ms=2); ax[0].set_title("singular values"); ax[1].plot(ev.cumsum()); ax[1].axhline(.9, ls="--", c="gray")
    ax[1].set_title("cumulative explained variance"); [a.grid(alpha=.3) for a in ax]; plt.tight_layout(); plt.savefig(FIGS / "u1_svd.png", dpi=110); plt.close()
    fig_, ax = plt.subplots(1, 8, figsize=(10, 1.6))
    for i in range(8): ax[i].imshow(Vt[i].reshape(16, 16), cmap="RdBu"); ax[i].axis("off"); ax[i].set_title(f"PC{i+1}", fontsize=8)
    plt.tight_layout(); plt.savefig(FIGS / "u1_eigen_crops.png", dpi=110); plt.close()

    R["parameters_vs_hyperparameters"] = {
        "parameters (learned)": {f"MLP {s}": MLP(s).n_params() for s in ([256, 64, 4], [256, 64, 64, 4], [256, 512, 4])},
        "hyperparameters (chosen)": ["layer sizes", "activation", "initialisation", "optimizer", "learning rate", "momentum mu",
                                     "batch size", "epochs", "L2 lambda", "dropout p", "loss function", "augmentation"]}
    (REPORTS / "unit1.json").write_text(json.dumps(R, indent=1))
    print("wrote reports/unit1.json")


if __name__ == "__main__":
    main()
