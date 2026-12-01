"""Unit II tensor-mathematics lab (NumPy + PyTorch tensors). Writes reports/unit2.json and reports/figures/u2_*.png."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from csm.data import FIGS, REPORTS, gray_features, load_crops
from csm.nn_numpy import sigmoid

rng = np.random.default_rng(42)


def numerical_grad(f, W, eps=1e-6):
    g = np.zeros_like(W)
    for i in np.ndindex(W.shape):
        o = W[i]; W[i] = o + eps; a = f(W); W[i] = o - eps; b = f(W); W[i] = o; g[i] = (a - b) / (2 * eps)
    return g


def lab():
    R = {}
    T = np.arange(24, dtype=float).reshape(2, 3, 4)  # tensor creation (rank 3)
    R["creation"] = {"shape": T.shape, "rank": T.ndim, "zeros": np.zeros((2, 2)).tolist(), "eye": np.eye(3).tolist()}
    R["reshape"] = {"(2,3,4)->(6,4)": T.reshape(6, 4).shape, "(2,3,4)->(4,6)": T.reshape(4, 6).shape, "flatten": T.ravel().shape,
                    "transpose(2,0,1)": T.transpose(2, 0, 1).shape}
    R["slicing"] = {"T[1]": T[1].tolist(), "T[:, 0, :]": T[:, 0, :].tolist(), "T[..., -1]": T[..., -1].tolist()}
    # broadcasting: (6,4) + (4,) and (6,1) * (1,4)
    A = T.reshape(6, 4); b = np.array([10., 20, 30, 40])
    R["broadcasting"] = {"(6,4)+(4,)": (A + b)[:2].tolist(), "(6,1)*(1,4) shape": (np.arange(6.)[:, None] * b[None]).shape}
    # inner products / matrix multiplication / einsum contraction
    u, v = rng.normal(size=5), rng.normal(size=5)
    M, N = rng.normal(size=(3, 4)), rng.normal(size=(4, 2))
    R["inner_product"] = {"u.v": float(u @ v), "einsum": float(np.einsum("i,i->", u, v)), "cosine": float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))}
    R["matmul"] = {"(3,4)@(4,2)": (M @ N).shape, "matches_einsum": bool(np.allclose(M @ N, np.einsum("ik,kj->ij", M, N))),
                   "batched (2,3,4)@(4,5)": (T @ rng.normal(size=(4, 5))).shape}
    # programmatic mathematical expression: y = sigmoid(Wx + b)^2, evaluated in NumPy and torch
    x = rng.normal(size=4); W = rng.normal(size=(3, 4)); bb = rng.normal(size=3)
    y_np = sigmoid(W @ x + bb) ** 2
    y_t = torch.sigmoid(torch.tensor(W) @ torch.tensor(x) + torch.tensor(bb)) ** 2
    R["expression"] = {"y=sigmoid(Wx+b)^2": y_np.tolist(), "numpy_equals_torch": bool(np.allclose(y_np, y_t.numpy()))}
    # gradients: L(W) = 0.5 * ||sigmoid(XW) - Y||^2 ; analytical vs numerical vs autograd
    X, Y, W2 = rng.normal(size=(8, 4)), rng.random((8, 3)), rng.normal(size=(4, 3))
    L = lambda W_: 0.5 * ((sigmoid(X @ W_) - Y) ** 2).sum()
    S = sigmoid(X @ W2); g_ana = X.T @ ((S - Y) * S * (1 - S))
    g_num = numerical_grad(L, W2.copy())
    Wt = torch.tensor(W2, requires_grad=True); (0.5 * ((torch.sigmoid(torch.tensor(X) @ Wt) - torch.tensor(Y)) ** 2).sum()).backward()
    rel = lambda a, b: float(np.abs(a - b).max() / (np.abs(a).max() + np.abs(b).max()))
    R["gradient_check"] = {"loss": "0.5*||sigmoid(XW)-Y||^2", "analytical_vs_numerical_rel_err": rel(g_ana, g_num),
                           "analytical_vs_autograd_rel_err": rel(g_ana, Wt.grad.numpy())}
    # SVD feature analysis / compression on real PPE crop features
    F = gray_features(load_crops("train")[0][:1000]); F = F - F.mean(0)
    U, s, Vt = np.linalg.svd(F, full_matrices=False)
    R["svd"] = {"matrix": F.shape, "rank_k_compression": {k: {"rel_error": float(np.linalg.norm(F - (U[:, :k] * s[:k]) @ Vt[:k]) / np.linalg.norm(F)),
                                                              "storage_ratio": round(k * (F.shape[0] + F.shape[1] + 1) / F.size, 3)} for k in (4, 16, 64)},
                "orthonormal_V": bool(np.allclose(Vt @ Vt.T, np.eye(len(s)), atol=1e-6))}
    # visualisations
    fig, ax = plt.subplots(1, 4, figsize=(12, 3))
    ax[0].imshow(A, cmap="Blues"); ax[0].set_title("A (6x4) = reshape(T)")
    ax[1].imshow(A + b, cmap="Blues"); ax[1].set_title("A + b  (b broadcast over rows)")
    ax[2].imshow(np.abs(g_ana - g_num), cmap="magma"); ax[2].set_title("|analytic - numeric| grad")
    ax[3].bar(range(1, 9), s[:8] / s[0]); ax[3].set_title("top singular values / s1")
    for a in ax[:3]:
        for (i, j), val in np.ndenumerate([A, A + b, np.abs(g_ana - g_num)][list(ax).index(a)]):
            a.text(j, i, f"{val:.0f}" if a is not ax[2] else f"{val:.0e}", ha="center", va="center", fontsize=6)
    plt.tight_layout(); plt.savefig(FIGS / "u2_tensor_ops.png", dpi=110); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].scatter(g_num.ravel(), g_ana.ravel()); ax[0].plot(*[[g_num.min(), g_num.max()]] * 2, "k--", lw=.8)
    ax[0].set_xlabel("numerical"); ax[0].set_ylabel("analytical"); ax[0].set_title("gradient agreement")
    ks = list(range(1, 65)); ax[1].plot(ks, [np.linalg.norm(F - (U[:, :k] * s[:k]) @ Vt[:k]) / np.linalg.norm(F) for k in ks])
    ax[1].set_title("SVD reconstruction error vs rank"); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(FIGS / "u2_gradients_svd.png", dpi=110); plt.close()
    return R


if __name__ == "__main__":
    R = lab()
    (REPORTS / "unit2.json").write_text(json.dumps(R, indent=1, default=str))
    print(json.dumps(R["gradient_check"], indent=1))
