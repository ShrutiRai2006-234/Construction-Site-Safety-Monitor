"""Train the ResNet-style PPE crop classifier + BN/dropout/augmentation ablations, Grad-CAM deletion test.
Writes models/ppe_classifier.pt, reports/classifier.json, reports/figures/cls_*.png."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from csm.data import CROP_NAMES, FIGS, MODELS, REPORTS, load_crops
from csm.models import PPENet, grad_cam, preprocess

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(6)


def augment(x):
    flip = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    return (x * (0.75 + 0.5 * torch.rand(len(x), 1, 1, 1, device=x.device))).clamp(-1, 1)  # brightness jitter


def metrics(y, p, k=4):
    cm = np.zeros((k, k), int)
    for a, b in zip(y, p): cm[a, b] += 1
    prec = cm.diagonal() / np.maximum(cm.sum(0), 1); rec = cm.diagonal() / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return {"accuracy": float(cm.diagonal().sum() / cm.sum()), "macro_f1": float(f1.mean()),
            "precision": dict(zip(CROP_NAMES, prec.round(4).tolist())), "recall": dict(zip(CROP_NAMES, rec.round(4).tolist())),
            "confusion_matrix": cm.tolist()}


def predict(model, X, bs=512):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs): out.append(model(preprocess(X[i:i + bs].to(DEV))).softmax(1).cpu())
    return torch.cat(out)


def fit(Xtr, ytr, Xva, yva, bn=True, dropout=0.3, aug=True, epochs=15, seed=42, sampler_weights=None):
    torch.manual_seed(seed); np.random.seed(seed)
    m = PPENet(bn=bn, dropout=dropout).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * ((len(Xtr) + 63) // 64))
    Xg, yg = Xtr.to(DEV), ytr.to(DEV); hist = []; best = (-1, None)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        m.train()
        idx = (torch.multinomial(sampler_weights, len(Xtr), True, generator=g) if sampler_weights is not None
               else torch.randperm(len(Xtr), generator=g))
        for s in range(0, len(idx), 64):
            b = idx[s:s + 64].to(DEV); x = preprocess(Xg[b]) if Xg.dtype == torch.uint8 else Xg[b]
            if aug: x = augment(x)
            loss = F.cross_entropy(m(x), yg[b]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        va = metrics(yva.numpy(), predict(m, Xva).argmax(1).numpy())
        hist.append({"epoch": ep + 1, "train_loss": loss.item(), "val_acc": va["accuracy"], "val_macro_f1": va["macro_f1"]})
        if va["macro_f1"] > best[0]: best = (va["macro_f1"], {k: v.clone() for k, v in m.state_dict().items()})
    m.load_state_dict(best[1])  # model selection on validation macro-F1 only
    return m, hist


def deletion_test(model, X, y, n=100):
    """Faithfulness: zero out the top-20% Grad-CAM pixels vs 20% random pixels; a faithful map drops confidence more."""
    drops_cam, drops_rand = [], []
    rng = np.random.default_rng(0)
    for i in rng.choice(len(X), n, replace=False):
        x = preprocess(X[i:i + 1].to(DEV)).requires_grad_(False)
        cam, c, p = grad_cam(model, x)
        k = int(0.2 * cam.numel()); top = cam.flatten().topk(k).indices
        rnd = torch.tensor(rng.choice(cam.numel(), k, replace=False), device=DEV)
        for idx, store in ((top, drops_cam), (rnd, drops_rand)):
            xm = x.clone().view(1, 3, -1); xm[:, :, idx] = 0
            with torch.no_grad(): store.append(p - float(model(xm.view_as(x)).softmax(1)[0, c]))
    return {"mean_conf_drop_gradcam_top20": float(np.mean(drops_cam)), "mean_conf_drop_random20": float(np.mean(drops_rand)), "n": n}


def main():
    (Xtr, ytr), (Xva, yva), (Xte, yte) = [map(torch.from_numpy, load_crops(s)) for s in ("train", "val", "test")]
    R = {"device": DEV, "classes": CROP_NAMES, "train_counts": np.bincount(ytr.numpy(), minlength=4).tolist(), "ablations": {}}
    for name, kw in {"full (BN+dropout+aug)": {}, "no BatchNorm": {"bn": False}, "no dropout": {"dropout": 0.0},
                     "no augmentation": {"aug": False}}.items():
        t = time.time(); m, hist = fit(Xtr, ytr, Xva, yva, **kw)
        te = metrics(yte.numpy(), predict(m, Xte).argmax(1).numpy())
        R["ablations"][name] = {"test_accuracy": te["accuracy"], "test_macro_f1": te["macro_f1"], "best_val_macro_f1": max(h["val_macro_f1"] for h in hist),
                                "seconds": round(time.time() - t, 1), "history": hist}
        print(f"{name:24s} test acc={te['accuracy']:.3f} macroF1={te['macro_f1']:.3f}")
        if name.startswith("full"): main_model, R["test"] = m, te
    torch.save(main_model.state_dict(), MODELS / "ppe_classifier.pt")
    R["gradcam_deletion_test"] = deletion_test(main_model, Xte, yte)
    # latency
    x = preprocess(Xte[:1].to(DEV)); main_model.eval()
    with torch.no_grad():
        for _ in range(10): main_model(x)
        if DEV == "cuda": torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(200): main_model(x)
        if DEV == "cuda": torch.cuda.synchronize()
    R["latency_ms_per_crop"] = (time.perf_counter() - t) / 200 * 1000
    R["n_params"] = sum(p.numel() for p in main_model.parameters())
    (REPORTS / "classifier.json").write_text(json.dumps(R, indent=1))

    cm = np.array(R["test"]["confusion_matrix"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].imshow(cm, cmap="Blues"); ax[0].set_xticks(range(4), CROP_NAMES, rotation=30); ax[0].set_yticks(range(4), CROP_NAMES)
    for (i, j), v in np.ndenumerate(cm): ax[0].text(j, i, v, ha="center", va="center")
    ax[0].set_title("test confusion matrix"); ax[0].set_xlabel("predicted"); ax[0].set_ylabel("true")
    for n, a in R["ablations"].items(): ax[1].plot([h["val_macro_f1"] for h in a["history"]], label=n)
    ax[1].set_title("validation macro-F1 (ablations)"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(FIGS / "cls_confusion_ablation.png", dpi=110); plt.close()
    fig, ax = plt.subplots(2, 6, figsize=(12, 4.4))
    for j, i in enumerate(np.random.default_rng(1).choice(len(Xte), 6, replace=False)):
        x = preprocess(Xte[i:i + 1].to(DEV)); cam, c, p = grad_cam(main_model, x)
        img = Xte[i].permute(1, 2, 0).numpy(); ax[0, j].imshow(img); ax[0, j].set_title(f"true {CROP_NAMES[yte[i]]}", fontsize=8)
        ax[1, j].imshow(img); ax[1, j].imshow(cam.cpu(), cmap="jet", alpha=.45); ax[1, j].set_title(f"pred {CROP_NAMES[c]} {p:.2f}", fontsize=8)
    [a.axis("off") for a in ax.ravel()]; plt.tight_layout(); plt.savefig(FIGS / "cls_gradcam.png", dpi=110); plt.close()
    print(json.dumps({"test": {k: R["test"][k] for k in ("accuracy", "macro_f1")}, "deletion": R["gradcam_deletion_test"]}, indent=1))


if __name__ == "__main__":
    main()
