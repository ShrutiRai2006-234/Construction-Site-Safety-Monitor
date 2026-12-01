"""From-scratch neural-network fundamentals in NumPy (Unit I): no autograd, no framework.
McCulloch-Pitts neuron, sigmoid neuron, MLP with manual backprop, BGD/SGD/Momentum/Nesterov, gradient check."""
import numpy as np


class McCullochPitts:
    """Binary threshold unit: fires (1) when sum(w_i * x_i) >= threshold. Negative weight = inhibitory input."""
    def __init__(self, weights, threshold):
        self.w, self.t = np.asarray(weights), threshold

    def __call__(self, x):
        return int(np.dot(self.w, x) >= self.t)


GATES = {"AND": McCullochPitts([1, 1], 2), "OR": McCullochPitts([1, 1], 1),
         "NAND": McCullochPitts([-1, -1], -1), "NOT": McCullochPitts([-1], 0)}


def sigmoid(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
def dsigmoid(z): s = sigmoid(z); return s * (1 - s)


class SigmoidNeuron:
    def __init__(self, w, b): self.w, self.b = np.asarray(w, float), float(b)
    def __call__(self, x): return sigmoid(np.dot(self.w, x) + self.b)
    def grad(self, x):  # d out / d (w, b)
        d = dsigmoid(np.dot(self.w, x) + self.b); return d * np.asarray(x, float), d


ACTS = {
    "sigmoid": (sigmoid, dsigmoid),
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
    "relu": (lambda z: np.maximum(z, 0), lambda z: (z > 0).astype(float)),
    "step": (lambda z: (z >= 0).astype(float), lambda z: np.zeros_like(z)),  # zero gradient: cannot be trained by backprop
}


def init_weights(fan_in, fan_out, scheme, rng):
    if scheme == "zero": return np.zeros((fan_in, fan_out))
    if scheme == "small": return rng.normal(0, 0.01, (fan_in, fan_out))
    if scheme == "xavier": return rng.normal(0, np.sqrt(2.0 / (fan_in + fan_out)), (fan_in, fan_out))
    if scheme == "he": return rng.normal(0, np.sqrt(2.0 / fan_in), (fan_in, fan_out))
    raise ValueError(scheme)


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


class MLP:
    """Fully connected net, rows = samples. Hidden activation configurable, softmax output.
    Parameters (learned): W, b. Hyperparameters (chosen): sizes, act, init, lr, l2, dropout, batch, optimizer."""
    def __init__(self, sizes, act="relu", init="he", l2=0.0, dropout=0.0, loss="ce", seed=0):
        self.rng = np.random.default_rng(seed)
        self.W = [init_weights(a, b, init, self.rng) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.act, self.l2, self.dropout, self.loss_kind = act, l2, dropout, loss

    @property
    def params(self): return self.W + self.b
    def n_params(self): return sum(p.size for p in self.params)

    def forward(self, X, train=False):
        f, _ = ACTS[self.act]
        self.cache = [(None, X, None)]
        A = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            Z = A @ W + b
            if i == len(self.W) - 1:
                A = softmax(Z); self.cache.append((Z, A, None)); break
            A = f(Z); mask = None
            if train and self.dropout > 0:  # inverted dropout
                mask = (self.rng.random(A.shape) >= self.dropout) / (1 - self.dropout); A = A * mask
            self.cache.append((Z, A, mask))
        return A

    def loss(self, P, y):
        n = len(y); Y = np.eye(P.shape[1])[y]
        data = -np.log(P[np.arange(n), y] + 1e-12).mean() if self.loss_kind == "ce" else ((P - Y) ** 2).sum(1).mean()
        return data + 0.5 * self.l2 * sum((W ** 2).sum() for W in self.W)

    def backward(self, y):
        _, df = ACTS[self.act]
        P = self.cache[-1][1]; n = len(y); Y = np.eye(P.shape[1])[y]
        if self.loss_kind == "ce":
            dZ = (P - Y) / n
        else:  # MSE through softmax Jacobian
            G = 2 * (P - Y) / n; dZ = P * (G - (G * P).sum(1, keepdims=True))
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            A_prev = self.cache[i][1]
            gW[i] = A_prev.T @ dZ + self.l2 * self.W[i]; gb[i] = dZ.sum(0)
            if i > 0:
                Zp, _, mask = self.cache[i]
                dA = dZ @ self.W[i].T
                if mask is not None: dA = dA * mask
                dZ = dA * df(Zp)
        return gW + gb

    def predict(self, X): return self.forward(X).argmax(1)


class Optimizer:
    """kind: 'gd' (plain update; batch GD or SGD depending on batch size), 'momentum', 'nesterov'."""
    def __init__(self, kind="gd", lr=0.1, mu=0.9):
        self.kind, self.lr, self.mu, self.v = kind, lr, mu, None

    def step(self, model, X, y):
        params = model.params
        if self.v is None: self.v = [np.zeros_like(p) for p in params]
        if self.kind == "nesterov":  # gradient evaluated at look-ahead point w + mu*v
            for p, v in zip(params, self.v): p += self.mu * v
        P = model.forward(X, train=True); L = model.loss(P, y); grads = model.backward(y)
        if self.kind == "nesterov":
            for p, v in zip(params, self.v): p -= self.mu * v
        for p, v, g in zip(params, self.v, grads):
            if self.kind == "gd":
                p -= self.lr * g
            else:
                v *= self.mu; v -= self.lr * g; p += v
        return L


def train(model, X, y, Xv, yv, opt, epochs=30, batch=64, seed=0, augment=None):
    """batch=len(X) -> batch GD, batch=1 -> pure SGD. Returns history dict."""
    rng = np.random.default_rng(seed); h = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc")}
    for _ in range(epochs):
        idx = rng.permutation(len(X))
        for s in range(0, len(X), batch):
            b = idx[s:s + batch]; xb = X[b]
            if augment: xb = augment(xb, rng)
            opt.step(model, xb, y[b])
        for split, (A, B) in (("train", (X, y)), ("val", (Xv, yv))):
            P = model.forward(A); h[f"{split}_loss"].append(float(model.loss(P, B)))
            h[f"{split}_acc"].append(float((P.argmax(1) == B).mean()))
    return h


def gradient_check(model, X, y, eps=1e-5, n_checks=30, seed=0):
    """Max relative error between analytical (backprop) and central-difference gradients."""
    rng = np.random.default_rng(seed)
    drop, model.dropout = model.dropout, 0.0
    model.forward(X, train=True); grads = model.backward(y); worst = 0.0
    for _ in range(n_checks):
        k = rng.integers(len(model.params)); p = model.params[k]; i = tuple(rng.integers(s) for s in p.shape)
        old = p[i]
        p[i] = old + eps; lp = model.loss(model.forward(X), y)
        p[i] = old - eps; lm = model.loss(model.forward(X), y)
        p[i] = old
        num, ana = (lp - lm) / (2 * eps), grads[k][i]
        worst = max(worst, abs(num - ana) / max(1e-8, abs(num) + abs(ana)))
    model.dropout = drop
    return worst
