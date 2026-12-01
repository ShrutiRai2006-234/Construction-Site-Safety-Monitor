"""Automated tests: from-scratch NN (Unit I), tensor gradients (Unit II), learning rules (Unit III),
safety rules, event metrics, detection evaluator, model shapes. Run: python -m pytest -q tests"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
import torch
from csm.detect_eval import evaluate, iou
from csm.events import event_metrics, persist, runs
from csm.models import CVAE, EventLSTM, PPENet, grad_cam
from csm.nn_numpy import ACTS, GATES, MLP, Optimizer, SigmoidNeuron, dsigmoid, gradient_check, sigmoid, train
from csm.safety import CameraHealth, RuleEngine, associate, zone_distance


# ---------- Unit I ----------
@pytest.mark.parametrize("gate,table", [("AND", [0, 0, 0, 1]), ("OR", [0, 1, 1, 1]), ("NAND", [1, 1, 1, 0])])
def test_mcculloch_pitts_gates(gate, table):
    assert [GATES[gate](x) for x in ([0, 0], [0, 1], [1, 0], [1, 1])] == table


def test_not_gate():
    assert GATES["NOT"]([0]) == 1 and GATES["NOT"]([1]) == 0


def test_sigmoid_and_derivative():
    z = np.linspace(-5, 5, 11); eps = 1e-6
    assert np.allclose(dsigmoid(z), (sigmoid(z + eps) - sigmoid(z - eps)) / (2 * eps), atol=1e-8)
    n = SigmoidNeuron([1.0, -2.0], 0.5); gw, gb = n.grad([1.0, 1.0])
    assert 0 < n([1.0, 1.0]) < 1 and np.isclose(gb, dsigmoid(-0.5))


@pytest.mark.parametrize("act", ["sigmoid", "tanh", "relu"])
@pytest.mark.parametrize("loss", ["ce", "mse"])
def test_mlp_gradient_check(act, loss):
    rng = np.random.default_rng(0); X = rng.normal(size=(20, 6)); y = rng.integers(0, 3, 20)
    m = MLP([6, 8, 3], act, "xavier", l2=1e-3, loss=loss, seed=1)
    assert gradient_check(m, X, y) < 1e-4


def _xor_run(kind, lr):
    rng = np.random.default_rng(0); X = rng.normal(size=(200, 2)); y = (X[:, 0] * X[:, 1] > 0).astype(int)
    m = MLP([2, 16, 2], "tanh", "xavier", seed=0); before = m.loss(m.forward(X), y)
    return before, train(m, X, y, X, y, Optimizer(kind, lr), epochs=40, batch=32)["train_loss"][-1]


@pytest.mark.parametrize("kind,lr", [("gd", 0.5), ("momentum", 0.05), ("nesterov", 0.05)])
def test_optimizers_reduce_loss(kind, lr):
    before, after = _xor_run(kind, lr)
    assert after < before * 0.7


def test_momentum_beats_plain_gd_at_same_lr():
    plain = _xor_run("gd", 0.05)[1]
    assert _xor_run("momentum", 0.05)[1] < plain and _xor_run("nesterov", 0.05)[1] < plain


def test_zero_init_symmetry():
    m = MLP([4, 5, 2], "tanh", "zero"); X = np.random.default_rng(0).normal(size=(10, 4)); y = np.zeros(10, int)
    m.forward(X, train=True); g = m.backward(y)
    assert np.allclose(g[0], 0)  # zero init: no gradient reaches the first layer -> cannot break symmetry


def test_step_activation_has_zero_gradient():
    assert np.all(ACTS["step"][1](np.linspace(-3, 3, 7)) == 0)


# ---------- Unit II ----------
def test_broadcast_and_inner_product():
    A = np.arange(24.).reshape(2, 3, 4)
    assert (A + np.ones(4)).shape == (2, 3, 4) and A.reshape(6, 4).shape == (6, 4)
    u, v = np.array([1., 2, 3]), np.array([4., 5, 6])
    assert u @ v == np.einsum("i,i->", u, v) == 32


def test_analytical_gradient_matches_autograd():
    rng = np.random.default_rng(0); X, Y, W = rng.normal(size=(5, 3)), rng.random((5, 2)), rng.normal(size=(3, 2))
    S = sigmoid(X @ W); g = X.T @ ((S - Y) * S * (1 - S))
    Wt = torch.tensor(W, requires_grad=True); (0.5 * ((torch.sigmoid(torch.tensor(X) @ Wt) - torch.tensor(Y)) ** 2).sum()).backward()
    assert np.allclose(g, Wt.grad.numpy())


def test_svd_reconstruction():
    M = np.random.default_rng(0).normal(size=(30, 10)); U, s, Vt = np.linalg.svd(M, full_matrices=False)
    assert np.allclose((U * s) @ Vt, M)


# ---------- Unit III ----------
def test_oja_converges_to_unit_norm_pc1():
    rng = np.random.default_rng(0); X = rng.multivariate_normal([0, 0], [[3, 1], [1, 1]], 3000); w = rng.normal(0, .1, 2)
    for x in X: y = w @ x; w += 0.005 * y * (x - y * w)
    pc1 = np.linalg.eigh(np.cov(X.T))[1][:, -1]
    assert abs(np.linalg.norm(w) - 1) < 0.05 and abs(w @ pc1) / np.linalg.norm(w) > 0.98


def test_hopfield_energy_never_increases():
    rng = np.random.default_rng(0); S = rng.choice([-1, 1], (2, 25)); W = S.T @ S / 25; np.fill_diagonal(W, 0)
    s = S[0].copy(); s[:5] *= -1; E = [-0.5 * s @ W @ s]
    for i in rng.permutation(25): s[i] = 1 if W[i] @ s >= 0 else -1; E.append(-0.5 * s @ W @ s)
    assert np.all(np.diff(E) <= 1e-9)


# ---------- safety, events, evaluation ----------
def test_ppe_association_and_unknown():
    r = associate([((0, 0, 100, 300), .9)], [((30, 0, 70, 40), "helmet", .8)])
    assert r[0]["helmet"][0] == "present" and r[0]["vest"][0] == "unknown"


def test_occluded_worker_is_uncertain_not_violation():
    eng = RuleEngine({"window_frames": 6})
    for t in range(10): s, a = eng.update(1, (0, 0, 10, 30), {"helmet": ("unknown", 0), "vest": ("unknown", 0)}, [], float(t))
    assert s["helmet"] == "uncertain" and not eng.alerts


def test_zone_entry_needs_persistence_and_cooldown():
    sq = [(0, 0), (100, 0), (100, 100), (0, 100)]; eng = RuleEngine({"zone_persistence_frames": 3, "cooldown_s": 100})
    ok = {"helmet": ("present", .9), "vest": ("present", .9)}
    for t in range(2): eng.update(1, (40, 0, 60, 50), ok, [sq], float(t))
    assert not eng.alerts
    eng.update(1, (40, 0, 60, 50), ok, [sq], 2.0); assert [a.type for a in eng.alerts] == ["zone"]
    for t in range(3, 6): eng.update(1, (300, 0, 320, 50), ok, [sq], float(t))  # leave
    for t in range(6, 10): eng.update(1, (40, 0, 60, 50), ok, [sq], float(t))  # re-enter within cooldown
    assert len(eng.alerts) == 1
    assert zone_distance(sq, (50, 50)) > 0


def test_camera_health_flags_dark_and_frozen():
    h = CameraHealth(frozen_frames=3); dark = np.zeros((240, 320, 3), np.uint8)
    for _ in range(4): r = h.check(dark)
    assert "low light" in r["issues"] and "frozen frame" in r["issues"] and h.check(None)["status"] == "disconnected"


def test_event_metrics():
    assert runs([0, 1, 1, 0, 1]) == [(1, 3), (4, 5)] and persist([1, 1, 1], 2).tolist() == [False, True, True]
    m = event_metrics([np.array([0] * 20 + [1] * 5 + [0] * 30, bool)], [np.array([0] * 22 + [1] * 3 + [0] * 25 + [1] * 2 + [0] * 3, bool)])
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 0) and m["mean_delay_s"] == 0.2


def test_detection_evaluator():
    assert np.isclose(iou(np.array([[0, 0, 10, 10.]]), np.array([[5, 0, 15, 10.]]))[0, 0], 1 / 3)
    g = [{"boxes": np.array([[0, 0, 10, 10.]]), "labels": np.array([0])}]
    perfect = [{"boxes": np.array([[0, 0, 10, 10.]]), "labels": np.array([0]), "scores": np.array([.9])}]
    miss = [{"boxes": np.array([[50, 50, 60, 60.]]), "labels": np.array([0]), "scores": np.array([.9])}]
    assert evaluate(perfect, g, 1)["mAP50_95"] == 1.0 and evaluate(miss, g, 1)["mAP50"] == 0.0


# ---------- model shapes ----------
def test_model_shapes_and_gradcam():
    m = PPENet(); x = torch.randn(2, 3, 64, 64); assert m(x).shape == (2, 4)
    cam, c, p = grad_cam(m, x[:1]); assert cam.shape == (64, 64) and 0 <= p <= 1
    v = CVAE(); r, mu, lv = v(x.tanh(), torch.tensor([0, 3])); assert r.shape == x.shape and mu.shape == (2, 16)
    o, _ = EventLSTM(10)(torch.randn(2, 7, 10)); assert o.shape == (2, 7)
