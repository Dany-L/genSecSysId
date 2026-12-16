"""train.fast_rollout: the compiled DRN rollout (sysid.models.fast_rollout) against the reference
rollout sysid.models.drn.simulate (autograd)."""

import copy

import numpy as np
import pytest
import torch

pytest.importorskip("numba")

from sysid.config import config_from_dict  # noqa: E402
from sysid.data import Split, Trajectories  # noqa: E402
from sysid.models import DirectDRN, drn, fast_rollout, simulate  # noqa: E402
from sysid.models.drn import rollout_mode  # noqa: E402
from sysid.models.fast_rollout import fast_simulate  # noqa: E402
from sysid.training.trainer import check_fast_rollout, fit  # noqa: E402

DT = torch.float64


def _random_drn(g, nx, nz, nu, ny, gain=0.95, b2=0.3, d21=2.0):
    """(A, B, B2, C, C2, D21) with ‖A‖₂ = gain; a large D21 keeps the dead zones busy."""
    A = torch.randn(nx, nx, generator=g, dtype=DT)
    A = gain * A / torch.linalg.matrix_norm(A, ord=2)
    return (A, torch.randn(nx, nu, generator=g, dtype=DT),
            torch.randn(nx, nz, generator=g, dtype=DT) * b2, torch.randn(ny, nx, generator=g, dtype=DT),
            torch.randn(nz, nx, generator=g, dtype=DT), torch.randn(nz, nu, generator=g, dtype=DT) * d21)


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-300))


def _dead_zone_active(mats, u, X):
    V = X[:, :-1] @ mats[4].T + u @ mats[5].T
    return V, float((V.abs() > 1).double().mean())


@pytest.mark.parametrize("seed", range(6))
def test_outputs_and_gradients_match_the_reference(seed):
    """y, X and the gradients w.r.t. every input (through y and X) agree up to rounding."""
    g = torch.Generator().manual_seed(seed)
    nx, nz, nu, ny, b, N = 1 + seed % 4, 2 + seed, 1 + seed % 3, 1 + seed % 2, 3, 40
    mats = _random_drn(g, nx, nz, nu, ny)
    u = torch.randn(b, N, nu, generator=g, dtype=DT)
    x0 = torch.randn(b, nx, generator=g, dtype=DT)
    gy = torch.randn(b, N, ny, generator=g, dtype=DT)
    gx = torch.randn(b, N + 1, nx, generator=g, dtype=DT)
    out = []
    for sim in (simulate, fast_simulate):
        inputs = [t.clone().requires_grad_(True) for t in (*mats, u, x0)]
        y, X = sim(*inputs)
        grads = torch.autograd.grad((y * gy).sum() + (X * gx).sum(), inputs)
        out.append((y.detach(), X.detach(), grads))
    (ya, Xa, ga), (yf, Xf, gf) = out
    assert _dead_zone_active(mats, u, Xa)[1] > 0.05  # the dead-zone branch is exercised
    assert _rel(yf, ya) < 1e-12 and _rel(Xf, Xa) < 1e-12
    for a, f in zip(ga, gf):
        assert _rel(f, a) < 1e-10


def test_gradcheck_against_finite_differences():
    """An independent check of the hand-written backward (not via autograd)."""
    g = torch.Generator().manual_seed(1)
    checked = tries = 0
    while checked < 8 and tries < 200:
        tries += 1
        mats = _random_drn(g, 3, 4, 2, 2)
        u = torch.randn(2, 12, 2, generator=g, dtype=DT)
        x0 = torch.randn(2, 3, generator=g, dtype=DT)
        with torch.no_grad():
            _, X = simulate(*mats, u, x0)
            V, active = _dead_zone_active(mats, u, X)
        # skip a dead-zone kink within finite-difference reach and badly scaled states
        if float((V.abs() - 1).abs().min()) < 1e-3 or float(X.abs().max()) > 50 or active < 0.05:
            continue
        inputs = [t.clone().requires_grad_(True) for t in (*mats, u, x0)]
        assert torch.autograd.gradcheck(lambda *a: fast_simulate(*a), inputs, eps=1e-6, atol=1e-7,
                                        rtol=1e-6)
        checked += 1
    assert checked == 8


def test_overflow_gives_the_same_inf_and_nan_pattern():
    g = torch.Generator().manual_seed(2)
    mats = _random_drn(g, 3, 5, 1, 1, gain=3.0)
    u = torch.randn(2, 800, 1, generator=g, dtype=DT) * 5
    with torch.no_grad():
        ya, _ = simulate(*mats, u)
    yf, _ = fast_simulate(*mats, u)
    assert not torch.isfinite(ya).all()
    assert torch.equal(torch.isnan(yf), torch.isnan(ya))
    assert torch.equal(torch.isinf(yf), torch.isinf(ya))
    fin = torch.isfinite(ya)
    assert _rel(yf[fin], ya[fin]) < 1e-12


def test_no_grad_path_matches_the_reference():
    g = torch.Generator().manual_seed(3)
    mats = _random_drn(g, 4, 6, 2, 2)
    u = torch.randn(3, 50, 2, generator=g, dtype=DT)
    x0 = torch.randn(3, 4, generator=g, dtype=DT)
    with torch.no_grad():
        ya, Xa = simulate(*mats, u, x0)
        yf, Xf = fast_simulate(*mats, u, x0)
    assert not yf.requires_grad
    assert _rel(yf, ya) < 1e-12 and _rel(Xf, Xa) < 1e-12


def test_rejects_float32():
    g = torch.Generator().manual_seed(4)
    mats = _random_drn(g, 2, 3, 1, 1)
    with pytest.raises(TypeError, match="float64"):
        fast_simulate(*(t.float() for t in mats), torch.zeros(1, 5, 1))


def test_rollout_mode_switches_and_restores():
    torch.manual_seed(0)
    model = DirectDRN(1, 1, 3, 6, "regional")
    u = torch.randn(2, 30, 1, dtype=DT) * 3
    ref = model.simulate(u)[0]
    assert not model.fast_rollout
    with rollout_mode(model, True):
        assert model.fast_rollout
        fast = model.simulate(u)[0]
        with rollout_mode(model, False):  # False leaves the current mode alone
            assert model.fast_rollout
    assert not model.fast_rollout
    assert _rel(fast, ref) < 1e-12
    with pytest.raises(RuntimeError):
        with rollout_mode(model, True):
            raise RuntimeError("inside")
    assert not model.fast_rollout
    copy_ = DirectDRN(1, 1, 3, 6, "regional")
    copy_.load_state_dict(model.state_dict())  # not saved with the model
    assert not copy_.fast_rollout
    with pytest.raises(ValueError, match="DRN"):
        with rollout_mode(torch.nn.Linear(1, 1), True):
            pass


def _traj(rng, n, T, amp, grow=False):
    out = Trajectories()
    for _ in range(n):
        u = amp * np.convolve(rng.normal(size=T), np.ones(5) / 5, mode="same")
        y = np.zeros(T)
        for k in range(1, T):
            y[k] = (1.02 if grow else 0.8) * y[k - 1] + 0.3 * u[k - 1]
        out.u.append(u[:, None])
        out.y.append(y[:, None])
    return out


def _cfg(fast):
    return config_from_dict({
        "model": {"nx": 2, "nz": 4, "s": {"init": 0.5}},
        "data": {"washout": 5, "batch_size": 2, "diverging": True, "diverging_batch_size": 1,
                 "diverging_steps": "separate", "diverging_loss": "mse"},
        "train": {"epochs": 3, "lr": 1e-2, "fast_rollout": fast},
        "mlflow": {"enabled": False}})


def test_fit_with_fast_rollout_matches_the_reference_fit():
    """Same first epoch up to rounding (later epochs may drift apart: training amplifies
    rounding differences, as any change of the floating-point order would); afterwards the
    model is back on the reference rollout."""
    rng = np.random.default_rng(0)
    train = Split(_traj(rng, 4, 60, 2.0), _traj(rng, 3, 40, 3.0, grow=True))
    val = Split(_traj(rng, 2, 60, 2.0), _traj(rng, 2, 40, 3.0, grow=True))
    torch.manual_seed(0)
    model = DirectDRN(1, 1, 2, 4, "regional", alpha=0.99, s=0.5)
    model.sample_free_parameters(0.5, torch.Generator().manual_seed(0))
    runs = {}
    for fast in (False, True):
        m = copy.deepcopy(model)
        runs[fast] = (fit(m, _cfg(fast), train, val)["history"], m)
    (h_ref, _), (h_fast, m_fast) = runs[False], runs[True]
    assert not m_fast.fast_rollout
    assert len(h_fast) == len(h_ref) == 3
    for key in ("train/loss", "train/loss_div", "val/loss", "val/loss_div"):
        assert abs(h_fast[0][key] - h_ref[0][key]) <= 1e-9 * abs(h_ref[0][key]), key


def test_config_checks():
    with pytest.raises(ValueError, match="fast_rollout"):
        config_from_dict({"model": {"type": "lstm"}, "init": {"method": "random"},
                          "train": {"fast_rollout": True}})
    # a saved config loads on any device (evaluation); training on a GPU is refused
    cfg = config_from_dict({"train": {"fast_rollout": True}, "device": "cuda"})
    with pytest.raises(ValueError, match="CPU"):
        check_fast_rollout(cfg)
    assert check_fast_rollout(config_from_dict({"train": {"fast_rollout": True}}))
    assert not check_fast_rollout(config_from_dict({}))


@pytest.mark.parametrize("sim", [simulate, fast_simulate])
def test_long_rollouts_without_gradients_run_in_blocks(sim, monkeypatch):
    """Same result as in one piece, and no call sees more than NO_GRAD_CHUNK steps."""
    g = torch.Generator().manual_seed(5)
    mats = _random_drn(g, 3, 5, 2, 2)
    N = 2 * drn.NO_GRAD_CHUNK + 100
    u = torch.randn(2, N, 2, generator=g, dtype=DT)
    x0 = torch.randn(2, 3, generator=g, dtype=DT)
    y, X = sim(*mats, u, x0.clone().requires_grad_(True))  # with gradients: one piece
    assert y.requires_grad
    steps = []
    in_blocks = drn.simulate_in_blocks

    def spy(inner, *args):
        def counted(*a):
            steps.append(a[6].shape[1])
            return inner(*a)
        return in_blocks(counted, *args)

    monkeypatch.setattr(drn, "simulate_in_blocks", spy)
    monkeypatch.setattr(fast_rollout, "simulate_in_blocks", spy)
    with torch.no_grad():
        yb, Xb = sim(*mats, u, x0)
    assert steps == [drn.NO_GRAD_CHUNK, drn.NO_GRAD_CHUNK, 100]
    assert _rel(yb, y.detach()) < 1e-12 and _rel(Xb, X.detach()) < 1e-12
