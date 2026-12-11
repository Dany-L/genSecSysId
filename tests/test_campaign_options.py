"""Opt-in run options for hyperparameter searches: test set held out (data.load_test), time
budget and stop file (train.max_time_sec, train.stop_file), no post-training MaxS
(train.post_maxs) and recovery from linear-algebra failures (train.recover_linalg)."""

import math
import shutil

import numpy as np
import pytest
import torch

import sysid.data.trajectories as traj_mod
from sysid.config import Config, config_from_dict
from sysid.data import Split, Trajectories, load_dataset
from sysid.models import DirectDRN
from sysid.training import run
from sysid.training.trainer import fit, recoverable

from tests.helpers import make_lure_dataset

# --------------------------------------------------------------------------- pipeline options


def _run_cfg(root, out, data=None, train=None, evaluate=True):
    return config_from_dict({
        "data": {"path": str(root), "inputs": ["u"], "outputs": ["q"], "sequence_length": 60,
                 "stride": 30, "batch_size": 4, "washout": 10, "diverging": True,
                 "diverging_batch_size": 2, **(data or {})},
        "model": {"nx": 2, "nz": 5},
        "init": {"esn": {"restarts": 2}},
        "train": {"epochs": 3, **(train or {})},
        "evaluation": {"enabled": evaluate, "padding": 20, "n_verification": 2,
                       "factors": [1.0, 2.0]},
        "mlflow": {"enabled": False},
        "output_dir": str(out),
    })


def test_defaults_keep_the_previous_behaviour():
    c = Config()
    assert c.data.load_test is True and c.train.post_maxs is True
    assert c.train.max_time_sec is None and c.train.stop_file is None
    assert c.train.recover_linalg is False
    with pytest.raises(ValueError, match="recover_linalg"):
        config_from_dict({"train": {"recover_linalg": True, "method": "interior_point"},
                          "init": {"method": "identity"}})
    with pytest.raises(ValueError, match="max_time_sec"):
        config_from_dict({"train": {"max_time_sec": -1.0}})


def test_load_dataset_only_opens_listed_splits(tmp_path):
    root = make_lure_dataset(tmp_path / "ds")
    shutil.rmtree(root / "test")
    shutil.rmtree(root / "test_div")
    data = load_dataset(str(root), ["u"], ["q"], True, ("train", "validation"))
    assert set(data) == {"train", "validation"}
    with pytest.raises(ValueError):
        load_dataset(str(root), ["u"], ["q"], True, ("train", "bogus"))


def test_load_test_false_never_reads_test(tmp_path, monkeypatch):
    root = make_lure_dataset(tmp_path / "ds")
    opened = []
    real = traj_mod.load_folder

    def spy(folder, *a, **k):
        opened.append(str(folder))
        return real(folder, *a, **k)

    monkeypatch.setattr(traj_mod, "load_folder", spy)
    result = run(_run_cfg(root, tmp_path / "out", data={"load_test": False}))
    assert opened and not any("test" in p.replace(str(tmp_path), "") for p in opened), opened
    assert result["metrics"] == {}  # no test evaluation


def test_time_budget_and_stop_file(tmp_path):
    root = make_lure_dataset(tmp_path / "ds")
    r = run(_run_cfg(root, tmp_path / "o1", train={"epochs": 50, "max_time_sec": 0.0},
                     evaluate=False))
    assert r["fit"]["fit/epochs"] == 1 and r["fit"]["fit/stopped_on_time_budget"] == 1.0
    stop = tmp_path / "stop_request"
    stop.write_text("stop")
    r = run(_run_cfg(root, tmp_path / "o2", train={"epochs": 50, "stop_file": str(stop)},
                     evaluate=False))
    assert r["fit"]["fit/epochs"] == 1 and r["fit"]["fit/stopped_on_request"] == 1.0
    r = run(_run_cfg(root, tmp_path / "o3", evaluate=False))
    assert r["fit"]["fit/epochs"] == 3
    assert r["fit"]["fit/stopped_on_time_budget"] == 0.0
    assert r["fit"]["fit/stopped_on_request"] == 0.0


def test_post_maxs_off_keeps_the_trained_certificate(tmp_path, monkeypatch):
    import sysid.training.pipeline as pipeline_mod

    root = make_lure_dataset(tmp_path / "ds")
    r = run(_run_cfg(root, tmp_path / "on", evaluate=False))
    assert "fit/s_trained" in r["final"]

    def refuse(model):
        raise AssertionError("MaxS must not run with train.post_maxs false")

    monkeypatch.setattr(pipeline_mod, "maximize_certificate", refuse)
    r = run(_run_cfg(root, tmp_path / "off", train={"post_maxs": False}, evaluate=False))
    assert "fit/s_trained" not in r["final"] and not r["model"].post_processed


# --------------------------------------------------------------------------- recover_linalg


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


def _split(seed, div=False):
    rng = np.random.default_rng(seed)
    conv = _traj(rng, 4, 60, 2.0)
    return Split(conv, _traj(rng, 3, 40, 3.0, grow=True) if div else Trajectories())


def _cfg(data=None, **train):
    return config_from_dict({"model": {"nx": 2, "nz": 4, "s": {"init": 0.5}},
                             "data": {"washout": 5, "batch_size": 2, "diverging_batch_size": 2,
                                      **(data or {})},
                             "train": {"epochs": 6, "lr": 1e-2, **train},
                             "mlflow": {"enabled": False}})


def _model(seed=0, scale=0.1):
    torch.manual_seed(seed)
    m = DirectDRN(1, 1, 2, 4, "regional", alpha=0.99, s=0.5)
    m.sample_free_parameters(scale, torch.Generator().manual_seed(seed))
    return m


def _failing(model, fail_train=(), fail_eval=()):
    """The model's forward raises a Cholesky LinAlgError on the given training / evaluation
    calls (1-based counts)."""
    calls = {"train": 0, "eval": 0}
    forward = model.forward
    err = getattr(torch.linalg, "LinAlgError", RuntimeError)

    def wrapped(*a, **k):
        key = "train" if model.training else "eval"
        calls[key] += 1
        if calls[key] in (fail_train if key == "train" else fail_eval):
            raise err("linalg.cholesky: The factorization could not be completed because the "
                      "input is not positive-definite (injected)")
        return forward(*a, **k)

    model.forward = wrapped
    return calls


def _assert_invariant(model, n=64, steps=200, seed=1):
    """The trained certificate still holds: the LMI margins are negative, and from x0 in the
    unit ball, inputs with ‖u_k‖² ≤ s²(1 - α²‖x_k‖²) keep the state in the unit ball."""
    from sysid.models.parametrization import certificate_margins

    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        m = model.matrices()
        gm = model._gamma()
        s, a = float(model.s), float(model.alpha)
        marg = certificate_margins(m["A"], m["B"], m["B2"], m["C2"], m["D21"], gm["Lam"],
                                   gm["H"], a, s)
        assert marg["max_eig_F"] < 0 and marg["max_h_norm"] < 1
        x = torch.randn(n, model.nx, generator=g, dtype=torch.float64)
        x = 0.99 * x / x.norm(dim=1, keepdim=True) * torch.rand(n, 1, generator=g,
                                                                dtype=torch.float64)
        for _ in range(steps):
            bound = s * torch.sqrt((1 - a**2 * (x**2).sum(1, keepdim=True)).clamp_min(0))
            d = torch.randn(n, model.nu, generator=g, dtype=torch.float64)
            u = 0.999 * bound * d / d.norm(dim=1, keepdim=True)
            v = x @ m["C2"].T + u @ m["D21"].T
            w = v - v.clamp(-1, 1)
            x = x @ m["A"].T + u @ m["B"].T + w @ m["B2"].T
            assert float(x.norm(dim=1).max()) <= 1 + 1e-9


def test_recoverable_filter():
    err = getattr(torch.linalg, "LinAlgError", RuntimeError)
    assert recoverable(err("linalg.cholesky: not positive-definite"))
    assert recoverable(RuntimeError("cholesky_cpu: U(2,2) is zero, singular U."))
    assert recoverable(FloatingPointError("non-finite parameters"))
    assert not recoverable(RuntimeError("mat1 and mat2 shapes cannot be multiplied"))
    assert not recoverable(KeyError("X2"))


def test_without_the_flag_a_failure_aborts():
    model = _model()
    _failing(model, fail_train=(3,))
    with pytest.raises(RuntimeError):
        fit(model, _cfg(), _split(0), _split(1))


def test_recovery_from_training_failures():
    lr = 1e-2
    model = _model()
    calls = _failing(model, fail_train=(3, 7))
    out = fit(model, _cfg(recover_linalg=True, lr=lr), _split(0), _split(1))
    assert out["fit"]["fit/recoveries"] == 2
    assert len(out["history"]) == 6
    assert calls["train"] > 7
    # two halvings, no plateau cut within 6 epochs (lr_patience 20)
    assert out["history"][-1]["train/lr"] == pytest.approx(lr / 4)
    assert out["history"][-1]["fit/recoveries"] == 2
    assert all(bool(torch.isfinite(p).all()) for p in model.parameters())
    _assert_invariant(model)


def test_recovery_from_a_validation_failure():
    model = _model()
    _failing(model, fail_eval=(1,))
    out = fit(model, _cfg(recover_linalg=True), _split(0), _split(1))
    h = out["history"]
    assert out["fit"]["fit/recoveries"] == 1
    assert h[0]["val/monitor"] == math.inf
    assert all(math.isfinite(r["val/monitor"]) for r in h[1:])
    assert out["best_epoch"] >= 2
    _assert_invariant(model)


def test_a_persistent_failure_gives_up():
    model = _model()
    calls = _failing(model, fail_train=tuple(range(1, 10_000)))
    # 2 steps per epoch: 20 epochs are 40 steps, more than RECOVER_MAX_CONSECUTIVE (30)
    with pytest.raises(RuntimeError, match="31 failures in a row"):
        fit(model, _cfg(recover_linalg=True, epochs=20), _split(0), _split(1))
    assert calls["train"] == 31


def test_recover_without_failures_trains_exactly_as_without_the_flag():
    a, b = _model(seed=3), _model(seed=3)
    div = {"diverging": True, "diverging_steps": "separate"}
    out_a = fit(a, _cfg(div), _split(0, div=True), _split(1, div=True))
    out_b = fit(b, _cfg(div, recover_linalg=True), _split(0, div=True), _split(1, div=True))
    assert out_b["fit"]["fit/recoveries"] == 0
    assert out_a["best_epoch"] == out_b["best_epoch"]
    for (ka, pa), (kb, pb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert ka == kb and torch.equal(pa, pb), ka
