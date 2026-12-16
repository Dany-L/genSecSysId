"""C-REN baseline (sysid.models.ContractingREN): compiled rollout, contraction, wiring."""

import math
from pathlib import Path

import pytest
import torch

pytest.importorskip("numba")

from sysid.config import config_from_dict  # noqa: E402
from sysid.models import ContractingREN, build_model, load_model  # noqa: E402
from sysid.models.ren import ren_simulate, ren_simulate_reference  # noqa: E402
from sysid.training import run  # noqa: E402
from sysid.training.pipeline import arm  # noqa: E402

from tests.helpers import make_lure_dataset  # noqa: E402

f64 = torch.float64


def _perturbed(nu=2, ny=3, nx=5, nv=7, activation="tanh", init="random", seed=0):
    torch.manual_seed(seed)
    m = ContractingREN(nu, ny, nx, nv, activation=activation, init=init)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.3 * torch.randn_like(p))
    return m


def _loss_and_grads(model, u, x0, fn, R1, R2):
    model.zero_grad()
    u, x0 = u.clone().requires_grad_(True), x0.clone().requires_grad_(True)
    y, X = fn(model.matrices(), u, x0, model.activation)
    ((y * R1).sum() + (X * R2).sum()).backward()
    grads = {k: p.grad.clone() for k, p in model.named_parameters()}
    grads.update(u=u.grad.clone(), x0=x0.grad.clone())
    return y.detach(), X.detach(), grads


@pytest.mark.parametrize("activation", ["tanh", "relu"])
@pytest.mark.parametrize("init", ["random", "identity"])
def test_compiled_rollout_matches_the_reference(activation, init):
    m = _perturbed(activation=activation, init=init)
    g = torch.Generator().manual_seed(1)
    u = torch.randn(3, 40, 2, dtype=f64, generator=g)
    x0 = torch.randn(3, 5, dtype=f64, generator=g)
    R1 = torch.randn(3, 40, 3, dtype=f64, generator=g)
    R2 = torch.randn(3, 41, 5, dtype=f64, generator=g)
    yf, Xf, gf = _loss_and_grads(m, u, x0, ren_simulate, R1, R2)
    yr, Xr, gr = _loss_and_grads(m, u, x0, ren_simulate_reference, R1, R2)
    torch.testing.assert_close(yf, yr, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(Xf, Xr, rtol=1e-10, atol=1e-12)
    assert gf.keys() == gr.keys()
    for k in gr:
        torch.testing.assert_close(gf[k], gr[k], rtol=1e-9, atol=1e-11, msg=k)


def test_no_grad_rollout_equals_the_grad_rollout():
    m = ContractingREN(1, 1, 4, 6)
    u = torch.randn(2, 50, 1, dtype=f64)
    with torch.no_grad():
        y0, X0 = m.simulate(u)
    y1, X1 = m.simulate(u)
    assert y1.requires_grad
    torch.testing.assert_close(y0, y1.detach(), rtol=0, atol=0)
    torch.testing.assert_close(X0, X1.detach(), rtol=0, atol=0)


@pytest.mark.parametrize("chunk", [1, 7, 50, 64])
def test_chunked_rollout_equals_the_rollout_in_one_piece(chunk):
    from sysid.models.ren import _simulate_chunked
    m = _perturbed(seed=3)
    u = torch.randn(3, 50, 2, dtype=f64)
    x0 = torch.randn(3, m.nx, dtype=f64)
    with torch.no_grad():
        mats = m.matrices()
        y0, X0 = _simulate_chunked(mats, u, x0, 0, chunk=10 ** 6)
        y1, X1 = _simulate_chunked(mats, u, x0, 0, chunk=chunk)
        y2, X2 = ren_simulate_reference(mats, u, x0)
    torch.testing.assert_close(y1, y0, rtol=0, atol=1e-12)
    torch.testing.assert_close(X1, X0, rtol=0, atol=1e-12)
    torch.testing.assert_close(y1, y2, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("seed", range(5))
def test_contraction_lmi_holds_for_any_parameters(seed):
    m = _perturbed(seed=seed)
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(3.0)
        M = m.contraction_lmi()
    assert torch.linalg.eigvalsh(0.5 * (M + M.T)).min() > 0


def test_identity_init_starts_from_slow_decoupled_dynamics():
    m = ContractingREN(1, 1, 3, 8, init="identity", init_a=0.97)
    with torch.no_grad():
        mats = m.matrices()
        imp = m.implicit_parameters()
    torch.testing.assert_close(mats["A"], 0.97 * torch.eye(3, dtype=f64), rtol=0, atol=1e-9)
    torch.testing.assert_close(imp["E"], torch.eye(3, dtype=f64), rtol=0, atol=1e-9)


def test_it_forgets_its_initial_state():
    m = _perturbed(nu=1, ny=1, nx=4, nv=6)
    u = torch.randn(1, 2000, 1, dtype=f64)
    with torch.no_grad():
        mats = m.matrices()
        ya, _ = ren_simulate(mats, u, 10.0 * torch.randn(1, 4, dtype=f64))
        yb, _ = ren_simulate(mats, u, torch.zeros(1, 4, dtype=f64))
    d = (ya - yb).abs()[0, :, 0]
    assert d[0] > 1e-3
    assert d[-100:].max() < 1e-6 * max(float(d[0]), 1.0)


def test_global_certificate_for_the_evaluation():
    cert = ContractingREN(1, 1, 3, 4).certificate()
    assert cert.kind == "global" and not cert.regional


def _cfg(root, out, model=None, init=None, train=None, evaluate=False):
    return config_from_dict({
        "data": {"path": str(root), "inputs": ["u"], "outputs": ["q"], "sequence_length": 60,
                 "stride": 30, "batch_size": 4, "washout": 10, "diverging": True,
                 "diverging_batch_size": 2},
        "model": {"type": "ren", "nx": 2, "ren": {"nv": 4}, **(model or {})},
        "init": {"method": "identity", **(init or {})},
        "train": {"epochs": 2, **(train or {})},
        "evaluation": {"enabled": evaluate, "padding": 20, "n_verification": 2,
                       "factors": [1.0, 2.0]},
        "mlflow": {"enabled": False},
        "output_dir": str(out),
    })


def test_config_and_factory(tmp_path):
    ren = {"nv": 6, "activation": "relu", "alpha_bar": 0.9}
    cfg = _cfg(tmp_path, tmp_path / "out", model={"ren": ren})
    model = build_model(cfg, 1, 2, max_input=1.0)
    assert isinstance(model, ContractingREN)
    assert (model.nx, model.nv, model.activation, model.alpha_bar) == (2, 6, "relu", 0.9)
    assert arm(cfg) == "ren"


@pytest.mark.parametrize("bad", [
    {"init": {"method": "esn"}},
    {"train": {"fast_rollout": True}},
    {"model": {"ren": {"activation": "sigmoid"}}},
    {"model": {"ren": {"alpha_bar": 1.5}}},
])
def test_config_rejects(tmp_path, bad):
    with pytest.raises(ValueError):
        _cfg(tmp_path, tmp_path / "out", **bad)


def test_run_end_to_end(tmp_path):
    root = make_lure_dataset(tmp_path / "ds")
    result = run(_cfg(root, tmp_path / "out", evaluate=True))
    model = result["model"]
    assert isinstance(model, ContractingREN)
    m = result["metrics"]
    for k in ("id/conv/rmse", "id/div/rmse", "id/div/n_diverged", "id/conv/n_converged",
              "id/stability_agreement"):
        assert math.isfinite(m[k]), k
    assert m["id/conv/mu_u_min"] == math.inf  # globally stable: every input admissible
    assert not any(k.startswith("id/certificate/") for k in m)
    loaded, _, cfg = load_model(Path(result["out_dir"]) / "model.pt")
    assert cfg.model.type == "ren"
    u = torch.randn(2, 30, 1, dtype=f64)
    with torch.no_grad():
        torch.testing.assert_close(loaded(u), model(u), rtol=0, atol=0)
