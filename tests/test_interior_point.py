"""Interior-point method: regression against the pre-merge implementation, and its parts.

``resources/interior_point_reference.npz`` was produced by the ``SimpleLure`` + ``Trainer``
code of the pre-merge pipeline (the code that trained run 3915a97b) on
:func:`helpers.make_lure_dataset`: identity init with the D21 bootstrap, then three epochs
(converging steps, separate diverging steps, repair / rollback, MaxS on violation) with the
batches in file order. The current implementation has to reproduce it.

Tolerances: the rollouts sum in a different order, so θ and the certificate agree to ~1e-8
after three epochs (1e-7 here). The SDPs themselves are identical (same solutions bit for bit
on identical inputs), but the multipliers Λ are not unique and the solver amplifies the
1e-12-level differences of θ in them (≤ 1e-6, 1e-5 here). An algorithmic change shows up
orders of magnitude above both.
"""

from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

from sysid.config import config_from_dict
from sysid.data import Normalizer, Split, load_dataset, max_input_norm
from sysid.models import LmiDRN, build_model
from sysid.optimization import LurePlant
from sysid.training import InteriorPoint, fit, initialize, maximize_certificate
from sysid.training.pipeline import seed_everything

from tests.helpers import make_lure_dataset
from tests.solver_utils import requires_mosek

pytestmark = requires_mosek

REFERENCE = Path(__file__).parent / "resources" / "interior_point_reference.npz"
NAMES = ["A", "B", "B2", "C", "C2", "D21", "P", "L", "la", "s", "tau"]


def _cfg(root, **train):
    return config_from_dict({
        "data": {"path": str(root), "inputs": ["u"], "outputs": ["q"], "sequence_length": 100,
                 "stride": 50, "batch_size": 4, "washout": 20, "diverging": True,
                 "diverging_batch_size": 1, "diverging_loss": "mse",
                 "diverging_steps": "separate"},
        "model": {"certificate": "regional", "nx": 2, "nz": 4,
                  "alpha": {"init": 0.9999}, "s": {"init": 1.0}},
        "init": {"method": "identity",
                 "identity": {"b2_std": 0.1, "c2_std": 1.0, "d21_std": 1.0}},
        "train": {"method": "interior_point", "epochs": 3, "lr": 5e-3, "weight_decay": 1e-5,
                  "lr_patience": 100, "lr_factor": 0.25, "min_lr": 0.0, "monitor": "conv",
                  "early_stopping_patience": 100, **train},
        "mlflow": {"enabled": False},
        "seed": 3,
    })


def _setup(root, **train):
    cfg = _cfg(root, **train)
    seed_everything(cfg.seed)
    raw = load_dataset(str(root), ["u"], ["q"], True)
    norm = Normalizer().fit(raw["train"].conv)
    data = {k: Split(norm.apply(v.conv), norm.apply(v.div)) for k, v in raw.items()}
    model = build_model(cfg, 1, 1, max_input_norm(data["train"].conv))
    return cfg, data, norm, model


class _Snapshots:
    """Tracker stand-in that records the parameters after every epoch."""

    def __init__(self, model):
        self.model, self.epochs = model, []

    def metrics(self, rec, step=None):
        self.epochs.append({n: getattr(self.model, n).detach().numpy().copy() for n in NAMES})


def _assert_close(params, ref, tag, rtol, rtol_multipliers=1e-5):
    for n in NAMES:
        tol = rtol_multipliers if n == "la" else rtol
        np.testing.assert_allclose(params[n], ref[f"{tag}_{n}"], rtol=tol,
                                   atol=tol * max(1.0, np.abs(ref[f"{tag}_{n}"]).max()),
                                   err_msg=f"{tag}: {n}")


def test_reproduces_the_pre_merge_training(tmp_path):
    ref = np.load(REFERENCE)
    cfg, data, norm, model = _setup(make_lure_dataset(tmp_path / "ds"))
    initialize(model, cfg, data, norm)
    _assert_close({n: getattr(model, n).detach().numpy() for n in NAMES}, ref, "init", 1e-12)

    tracker = _Snapshots(model)
    with mock.patch("torch.randperm", lambda n, generator=None, **kw: torch.arange(n)):
        result = fit(model, cfg, data["train"], data["validation"], tracker)
    ip = result["interior_point"]
    for epoch, params in enumerate(tracker.epochs):
        _assert_close(params, ref, f"epoch{epoch}", 1e-7)
        h = result["history"][epoch]
        assert np.isclose(h["train/loss"], ref[f"epoch{epoch}_loss"], rtol=1e-7)
        assert np.isclose(h["train/loss_div"], ref[f"epoch{epoch}_loss_div"], rtol=1e-7)
        assert np.isclose(h["ip/input_margin"], ref[f"epoch{epoch}_c_max"], rtol=1e-7)
    assert (ip.rollbacks, ip.free_s_repairs, ip.max_s_solves, ip.max_s_unrepaired) == (
        int(ref["rollbacks"]), int(ref["free_s"]), int(ref["max_s_solves"]),
        int(ref["max_s_unrepaired"]))


def test_initialization_is_feasible_and_post_processing_enlarges_s(tmp_path):
    cfg, data, norm, model = _setup(make_lure_dataset(tmp_path / "ds"))
    info = initialize(model, cfg, data, norm)
    assert info["bootstrap"] == 1.0 and model.check_constraints()
    model.s.data.fill_(0.5 * float(model.s))  # any feasible smaller certificate
    assert model.repair() == "fixed_s"
    s_before = float(model.s)
    out = maximize_certificate(model)
    assert out["fit/s_trained"] == s_before and float(model.s) >= s_before
    assert out["fit/s_gain"] == pytest.approx(float(model.s) / s_before)
    assert model.check_constraints()


def test_rollback_restores_the_step_when_no_certificate_exists(tmp_path):
    cfg, data, norm, model = _setup(make_lure_dataset(tmp_path / "ds"))
    initialize(model, cfg, data, norm)
    ip = InteriorPoint(model, cfg.train.interior_point, torch.zeros(1, 5, 1))
    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    class _Blowup:  # an "optimizer" that makes A unstable: no certificate can exist
        def step(self):
            with torch.no_grad():
                model.A.mul_(10.0)

    ip.step(_Blowup())
    assert ip.rollbacks == 1 and ip.all_rolled_back
    for n, p in model.named_parameters():
        assert torch.equal(p, before[n]), n


def test_barrier_decays_on_lr_drop_and_stops_at_minimum(tmp_path):
    cfg, data, norm, model = _setup(make_lure_dataset(tmp_path / "ds"))
    initialize(model, cfg, data, norm)
    ip = InteriorPoint(model, cfg.train.interior_point, torch.zeros(1, 5, 1))
    assert ip.weight == 1e-3 and not ip.converged
    for _ in range(4):  # 1e-3 * 0.1**4 is 1.0000000000000002e-07 in floating point: not yet
        ip.on_lr_drop()
    assert not ip.converged
    ip.on_lr_drop()
    assert ip.weight == 1e-7 and ip.converged
    assert float(ip.penalty()) == pytest.approx(1e-7 * float(model.barrier()))


def test_global_certificate_fixes_L_alpha_and_s(tmp_path):
    root = make_lure_dataset(tmp_path / "ds")
    cfg = _cfg(root)
    cfg.model.certificate = "global"
    model = build_model(cfg, 1, 1, 1.0)
    assert isinstance(model, LmiDRN) and not model.regional
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert {"L", "tau", "s"}.isdisjoint(trainable) and {"P", "la", "A"} <= trainable
    assert model.maximize_s() is None  # MaxS is a regional notion


def test_feasibility_sdp_matches_lmi_check(tmp_path):
    cfg, data, norm, model = _setup(make_lure_dataset(tmp_path / "ds"))
    initialize(model, cfg, data, norm)
    plant = LurePlant.from_model(model)
    sol = plant.feasibility(float(model.s))
    assert sol is not None
    model.apply_solution(sol)
    assert model.check_constraints() and model.min_eig() > 0
    cert = model.certificate()
    # E = {xᵀP⁻¹x ≤ s²} of the LMIs in the paper's form {xᵀXx ≤ 1}
    P_inv, s, alpha = np.linalg.inv(model.P.detach().numpy()), float(model.s), cert.alpha
    np.testing.assert_allclose(cert.X, P_inv / s**2)
    # the margin is the LMIs' input condition ‖u‖² ≤ s² - α² xᵀP⁻¹x
    g = torch.Generator().manual_seed(0)
    u = torch.randn(3, 5, model.nu, generator=g, dtype=torch.float64)
    x = torch.randn(3, 5, model.nx, generator=g, dtype=torch.float64)
    expected = (u**2).sum(-1) - s**2 + alpha**2 * torch.einsum(
        "bti,ij,btj->bt", x, torch.as_tensor(P_inv), x)
    torch.testing.assert_close(cert.margin(u, x), expected, rtol=1e-12, atol=1e-12)


def test_esn_start_trains_where_the_identity_start_is_infeasible(tmp_path):
    """nx 4: the companion matrix of the identity start is unstable."""
    cfg, data, norm, _ = _setup(make_lure_dataset(tmp_path / "ds"))
    d = cfg.to_dict()
    d["model"].update(nx=4, nz=6)
    cfg = config_from_dict(d)
    seed_everything(cfg.seed)
    with pytest.raises(RuntimeError, match="Initialization failed"):
        initialize(build_model(cfg, 1, 1, 1.0), cfg, data, norm)

    d["init"] = {"method": "esn", "esn": {"restarts": 3}}
    cfg = config_from_dict(d)
    model = build_model(cfg, 1, 1, 1.0)
    initialize(model, cfg, data, norm)
    fit_metrics = fit(model, cfg, data["train"], data["validation"])["fit"]
    assert model.check_constraints()
    assert fit_metrics["fit/repairs"] >= 0 and fit_metrics["fit/sdp_time"] >= 0.0


def test_repairs_and_their_time_are_counted(tmp_path):
    cfg, data, norm, model = _setup(make_lure_dataset(tmp_path / "ds"))
    initialize(model, cfg, data, norm)
    ip = InteriorPoint(model, cfg.train.interior_point, torch.zeros(1, 5, 1))
    opt = torch.optim.SGD([model.P], lr=1.0)
    model.P.grad = 2.0 * model.P.detach()  # the step makes P negative definite
    ip.step(opt)
    assert (ip.repairs, ip.rollbacks) == (1, 0) and model.check_constraints()
    m = ip.metrics()
    assert m["ip/repairs"] == 1 and m["ip/sdp_time"] > 0.0
