"""ReDo (train.redo_dormant_frac): re-drawing dormant dead-zone channels of a DirectDRN."""

import math

import pytest
import torch

import sysid.training.redo as redo
from sysid.config import Config, config_from_dict
from sysid.models import DirectDRN
from sysid.models.parametrization import certificate_margins
from sysid.training import run

from tests.helpers import make_lure_dataset

WASHOUT = 5


def _model(certificate="regional", seed=0, nz=6):
    model = DirectDRN(1, 1, 2, nz, certificate, alpha=0.95, s=2.0)
    model.sample_free_parameters(0.3, torch.Generator().manual_seed(seed))
    return model


def _data(amplitude, seed=1):
    """Windows of random inputs; the targets are those of another model (a nonzero residual)."""
    g = torch.Generator().manual_seed(seed)
    U = amplitude * torch.randn(40, 60, 1, generator=g, dtype=torch.float64)
    with torch.no_grad():
        Y = _model(seed=seed + 50)(U)
    return U, Y


def _gradients(model, U, Y):
    """Gradients of the loss with respect to B2 and the rows (C2, D21)."""
    mats = model.matrices()
    for k in ("B2", "C2", "D21"):
        mats[k].retain_grad()
    model.matrices = lambda: mats
    try:
        ((model(U) - Y) ** 2).mean().backward()
    finally:
        del model.matrices
    return mats["B2"].grad, torch.cat([mats["C2"].grad, mats["D21"].grad], dim=1)


def _max_eig_F(model):
    m = {k: v.detach().numpy() for k, v in model.matrices().items()}
    return certificate_margins(m["A"], m["B"], m["B2"], m["C2"], m["D21"], m["Lam"], m["H"],
                               float(model.alpha), float(model.s))["max_eig_F"]


def _redraw(model, U, Y, frac):
    return redo.redraw_dormant(model, U, Y, WASHOUT, frac, torch.Generator().manual_seed(3))


@pytest.mark.parametrize("certificate, amplitude", [("regional", 0.5), ("global", 2.0)])
def test_redraw_keeps_the_map_and_the_certificate_and_restores_the_gradient(certificate,
                                                                            amplitude):
    model = _model(certificate)
    U, Y = _data(amplitude)
    share, _ = redo.dead_band_share(model, U, Y, WASHOUT)
    dormant = share >= 1.0
    assert 0 < int(dormant.sum()) < model.nz  # the test needs both kinds
    before = {k: v.detach().clone() for k, v in model.matrices().items()}
    y_before = model(U).detach()
    grad_out, grad_in = _gradients(model, U, Y)
    assert not grad_out[:, dormant].any() and not grad_in[dormant].any()

    info = _redraw(model, U, Y, 1.0)

    assert info == {"dormant_share": int(dormant.sum()) / model.nz,
                    "redrawn": int(dormant.sum()), "failed": 0}
    assert torch.allclose(model(U), y_before, atol=1e-9)
    assert _max_eig_F(model) < 0.0
    after = {k: v.detach() for k, v in model.matrices().items()}
    for k in ("A", "B", "C"):
        assert torch.allclose(after[k], before[k], atol=1e-9)
    assert torch.allclose(after["B2"][:, ~dormant], before["B2"][:, ~dormant], atol=1e-9)
    for k in ("C2", "D21"):
        assert torch.allclose(after[k][~dormant], before[k][~dormant], atol=1e-8)
    assert after["B2"][:, dormant].abs().max() < 1e-12

    share, _ = redo.dead_band_share(model, U, Y, WASHOUT)
    assert (share[dormant] < 0.9).all()
    grad_out, grad_in = _gradients(model, U, Y)
    assert (grad_out[:, dormant].norm(dim=0) > 0).all()  # B2_i first,
    assert grad_in[dormant].abs().max() < 1e-12  # the incoming row once B2_i ≠ 0


def test_new_channels_are_active_on_half_of_the_samples_despite_outliers():
    model = _model()
    U, Y = _data(0.1)
    U[0, WASHOUT:] = 1e4  # one trajectory far outside
    _redraw(model, U, Y, 0.0)  # every channel counts as dormant
    share, _ = redo.dead_band_share(model, U, Y, WASHOUT)
    assert torch.allclose(share, torch.full_like(share, 0.5), atol=0.02)


def test_channels_that_only_diverging_trajectories_use_are_kept():
    model = _model()
    U, Y = _data(1e-3)  # every channel stays in the dead band here
    U_div, Y_div = _data(0.5)
    share, _ = redo.dead_band_share(model, U_div, Y_div)
    used = share < 1.0
    assert 0 < int(used.sum()) < model.nz
    before = model.matrices()["B2"].detach().clone()
    info = redo.redraw_dormant(model, U, Y, WASHOUT, 1.0, torch.Generator().manual_seed(3),
                               (U_div, Y_div))
    assert info["redrawn"] == int((~used).sum())
    after = model.matrices()["B2"].detach()
    assert torch.allclose(after[:, used], before[:, used], atol=1e-9)
    assert after[:, ~used].abs().max() < 1e-12


def test_redraw_of_all_channels_is_accepted():
    """B2 = 0 as a whole: the round trip error of a zero matrix must not be relative."""
    model = _model()
    U, Y = _data(1e-3)  # tiny inputs: every channel stays in the dead band
    y_before = model(U).detach()
    info = _redraw(model, U, Y, 1.0)
    assert info == {"dormant_share": 1.0, "redrawn": model.nz, "failed": 0}
    assert torch.allclose(model(U), y_before, atol=1e-9) and _max_eig_F(model) < 0.0


def test_multiplier_is_lowered_until_the_certificate_holds(monkeypatch):
    """Training leaves step 6 of Γ (VVᵀ ≺ I) almost no margin: the first λ_i are too large."""
    model = _model(seed=2)
    U, Y = _data(0.5)
    _redraw(model, U, Y, 1.0)  # B2 = 0, so dropping the channels again frees no margin
    with torch.no_grad():
        model.theta["X1"].mul_(1e-3)  # XᵀX is the margin of the Cayley transform
    U = U / 20  # dormant again
    state = {k: v.clone() for k, v in model.state_dict().items()}
    monkeypatch.setattr(redo, "MAX_TRIES", 1)
    assert _redraw(model, U, Y, 1.0) == {"dormant_share": 1.0, "redrawn": 0, "failed": model.nz}
    assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())  # unchanged

    monkeypatch.undo()
    assert _redraw(model, U, Y, 1.0)["redrawn"] == model.nz
    assert _max_eig_F(model) < 0.0


def test_share_skips_the_washout_and_missing_targets(monkeypatch):
    model = _model()
    U, Y = _data(0.5)
    Y[0, 30:] = math.nan
    Y[3] = math.nan
    share, samples = redo.dead_band_share(model, U, Y, WASHOUT)
    with torch.no_grad():
        m = model.matrices()
        f = torch.cat([model.simulate(U)[1][:, :-1], U], dim=-1)
    f = torch.cat([f[0, WASHOUT:30], *(f[i, WASHOUT:] for i in range(1, len(U)) if i != 3)])
    v = f[:, :2] @ m["C2"].T + f[:, 2:] @ m["D21"].T
    assert torch.allclose(share, (v.abs() <= 1.0).double().mean(0))
    assert torch.allclose(samples, f)
    monkeypatch.setattr(redo, "SAMPLES", 200)  # of about 2100
    assert 150 < len(redo.dead_band_share(model, U, Y, WASHOUT)[1]) < 350


def test_config():
    assert Config().train.redo_dormant_frac == 0.0
    for train in ({"redo_dormant_frac": 1.5}, {"redo_every": 0}):
        with pytest.raises(ValueError, match="redo_every"):
            config_from_dict({"train": train})
    for model in ({"certificate": "none"}, {"type": "lstm"}):
        with pytest.raises(ValueError, match="redo_dormant_frac"):
            config_from_dict({"model": model, "init": {"method": "random"},
                              "train": {"redo_dormant_frac": 0.99}})


@pytest.mark.parametrize("fast", [False, True])
def test_training_with_redo(tmp_path, fast):
    if fast:
        pytest.importorskip("numba")
    root = make_lure_dataset(tmp_path / "data")

    def train(name, **options):
        return run(config_from_dict({
            "data": {"path": str(root), "inputs": ["u"], "outputs": ["q"],
                     "sequence_length": 60, "stride": 30, "batch_size": 4, "washout": 10,
                     "diverging": True, "diverging_batch_size": 2},
            "model": {"nx": 2, "nz": 5}, "init": {"esn": {"restarts": 2}},
            "train": {"epochs": 4, "fast_rollout": fast, "post_maxs": False, **options},
            "mlflow": {"enabled": False}, "output_dir": str(tmp_path / name)}),
            evaluate=False)

    plain = train("plain")
    assert not any("redo" in k for k in plain["fit"])
    # every channel counts as dormant; one check, after epoch 2
    out = train("redo", redo_dormant_frac=1e-9, redo_every=2)
    assert out["fit"]["fit/redo_dormant_share"] == 1.0
    assert out["fit"]["fit/redo_redrawn"] == 5 and out["fit"]["fit/redo_failed"] == 0
    losses = [[h["train/loss"] for h in r["history"]] for r in (plain, out)]
    assert losses[0][:2] == losses[1][:2] and losses[0][2:] != losses[1][2:]
    # never checked when redo_every is not below the number of epochs
    out = train("late", redo_dormant_frac=1e-9, redo_every=4)
    assert out["fit"]["fit/redo_dormant_share"] == -1.0
    assert [h["train/loss"] for h in out["history"]] == losses[0]
