"""Post-processing: MaxS on the trained matrices of a direct parametrization."""

import dataclasses

import numpy as np
import pytest
import torch

from sysid.config import config_from_dict
from sysid.data import Normalizer
from sysid.models import DirectDRN, load_model, save_model
from sysid.optimization import LurePlant, UnitBallSolution
from sysid.training import maximize_certificate

from tests.solver_utils import mosek_available

pytestmark = pytest.mark.skipif(not mosek_available(), reason="MOSEK not available/licensed")


def _model(s=0.3, seed=2):
    """Only regionally stable: ρ(A + B2 C2) > 1 (the linear dynamics far from the origin are
    unstable), so no global certificate exists and MaxS stays finite."""
    torch.manual_seed(seed)
    model = DirectDRN(1, 1, 2, 4, "regional", alpha=0.95, s=s)
    model.sample_free_parameters(1.0, generator=torch.Generator().manual_seed(seed))
    m = {k: v.detach().numpy() for k, v in model.matrices().items()}
    assert max(abs(np.linalg.eigvals(m["A"] + m["B2"] @ m["C2"]))) > 1
    return model.eval()


def _assert_invariant(model, cert, n=2000, steps=20, seed=0):
    """Independent of the SDP: from points on ∂E with the largest admissible input
    (‖u‖² = s²(1 - α² xᵀXx)), the model's next state stays in E, and E lies in the
    locality polytope (max_{x∈E} |h_i x| = √(h_i X⁻¹ h_iᵀ) ≤ 1)."""
    rng = np.random.default_rng(seed)
    X, s, a = cert.X, cert.s, cert.alpha
    Xinv = np.linalg.inv(X)
    assert np.sqrt(np.einsum("ij,jk,ik->i", cert.H, Xinv, cert.H)).max() <= 1 + 1e-7
    L = np.linalg.cholesky(X)
    z = rng.standard_normal((n, X.shape[0]))
    x = np.linalg.solve(L.T, (z / np.linalg.norm(z, axis=1, keepdims=True)).T).T
    x *= rng.uniform(0.0, 1.0, (n, 1)) ** 0.5  # points in E, many near the boundary
    for _ in range(steps):
        quad = np.einsum("ni,ij,nj->n", x, X, x)
        radius = s * np.sqrt(np.clip(1 - a**2 * quad, 0, None))[:, None]
        u = np.sign(rng.standard_normal((n, 1))) * radius
        _, xs = model.simulate(torch.as_tensor(u[:, None, :]), x0=torch.as_tensor(x))
        x = xs[:, -1].detach().numpy()
        assert np.einsum("ni,ij,nj->n", x, X, x).max() <= 1 + 1e-7


def test_post_processing_finds_a_larger_valid_certificate_and_keeps_the_model():
    model = _model(s=0.3)
    u = torch.randn(3, 50, 1, dtype=torch.float64)
    with torch.no_grad():
        y_before = model(u)
    trained = model.certificate()
    np.testing.assert_allclose(trained.X, np.eye(2))
    out = maximize_certificate(model)
    cert = model.certificate()
    assert out == {"fit/s_trained": pytest.approx(0.3),
                   "fit/s_gain": pytest.approx(cert.s / 0.3)}
    assert model.post_processed and trained.s < cert.s < 100  # finite: no global certificate
    assert cert.alpha == trained.alpha
    # the invariant set stays the unit ball, so U_new(x) ⊇ U_old(x) at every state
    np.testing.assert_allclose(cert.X, np.eye(2), atol=1e-9)
    with torch.no_grad():
        assert torch.equal(model(u), y_before)  # the matrices are untouched
    _assert_invariant(model, cert)
    with pytest.raises(AssertionError):  # the check has teeth: a too large s leaves E
        _assert_invariant(model, dataclasses.replace(cert, s=3 * cert.s))


def test_max_s_solves_the_lmis_of_the_regional_iss_theorem():
    """Γ's own certificate (Λ, N = ΛH, s) satisfies the theorem's LMIs (unit ball, ŝ = 1/s² in
    the input block), the same LMIs MaxS solves, so MaxS can only enlarge s."""
    model = _model(s=0.3)
    g = {k: v.detach().numpy() for k, v in model._gamma().items()}
    plant = LurePlant.from_matrices(g["A"], g["B"], g["B2"], g["C2"], g["D21"],
                                    float(model.alpha))
    trained = UnitBallSolution(g["Lam"], np.diag(g["Lam"]) @ g["H"], 0.3)
    assert plant.holds_unit_ball(trained)
    assert not plant.holds_unit_ball(dataclasses.replace(trained, s=10.0))  # s too large
    sol = model.maximize_s()
    assert sol is not None and sol.s > 0.3 and plant.holds_unit_ball(sol)
    assert np.linalg.norm(sol.H, axis=1).max() <= 1 + 1e-9  # the unit ball in L(H)
    np.testing.assert_allclose(model.certificate().H, sol.H)
    assert model.certificate().s == pytest.approx(sol.s)


def test_the_earlier_max_s_frees_the_invariant_set():
    """``unit_ball=False`` keeps the MaxS from before 8 Dec 2026: X is free (P = ŝI is one
    choice), so s is at least the unit-ball optimum, on an ellipsoid that is still invariant."""
    ball, free = _model(s=0.3), _model(s=0.3)
    ball.maximize_s()
    assert free.maximize_s(unit_ball=False) is not None
    cert = free.certificate()
    assert cert.s >= ball.certificate().s * (1 - 1e-5)
    assert not np.allclose(cert.X, np.eye(2), atol=1e-3)
    _assert_invariant(free, cert)


def test_the_trained_certificate_is_kept_if_max_s_is_not_larger():
    model = _model(s=0.3)
    maximize_certificate(model)
    best = model.certificate().s
    assert model.maximize_s() is None  # already the largest: nothing new is stored
    assert model.certificate().s == best
    assert maximize_certificate(model) == {"fit/s_trained": best, "fit/s_gain": 1.0}


def test_post_processed_certificate_is_saved_and_old_checkpoints_load(tmp_path):
    model = _model()
    maximize_certificate(model)
    cfg = config_from_dict({"model": {"nx": 2, "nz": 4, "alpha": {"init": 0.95},
                                      "s": {"init": 0.3}}})
    norm = Normalizer("none")
    norm.u_mean = norm.u_std = norm.y_mean = norm.y_std = np.ones(1)
    save_model(tmp_path / "model.pt", model, cfg, norm, 1, 1)
    reloaded, _, _ = load_model(tmp_path / "model.pt")
    assert reloaded.post_processed and reloaded.certificate().s == model.certificate().s
    np.testing.assert_allclose(reloaded.certificate().X, model.certificate().X)

    old = {k: v for k, v in model.state_dict().items() if not k.startswith("cert_")}
    fresh = DirectDRN(1, 1, 2, 4, "regional", alpha=0.95, s=0.3)
    fresh.load_state_dict(old)  # a checkpoint from before the post-processing
    assert not fresh.post_processed
    np.testing.assert_allclose(fresh.certificate().X, np.eye(2))


def test_changing_the_model_drops_the_post_processed_certificate():
    model = _model()
    maximize_certificate(model)
    model.train()  # training changes θ̂, the stored certificate would no longer hold
    assert not model.post_processed and np.allclose(model.certificate().X, np.eye(2))
    maximize_certificate(model.eval())
    model.sample_free_parameters(0.5)
    assert not model.post_processed


def test_global_and_uncertified_models_are_not_post_processed():
    glob = DirectDRN(1, 1, 2, 4, "global", alpha=0.95, s=0.3)
    assert maximize_certificate(glob) == {} and not glob.post_processed
    assert float(glob.cert_s) == 0.0
