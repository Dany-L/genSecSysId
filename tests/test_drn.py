"""DRN rollout, the regional certificate in closed loop, and the certificate view."""

import subprocess
import sys

import numpy as np
import pytest
import torch

from sysid.models import LSTM, Certificate, DirectDRN as DRN, FreeDRN, dzn


def _step(m, x, u):
    w = dzn(x @ m["C2"].T + u @ m["D21"].T)
    return x @ m["A"].T + u @ m["B"].T + w @ m["B2"].T


def test_dzn():
    v = torch.tensor([-3.0, -1.0, -0.5, 0.0, 0.7, 1.0, 2.5])
    assert torch.equal(dzn(v), torch.tensor([-2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5]))


def test_simulate_matches_naive_loop():
    torch.manual_seed(0)
    model = DRN(nu=2, ny=3, nx=4, nz=6)
    u = torch.randn(5, 30, 2, dtype=torch.float64) * 3
    y, x = model.simulate(u)
    assert y.shape == (5, 30, 3) and x.shape == (5, 31, 4)  # states x_0 .. x_N
    m = model.matrices()
    xk = torch.zeros(5, 4, dtype=torch.float64)
    for k in range(30):
        assert torch.allclose(x[:, k], xk)
        assert torch.allclose(y[:, k], xk @ m["C"].T)
        xk = _step(m, xk, u[:, k])
    assert torch.allclose(x[:, 30], xk)
    x0 = torch.randn(5, 4, dtype=torch.float64)
    assert torch.allclose(model.simulate(u, x0)[1][:, 0], x0)


@pytest.mark.parametrize("certificate", ["regional", "global"])
@pytest.mark.parametrize("scale", [0.02, 0.3, 2.0])
def test_unit_ball_is_forward_invariant_for_admissible_inputs(certificate, scale):
    """Theorem 1: x_0 ∈ B₁ and ‖u_k‖² ≤ s²(1 - α²‖x_k‖²) keep x_k ∈ B₁ and
    ‖x_{k+1}‖² ≤ α²‖x_k‖² + ‖u_k‖²/s²."""
    g = torch.Generator().manual_seed(1)
    nx, nu, nz = 3, 2, 8
    model = DRN(nu, 1, nx, nz, certificate, alpha=0.95, s=2.0)
    model.sample_free_parameters(scale, generator=g)
    with torch.no_grad():
        m = model.matrices()
        alpha, s = float(model.alpha), float(model.s)
        x = torch.randn(2000, nx, generator=g, dtype=torch.float64)
        x = x / x.norm(dim=1, keepdim=True) * torch.rand(2000, 1, generator=g, dtype=torch.float64)
        for _ in range(50):
            radius = s * torch.sqrt((1 - alpha**2 * (x**2).sum(1, keepdim=True)).clamp_min(0))
            d = torch.randn(2000, nu, generator=g, dtype=torch.float64)
            u = d / d.norm(dim=1, keepdim=True) * radius  # on the boundary of U(x)
            x_next = _step(m, x, u)
            lhs = (x_next**2).sum(1)
            rhs = alpha**2 * (x**2).sum(1) + (u**2).sum(1) / s**2
            assert (lhs <= rhs + 1e-10).all()
            assert ((x_next**2).sum(1) <= 1 + 1e-10).all()
            x = x_next


def test_uncertified_model_has_free_matrices():
    model = FreeDRN(1, 1, 2, 4)
    names = {n for n, _ in model.named_parameters()}
    assert {"A", "B", "B2", "C2", "D21", "C"} == names
    assert not model.certified and model.certificate() is None
    model.sample_free_parameters(0.1)  # matrices of a random regional reservoir
    assert float(model.A.abs().max()) > 0
    y = model(torch.randn(3, 10, 1, dtype=torch.float64))
    assert y.shape == (3, 10, 1)


def test_scalars_trainable_flags():
    model = DRN(1, 1, 2, 4, alpha=0.9, s=3.0, train_alpha=False, train_s=True)
    assert not model.alpha_raw.requires_grad and model.log_s.requires_grad
    assert abs(float(model.alpha) - 0.9) < 1e-12 and abs(float(model.s) - 3.0) < 1e-12


def test_invalid_arguments():
    with pytest.raises(ValueError):
        DRN(1, 1, 2, 4, certificate="local")
    with pytest.raises(ValueError):
        DRN(1, 1, 2, 4, alpha=1.0)


def test_lstm_shapes():
    model = LSTM(2, 3, hidden_size=8)
    assert model(torch.randn(4, 12, 2)).shape == (4, 12, 3)
    assert not model.certified


@pytest.mark.parametrize("certificate", ["regional", "global"])
def test_certificate_view_of_the_direct_parametrization(certificate):
    """X = I: E = {xᵀXx ≤ 1} is the unit ball and the margin is the input condition."""
    model = DRN(1, 1, 2, 4, certificate, alpha=0.9, s=3.0)
    cert = model.certificate()
    assert cert.kind == certificate and cert.regional == (certificate == "regional")
    np.testing.assert_allclose(cert.X, np.eye(2))
    assert np.isclose(cert.sigma_u, 3.0 * np.sqrt(1 - 0.81))
    assert (np.abs(cert.H).sum() > 0) == (certificate == "regional")
    u = torch.tensor([[[1.0], [3.0]]], dtype=torch.float64)
    x = torch.tensor([[[0.0, 0.0], [0.5, 0.0]]], dtype=torch.float64)
    c = cert.margin(u, x)  # ‖u‖² - s²(1 - α² ‖x‖²)
    np.testing.assert_allclose(c.numpy(), [[1 - 9, 9 - 9 + 0.81 * 9 * 0.25]])


def test_output_half_width():
    cert = Certificate("regional", X=np.diag([1.0, 0.25]), H=np.zeros((1, 2)), s=2.0, alpha=0.9)
    # {Cx : xᵀXx ≤ 1} with C = [1, 0]: |y| ≤ 1 (s does not enter), times σ_y = 3
    assert np.isclose(cert.output_half_width(np.array([[1.0, 0.0]]), np.array([3.0])), 3.0)


def test_output_set_membership_including_degenerate_sets():
    cert = Certificate("regional", X=np.diag([1.0, 0.25]), H=np.zeros((1, 2)), s=2.0, alpha=0.9)
    C = np.array([[1.0, 0.0]])  # |y| <= 1
    inside = cert.output_inside(C, np.array([[0.5], [0.99], [1.01], [np.nan]]))
    assert inside.tolist() == [True, True, False, False]
    C2 = np.array([[1.0, 0.0], [2.0, 0.0]])  # ny > rank: the set is a segment on y2 = 2 y1
    inside = cert.output_inside(C2, np.array([[0.5, 1.0], [0.5, 1.1], [2.0, 4.0], [0.0, 0.0]]))
    assert inside.tolist() == [True, False, False, True]


def test_package_works_without_numba():
    """numba is optional (train.fast_rollout and model.type 'ren' only)."""
    code = """
import sys
sys.modules["numba"] = None  # as if it were not installed
import torch, sysid.training
from sysid.config import config_from_dict
from sysid.models import build_model
build_model(config_from_dict({}), 1, 1, 1.0)(torch.zeros(1, 5, 1, dtype=torch.float64))
try:
    build_model(config_from_dict({"model": {"type": "ren"}, "init": {"method": "identity"}}), 1, 1, 1.0)
except ImportError as exc:
    assert "numba" in str(exc)
else:
    raise AssertionError("the C-REN must ask for numba")
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
