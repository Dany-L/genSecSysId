"""Divergence counts and violation-factor sweeps."""

import numpy as np
import pytest
import torch

from sysid.data import Split, Trajectories
from sysid.evaluation.stability import (Sweep, boundary_points, divergence_counts, final_norm,
                                        sweep_metrics, sweep_table, violation_sweeps,
                                        with_zero_tail)
from sysid.models import LSTM, DirectDRN, FreeDRN


def _scalar_drn(a, b2=0.0, c2=1.0):
    """x+ = a x + u + b2 dzn(c2 x), y = x (FreeDRN with nx = nz = 1)."""
    m = FreeDRN(1, 1, 1, 1)
    with torch.no_grad():
        for name, v in (("A", a), ("B", 1.0), ("B2", b2), ("C", 1.0), ("C2", c2), ("D21", 0.0)):
            getattr(m, name).fill_(v)
    return m


def _one_d_plant():
    """The 1-D benchmark plant x+ = 0.9 x + u + 1.1 dzn(x) as a DRN."""
    return _scalar_drn(0.9, b2=1.1)


def _traj(inputs):
    return Trajectories([np.asarray(u, float).reshape(-1, 1) for u in inputs],
                        [np.asarray(u, float).reshape(-1, 1) for u in inputs])


def test_with_zero_tail_pads_to_the_longest_then_appends_zeros():
    u = with_zero_tail([np.ones((3, 1)), np.array([[1.0], [np.nan]])], padding=4)
    assert u.shape == (2, 7, 1)
    assert u[1, 1:].abs().sum() == 0 and u[0, :3].sum() == 3 and u[0, 3:].sum() == 0


def test_divergence_counts_classify_the_final_state():
    kick = [np.r_[1.0, np.zeros(4)], np.r_[0.5, np.zeros(9)]]
    split = Split(conv=_traj([np.zeros(5)]), div=_traj(kick))
    stable = divergence_counts(_scalar_drn(0.5), split, padding=50, eps=0.1)
    assert stable["conv/n_diverged"] == 0 and stable["div/n_diverged"] == 0
    assert stable["div/n_converged"] == 2 and stable["stability_agreement"] == pytest.approx(1 / 3)
    unstable = divergence_counts(_scalar_drn(1.5), split, padding=50, eps=0.1)
    assert unstable["conv/n_diverged"] == 0 and unstable["div/n_diverged"] == 2
    assert unstable["stability_agreement"] == 1.0
    assert "conv/n_inadmissible" not in unstable  # no certificate


def test_divergence_counts_on_the_one_d_plant():
    """Inputs that push |x| past the basin (1.1) diverge, small ones decay."""
    split = Split(conv=_traj([0.05 * np.ones(20)]), div=_traj([0.6 * np.ones(20)]))
    out = divergence_counts(_one_d_plant(), split, padding=200, eps=0.1)
    assert out["conv/n_diverged"] == 0 and out["div/n_diverged"] == 1


def test_nonfinite_rollouts_count_as_diverged():
    split = Split(conv=_traj([np.r_[1.0, np.zeros(3)]]), div=Trajectories())
    out = divergence_counts(_scalar_drn(1e6), split, padding=200, eps=0.1)
    assert out["conv/n_diverged"] == 1 and "div/n_traj" not in out


def test_lstm_is_classified_by_its_output():
    torch.manual_seed(0)
    model = LSTM(1, 1, hidden_size=3)
    with torch.no_grad():
        model.fc.weight.zero_()
        model.fc.bias.fill_(0.5)  # constant output 0.5 > eps: never "converges"
    norms = final_norm(model, with_zero_tail([np.zeros((5, 1))], 10))
    assert np.allclose(norms, 0.5)


def test_regional_certificate_coverage():
    torch.manual_seed(0)
    model = DirectDRN(1, 1, 2, 4, "regional", alpha=0.9, s=1.0)
    small, large = 0.1 * np.ones(30), 3.0 * np.ones(30)  # ‖u‖ > s = 1 is never admissible
    out = divergence_counts(model, Split(_traj([small]), _traj([large])), padding=20)
    assert out["conv/n_inadmissible"] == 0 and out["div/n_inadmissible"] == 1
    assert out["conv/input_coverage"] == 1.0 and 0.0 <= out["conv/output_coverage"] <= 1.0
    assert "div/input_coverage" not in out  # diverging data leaves the sets by design


def test_sweep_critical_factor_is_the_onset():
    m = Sweep([1.0, 2.0, 5.0], [0.0, 0.1, 0.0]).metrics("rv/input")
    assert m == {"rv/input/critical_factor": 2.0, "rv/input/stable_up_to": 1.0}
    never = Sweep([1.0, 2.0], [0.0, 0.0]).metrics("rv/x")
    assert "rv/x/critical_factor" not in never and never["rv/x/stable_up_to"] == 2.0
    assert Sweep([1.0, 2.0], [0.5, 1.0]).metrics("rv/y")["rv/y/stable_up_to"] == 0.0
    assert sweep_table({"x": Sweep([1.0], [0.0])})["x"]["critical_factor"] == np.inf


def test_input_sweep_finds_the_onset_on_the_one_d_plant():
    test = _traj([0.02 * np.sin(np.linspace(0, 6, 60))] * 3)  # DC gain 10: |x| stays < 1.1
    sweeps = violation_sweeps(_one_d_plant(), test, factors=[1.0, 2.0, 4.0, 8.0],
                              n_traj=3, horizon=60, padding=200)
    assert set(sweeps) == {"input"}  # no certificate: no cert_* sweeps
    fracs = sweeps["input"].model
    assert fracs[0] == 0.0 and fracs[-1] == 1.0
    m = sweep_metrics(sweeps)
    assert m["rv/input/critical_factor"] == next(f for f, p in zip([1, 2, 4, 8], fracs) if p)


@pytest.mark.parametrize("scale", [0.3, 2.0])
def test_certificate_sweeps_respect_the_guarantee(scale):
    """Up to factor 1 nothing diverges: x0 in E = {xᵀXx ≤ 1} with zero input, or inputs
    with peak ≤ σ_U = s√(1-α²) from the origin -- and the inputs do stay admissible."""
    g = torch.Generator().manual_seed(2)
    model = DirectDRN(1, 1, 2, 6, "regional", alpha=0.95, s=2.0)
    model.sample_free_parameters(scale, generator=g)
    cert = model.certificate()
    test = _traj([np.sin(np.linspace(0, 8, 80))] * 4)
    sweeps = violation_sweeps(model, test, factors=[0.5, 1.0], n_traj=4, horizon=80,
                              padding=300)
    assert set(sweeps) == {"input", "cert_input", "cert_state"}
    assert sweeps["cert_input"].model == [0.0, 0.0]
    assert sweeps["cert_state"].model == [0.0, 0.0]
    assert np.isclose(cert.sigma_u, 2.0 * np.sqrt(1 - 0.95**2))
    u = cert.sigma_u * torch.as_tensor(test.u[0][None])  # peak exactly σ_U
    _, x = model.simulate(u)
    assert (cert.margin(u, x) <= 1e-9).all()


def test_cert_state_starts_on_the_boundary_of_the_invariant_set():
    """x0 for the cert_state sweep lies on ∂E = {xᵀXx = 1}: the unit sphere for X = I (direct
    parametrization) and {xᵀP⁻¹x = s²} for X = P⁻¹/s² (interior point)."""
    d = boundary_points(np.eye(2), 50, seed=0)
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0)
    P, s = np.array([[2.0, 0.3], [0.3, 0.5]]), 3.0
    d = boundary_points(np.linalg.inv(P) / s**2, 50, seed=1)
    np.testing.assert_allclose(np.einsum("ni,ij,nj->n", d, np.linalg.inv(P), d), s**2)
