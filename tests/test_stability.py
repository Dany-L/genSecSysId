"""Divergence counts and violation-factor sweeps."""

import numpy as np
import pytest
import torch

from sysid.data import Split, Trajectories
from sysid.evaluation.stability import (Sweep, boundary_points, divergence_counts, final_norm,
                                        input_margin, output_margins, rest_output, rollout,
                                        sweep_metrics, sweep_table, tail_distance,
                                        violation_sweeps, with_zero_tail)
from sysid.models import LSTM, DirectDRN, FreeDRN
from sysid.models.drn import Certificate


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


def test_escape_test_classifies_the_zero_input_tail():
    kick = [np.r_[1.0, np.zeros(4)], np.r_[0.5, np.zeros(9)]]
    split = Split(conv=_traj([np.zeros(5)]), div=_traj(kick))
    stable = divergence_counts(_scalar_drn(0.5), split, padding=50, eps=0.1)
    assert stable["conv/n_diverged"] == 0 and stable["div/n_diverged"] == 0
    assert stable["div/n_converged"] == 2 and stable["stability_agreement"] == pytest.approx(1 / 3)
    unstable = divergence_counts(_scalar_drn(1.5), split, padding=50, eps=0.1)
    assert unstable["conv/n_diverged"] == 0 and unstable["div/n_diverged"] == 2
    assert unstable["stability_agreement"] == 1.0
    assert "conv/n_inadmissible" not in unstable  # no certificate: nothing certified
    assert unstable["conv/n_certified"] == 0 and unstable["div/n_certified"] == 0
    assert unstable["conv/mu_u_min"] == 0 and unstable["div/mu_u_max"] == 0
    assert unstable["conv/mu_y_min"] == 0


def _rotation():
    """Undamped: x+ = R x + (u, 0) with R the rotation by 90°, y = x_1. After a kick the
    output cycles 1, 0, -1, 0, ... forever, so it is 0 on every other sample."""
    m = FreeDRN(1, 1, 2, 1)
    with torch.no_grad():
        m.A.copy_(torch.tensor([[0.0, -1.0], [1.0, 0.0]]))
        m.B.copy_(torch.tensor([[1.0], [0.0]]))
        m.C.copy_(torch.tensor([[1.0, 0.0]]))
    return m


def test_the_tail_window_catches_an_output_that_still_oscillates():
    split = Split(conv=_traj([[1.0]]), div=Trajectories())  # tail ends on a zero sample
    last_sample = divergence_counts(_rotation(), split, padding=20, eps=0.1, window=1)
    assert last_sample["conv/n_diverged"] == 0  # the single sample is fooled
    window = divergence_counts(_rotation(), split, padding=20, eps=0.1, window=4)
    assert window["conv/n_diverged"] == 1


def test_every_trajectory_gets_its_own_zero_tail():
    """x+ = 0.9 x + u, y = x: after a kick |y| decays as 0.9^k. The short trajectory is still
    at 0.9^19 > eps at the end of its own 20 zero steps, whatever the batch holds (padded to
    the longest input it would have 119 zero steps and pass as returned)."""
    short, long_ = np.r_[1.0], np.r_[1.0, np.zeros(99)]
    model = _scalar_drn(0.9)
    alone = divergence_counts(model, Split(_traj([short]), Trajectories()), padding=20,
                              eps=0.1, window=1)
    both = divergence_counts(model, Split(_traj([short, long_]), Trajectories()), padding=20,
                             eps=0.1, window=1)
    assert alone["conv/n_diverged"] == 1 and both["conv/n_diverged"] == 1
    assert alone["conv/mu_return_min"] == pytest.approx(0.1 / 0.9**19, rel=1e-9)
    assert both["conv/mu_return_min"] == pytest.approx(alone["conv/mu_return_min"], rel=1e-12)


def test_return_margins_grade_the_escape_test():
    kick = [np.r_[1.0, np.zeros(4)], np.r_[0.5, np.zeros(9)]]
    split = Split(conv=_traj([np.zeros(5)]), div=_traj(kick))
    stable = divergence_counts(_scalar_drn(0.5), split, padding=50, eps=0.1)
    assert stable["conv/mu_return_min"] == np.inf  # zero input: exactly at rest
    assert stable["div/mu_return_max"] > 1  # both kicks returned
    unstable = divergence_counts(_scalar_drn(1.5), split, padding=50, eps=0.1)
    assert unstable["div/mu_return_max"] < 1e-6  # both escaped, far beyond eps


def test_tail_distance_rejects_ends_outside_the_rollout():
    y = torch.zeros(2, 10, 1)
    with pytest.raises(ValueError):
        tail_distance(y, 4, ends=[3, 10])
    with pytest.raises(ValueError):
        tail_distance(y, 4, ends=[5, 11])


def test_divergence_counts_on_the_one_d_plant():
    """Inputs that push |x| past the basin (1.1) diverge, small ones decay."""
    split = Split(conv=_traj([0.05 * np.ones(20)]), div=_traj([0.6 * np.ones(20)]))
    out = divergence_counts(_one_d_plant(), split, padding=200, eps=0.1)
    assert out["conv/n_diverged"] == 0 and out["div/n_diverged"] == 1


def test_nonfinite_rollouts_count_as_diverged():
    split = Split(conv=_traj([np.r_[1.0, np.zeros(3)]]), div=Trajectories())
    out = divergence_counts(_scalar_drn(1e6), split, padding=200, eps=0.1)
    assert out["conv/n_diverged"] == 1 and "div/n_traj" not in out


def test_an_output_offset_at_rest_is_not_an_escape():
    """The escape test measures against the model's own rest response, so an LSTM whose
    output is 0.5 at rest (> eps) returns; the legacy final_norm still sees the 0.5."""
    torch.manual_seed(0)
    model = LSTM(1, 1, hidden_size=3)
    with torch.no_grad():
        model.fc.weight.zero_()
        model.fc.bias.fill_(0.5)
    norms = final_norm(model, with_zero_tail([np.zeros((5, 1))], 10))
    assert np.allclose(norms, 0.5)
    out = divergence_counts(model, Split(_traj([np.ones(5)]), Trajectories()), padding=10)
    assert out["conv/n_diverged"] == 0
    assert out["conv/n_certified"] == 0 and out["conv/mu_u_min"] == 0


class _Offset(torch.nn.Module):
    """A DRN with an output bias: y = C x + b (no simulate(), so the rollout uses forward)."""

    def __init__(self, inner, b):
        super().__init__()
        self.inner, self.b = inner, b

    def forward(self, u):
        return self.inner(u) + self.b


def test_the_rest_response_is_subtracted_but_divergence_still_escapes():
    kick = Split(conv=_traj([np.r_[1.0, np.zeros(4)]]), div=Trajectories())
    biased = divergence_counts(_Offset(_scalar_drn(0.5), 0.5), kick, padding=50, eps=0.1)
    assert biased["conv/n_diverged"] == 0  # decays to its rest output 0.5
    unstable = divergence_counts(_Offset(_scalar_drn(1.5), 0.5), kick, padding=50, eps=0.1)
    assert unstable["conv/n_diverged"] == 1
    rest = rest_output(_Offset(_scalar_drn(0.5), 0.5), 7, 1)
    assert rest.shape == (1, 7, 1) and torch.allclose(rest, torch.full_like(rest, 0.5))


def test_regional_certificate_coverage():
    torch.manual_seed(0)
    model = DirectDRN(1, 1, 2, 4, "regional", alpha=0.9, s=1.0)
    small, large = 0.1 * np.ones(30), 3.0 * np.ones(30)  # ‖u‖ > s = 1 is never admissible
    out = divergence_counts(model, Split(_traj([small]), _traj([large])), padding=20)
    assert out["conv/n_inadmissible"] == 0 and out["div/n_inadmissible"] == 1
    assert out["conv/input_coverage"] == 1.0 and 0.0 <= out["conv/output_coverage"] <= 1.0
    assert "div/input_coverage" not in out  # diverging data leaves the sets by design
    assert out["conv/n_certified"] == 1 and out["div/n_certified"] == 0
    assert out["conv/mu_u_min"] >= 1.0 and out["div/mu_u_max"] <= 1 / 3  # γ ≥ ‖u‖/s = 3
    assert (out["conv/mu_y_min"] >= 1.0) == (out["conv/output_coverage"] == 1.0)


def test_a_global_certificate_admits_everything():
    model = DirectDRN(1, 1, 2, 4, "global", alpha=0.95, s=0.3)
    out = divergence_counts(model, Split(_traj([np.ones(10)]), _traj([5.0 * np.ones(10)])),
                            padding=20)
    assert out["conv/n_certified"] == 1 and out["div/n_certified"] == 1
    assert out["conv/mu_u_min"] == np.inf and out["div/mu_u_max"] == np.inf
    assert out["conv/mu_y_min"] == np.inf and "conv/n_inadmissible" not in out


def test_input_gauge_by_hand():
    """γ = max(√(xᵀXx), √(α² xᵀXx + ‖u‖²/s²)): finite outside E, ∞ for a NaN state."""
    cert = Certificate("regional", X=np.eye(1), H=np.zeros((1, 1)), s=2.0, alpha=0.5)
    u = torch.tensor([1.0, 1.0, 0.1, 0.0, 1.0], dtype=torch.float64).reshape(1, 5, 1)
    x = torch.tensor([0.0, 0.5, 1.5, 0.2, np.nan], dtype=torch.float64).reshape(1, 5, 1)
    g = cert.input_gauge(u, x).numpy()[0]
    np.testing.assert_allclose(g, [0.5, np.sqrt(0.25 * 0.25 + 0.25), 1.5, 0.2, np.inf])


def test_input_gauge_is_the_gauge_of_the_admissible_set():
    """γ ≤ 1 iff x ∈ E and u ∈ U(x) (margin c ≤ 0); γ(λx, λu) = λ γ(x, u)."""
    rng = np.random.default_rng(0)
    cert = Certificate("regional", X=np.diag([1.0, 4.0]), H=np.zeros((1, 2)), s=0.7, alpha=0.9)
    u = torch.as_tensor(rng.normal(size=(1, 2000, 1)))
    x = torch.as_tensor(rng.normal(scale=0.6, size=(1, 2000, 2)))
    g = cert.input_gauge(u, x)[0].numpy()
    quad = np.einsum("ti,ij,tj->t", x[0].numpy(), cert.X, x[0].numpy())
    admissible = (quad <= 1.0) & (cert.margin(u, x)[0].numpy() <= 0.0)
    assert 0 < admissible.sum() < len(g)
    np.testing.assert_array_equal(g <= 1.0, admissible)
    np.testing.assert_allclose(cert.input_gauge(3.0 * u, 3.0 * x)[0].numpy(), 3.0 * g)


def test_input_margin_is_one_over_the_largest_gauge():
    """Every driven step counts, the ones outside E with their (finite) γ."""
    assert input_margin(np.array([0.5, 0.25])) == 2.0  # certified
    assert input_margin(np.array([0.5, 1.25, 4.0, 0.1])) == 0.25  # outside E, back at k = 3
    assert input_margin(np.array([0.5, np.inf])) == 0.0  # non-finite state
    assert input_margin(np.array([])) == np.inf  # nothing driven: nothing violated


def test_mu_u_is_the_input_scale_margin_of_a_linear_model():
    """The states of a linear model scale with its input, so the input scaled by µ_u is just
    admissible at every step."""
    model = _scalar_drn(0.9)  # x+ = 0.9 x + u
    cert = Certificate("regional", X=np.eye(1), H=np.zeros((1, 1)), s=0.5, alpha=0.95)
    u = torch.as_tensor(np.sin(np.arange(40) / 3.0).reshape(1, 40, 1))

    def worst(scale):
        _, x = rollout(model, scale * u)
        return cert.input_gauge(scale * u, x).max().item()

    mu = 1.0 / worst(1.0)
    assert 0 < mu < 1  # inadmissible at full scale
    assert worst(mu) == pytest.approx(1.0)
    assert worst(0.99 * mu) < 1.0 < worst(1.01 * mu)


def test_output_gauge_and_margins_by_hand():
    """g_y(y) = √(yᵀ(C X⁻¹ Cᵀ)⁻¹y): with X = 4 (E = {|x| ≤ 1/2}) and C = 1 the output set is
    |y| ≤ 1/2, so g_y = 2|y|; outside the range of C (ny > nx) and for NaN y it is ∞."""
    cert = Certificate("regional", X=np.array([[4.0]]), H=np.zeros((1, 1)), s=1.0, alpha=0.5)
    C = np.array([[1.0]])
    np.testing.assert_allclose(cert.output_gauge(C, np.array([[0.25], [-1.0], [np.nan]])),
                               [0.5, 2.0, np.inf])
    np.testing.assert_allclose(output_margins(cert, C, [np.array([[0.1], [0.2]]),
                                                        np.array([[1.0]])]), [2.5, 0.5])
    flat = Certificate("regional", X=np.eye(1), H=np.zeros((1, 1)), s=1.0, alpha=0.5)
    C2 = np.array([[1.0], [1.0]])  # outputs on the line y1 = y2 only
    np.testing.assert_allclose(flat.output_gauge(C2, np.array([[0.5, 0.5], [1.0, 0.0]])),
                               [0.5, np.inf])
    assert list(flat.output_inside(C2, np.array([[0.5, 0.5], [1.0, 0.0]]))) == [True, False]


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
