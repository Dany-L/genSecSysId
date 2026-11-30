"""Does the model predict divergence where the system diverges, and where does it start?

Divergence count (:func:`divergence_counts`)
    Drive the model with every test trajectory, then hold the input at zero for ``padding``
    steps. A trajectory has *converged* when the final state is back at the origin,
    ‖x_N‖ ≤ eps (for the LSTM, whose hidden state has no meaning, the output ‖ŷ_N‖ ≤ eps is
    used). The converging test set should stay converged and the diverging one should
    diverge. For a regional certificate it also reports how much of the data the certificate
    covers: the trajectories whose driven input left the admissible set (c_k > 0 for some k),
    the fraction of driven steps that were admissible, and the fraction of measured outputs
    inside the certified output set {Cx : x ∈ E}.

Violation-factor sweeps (:func:`violation_sweeps`)
    Scale the excitation by increasing factors and report the *critical factor*: the
    smallest factor at which a trajectory diverges (the onset of divergence), and the
    diverged fraction per factor.

    * ``input``      -- test inputs amplified by the factor, from x0 = 0. Same reference for
      every model, and comparable to the true system when its dynamics are known.
    * ``cert_input`` -- test inputs rescaled to peak ‖u‖ = factor · σ_U from x0 = 0, with
      σ_U = s√(1 - α²) the input radius admissible everywhere in E = {x : xᵀXx ≤ s²}.
    * ``cert_state`` -- x0 on the boundary of factor · E, zero input.

    The two ``cert_*`` sweeps exist for regional certificates only. Up to factor 1 the
    certificate guarantees that no trajectory diverges (the state stays in E), so a critical
    factor close to 1 means a tight certificate and a large one a conservative certificate.

All of this assumes that zero input and zero state mean rest in the model's normalized
coordinates, i.e. an origin-preserving normalization (``scale_only`` or ``none``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from ..data import Normalizer, Split, Trajectories

Tensor = torch.Tensor


@torch.no_grad()
def rollout(model, u: Tensor, x0: Optional[Tensor] = None):
    """(y, x) with states x_0..x_N, or (y, None) for models without a state-space state."""
    model.eval()
    if hasattr(model, "simulate"):
        return model.simulate(u, x0)
    return model(u), None


def with_zero_tail(inputs: Sequence[np.ndarray], padding: int) -> Tensor:
    """Stack inputs, zero-filled to the longest one, then ``padding`` zero steps."""
    T = max(len(u) for u in inputs) + padding
    out = np.zeros((len(inputs), T, inputs[0].shape[1]))
    for i, u in enumerate(inputs):
        out[i, : len(u)] = np.nan_to_num(u)
    return torch.as_tensor(out, dtype=torch.float64)


def final_norm(model, u: Tensor, x0: Optional[Tensor] = None) -> np.ndarray:
    """‖x_N‖ (‖ŷ_N‖ without a state) per trajectory; non-finite becomes +inf."""
    y, x = rollout(model, u, x0)
    v = x[:, -1] if x is not None else y[:, -1]
    n = torch.linalg.vector_norm(v, dim=-1).cpu().numpy()
    return np.where(np.isfinite(n), n, np.inf)


def divergence_counts(model, split: Split, padding: int = 500, eps: float = 0.1
                      ) -> Dict[str, float]:
    """Counts on the (normalized) converging and diverging trajectories of ``split``."""
    cert = model.certificate() if hasattr(model, "certificate") else None
    regional = cert is not None and cert.regional
    out: Dict[str, float] = {}
    agree = total = 0
    for kind, traj in (("conv", split.conv), ("div", split.div)):
        if not len(traj):
            continue
        u = with_zero_tail(traj.u, padding)
        y, x = rollout(model, u)
        v = x[:, -1] if x is not None else y[:, -1]
        norm = torch.linalg.vector_norm(v, dim=-1).cpu().numpy()
        diverged = ~(norm <= eps)  # NaN / inf count as diverged
        n, n_div = len(traj), int(diverged.sum())
        out.update({f"{kind}/n_traj": n, f"{kind}/n_diverged": n_div,
                    f"{kind}/n_converged": n - n_div})
        agree += n_div if kind == "div" else n - n_div
        total += n
        if regional:
            c = cert.margin(u, x).cpu().numpy()
            driven = np.zeros_like(c, dtype=bool)
            for i, a in enumerate(traj.u):
                driven[i, : len(a)] = True
            admissible = (c <= 0) & driven
            out[f"{kind}/n_inadmissible"] = int((admissible.sum(1) < driven.sum(1)).sum())
            if kind == "conv":  # diverging trajectories leave the certified sets by design
                out["conv/input_coverage"] = float(admissible.sum() / driven.sum())
                C = model.matrices()["C"].detach().cpu().numpy()
                y_meas = np.concatenate(traj.y)
                y_meas = y_meas[np.isfinite(y_meas).all(1)]
                out["conv/output_coverage"] = float(cert.output_inside(C, y_meas).mean())
    if total:
        out["stability_agreement"] = agree / total
    return out


# --------------------------------------------------------------------------- sweeps


@dataclass
class Sweep:
    """Fraction of diverged trajectories per factor (model and, optionally, true system)."""

    factors: List[float]
    model: List[float]
    true: Optional[List[float]] = None

    @staticmethod
    def critical(fracs: Optional[Sequence[float]], factors):
        """Smallest factor with a diverged trajectory; ``None`` if none diverged."""
        if fracs is None:
            return None
        return next((f for f, p in zip(factors, fracs) if p > 0), None)

    @staticmethod
    def stable_up_to(fracs: Sequence[float], factors) -> float:
        """Largest factor below which nothing diverged (the largest factor tested if nothing
        diverged at all, 0 if already the smallest one diverged); always defined, so runs
        can be sorted by it."""
        stable = 0.0
        for f, p in zip(factors, fracs):
            if p > 0:
                break
            stable = f
        return stable

    def metrics(self, prefix: str) -> Dict[str, float]:
        """``critical_factor`` (only if something diverged) and ``stable_up_to``, for the
        model and, if simulated, the true system (``true_*``)."""
        out = {f"{prefix}/stable_up_to": self.stable_up_to(self.model, self.factors)}
        crit = self.critical(self.model, self.factors)
        if crit is not None:
            out[f"{prefix}/critical_factor"] = crit
        if self.true is not None:
            out[f"{prefix}/true_stable_up_to"] = self.stable_up_to(self.true, self.factors)
            crit_true = self.critical(self.true, self.factors)
            if crit_true is not None:
                out[f"{prefix}/true_critical_factor"] = crit_true
        return out


def _true_diverged(spec, u_phys: np.ndarray, eps: float, thresh: float) -> bool:
    X, _, diverged = spec.simulate(np.zeros(spec.state_dim), u_phys, diverge_thresh=thresh)
    return bool(diverged or not np.isfinite(X[-1]).all() or np.linalg.norm(X[-1]) > eps)


def violation_sweeps(
    model,
    test: Trajectories,
    normalizer: Normalizer,
    factors: Sequence[float],
    n_traj: int = 20,
    horizon: int = 400,
    padding: int = 500,
    eps: float = 0.1,
    true_dynamics=None,
    seed: int = 0,
) -> Dict[str, Sweep]:
    """Run the sweeps on the first ``n_traj`` (normalized) test inputs, ``horizon`` steps each.

    ``true_dynamics`` (a :class:`~sysid.evaluation.true_dynamics.TrueDynamicsSpec`) adds the
    true system to the ``input`` sweep. Both start at x0 = 0, which is the same point in the
    model's and in the physical coordinates.
    """
    factors = sorted(float(f) for f in factors)
    base = [u[:horizon] for u in test.u[:n_traj]]
    sweeps: Dict[str, Sweep] = {}

    def run_inputs(scaled: List[np.ndarray]) -> float:
        return float((final_norm(model, with_zero_tail(scaled, padding)) > eps).mean())

    model_fracs, true_fracs = [], [] if true_dynamics is not None else None
    for f in factors:
        scaled = [f * u for u in base]
        model_fracs.append(run_inputs(scaled))
        if true_dynamics is not None:
            thresh = 10.0 * max(1.0, float(np.abs(np.concatenate(test.y)).max())
                                * float(np.max(normalizer.y_std)))
            flags = [_true_diverged(true_dynamics,
                                    np.concatenate([normalizer.u_inverse(u)[:, 0],
                                                    np.zeros(padding)]), eps, thresh)
                     for u in scaled]
            true_fracs.append(float(np.mean(flags)))
    sweeps["input"] = Sweep(factors, model_fracs, true_fracs)

    cert = model.certificate() if hasattr(model, "certificate") else None
    if cert is None or not cert.regional:
        return sweeps

    peaks = [float(np.linalg.norm(u, axis=1).max()) or 1.0 for u in base]
    sweeps["cert_input"] = Sweep(factors, [
        run_inputs([f * cert.sigma_u * u / p for u, p in zip(base, peaks)]) for f in factors])

    # x0 on {xᵀXx = (f s)²}: unit directions mapped through X^{-1/2}
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_traj, cert.X.shape[0]))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    Lx = np.linalg.cholesky(cert.X)
    directions = np.linalg.solve(Lx.T, z.T).T  # dᵀ X d = 1
    u0 = torch.zeros(n_traj, horizon + padding, base[0].shape[1], dtype=torch.float64)
    radius = cert.s
    state_fracs = []
    for f in factors:
        x0 = torch.as_tensor(f * radius * directions, dtype=torch.float64)
        state_fracs.append(float((final_norm(model, u0, x0) > eps).mean()))
    sweeps["cert_state"] = Sweep(factors, state_fracs)
    return sweeps


def sweep_metrics(sweeps: Dict[str, Sweep], prefix: str = "rv") -> Dict[str, float]:
    out: Dict[str, float] = {}
    for name, sweep in sweeps.items():
        out.update(sweep.metrics(f"{prefix}/{name}"))
    return out


def sweep_table(sweeps: Dict[str, Sweep]) -> Dict[str, dict]:
    """JSON-friendly summary (``critical_factor`` is ``inf`` if never reached)."""
    out = {}
    for name, s in sweeps.items():
        crit = Sweep.critical(s.model, s.factors)
        out[name] = {"factors": s.factors, "diverged_frac": s.model,
                     "critical_factor": math.inf if crit is None else crit}
        if s.true is not None:
            crit_t = Sweep.critical(s.true, s.factors)
            out[name].update({"true_diverged_frac": s.true,
                              "true_critical_factor": math.inf if crit_t is None else crit_t})
    return out
