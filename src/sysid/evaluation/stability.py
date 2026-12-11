"""Does the model predict divergence where the system diverges, and where does it start?

Escape test and certification (:func:`divergence_counts`)
    *Escape test*: drive the model from x0 = 0 with every trajectory's input, then hold the
    input at zero for ``padding`` steps (N_z), the same for every trajectory whatever its
    length. The prediction *returns to rest* if d_i = max_k ‖ŷ_k - ŷ⁰_k‖ ≤ eps over the last
    ``window`` steps of its own tail (:func:`tail_distance`; normalized units, the same test
    for every model class); otherwise it *escapes* (``n_diverged``; NaN / inf escape too).
    ŷ⁰ is the model's own rest response (:func:`rest_output`: zero input from x0 = 0, same
    steps), so an output offset at rest (biases, e.g. LSTM, S4D) does not count as an
    escape; without biases ŷ⁰ = 0. A window instead of the last sample keeps an output that
    still oscillates from passing as returned at a zero crossing. The converging
    trajectories should return, the diverging ones escape; ending at another equilibrium or
    attractor (outside the region the data covers) is an escape, not an error. The return
    margin µ_ret = eps / d_i (≥ 1: returned) grades the verdict like µ_u:
    ``conv/mu_return_min`` (all returned iff ≥ 1), ``div/mu_return_max`` (all escaped iff
    < 1). N_z has to be long enough that a slow return (e.g. a globally stable model with α
    close to 1, ‖x_k‖ ≤ αᵏ‖x_N‖) is not mistaken for an escape.

    *Certification* (regional certificate, invariant set E = {xᵀXx ≤ 1}, X = I for the direct
    parametrization, input set U(x) = {‖u‖² ≤ s²(1 - α² xᵀXx)}): per trajectory the input
    margin µ_u = 1 / max_k γ(x_k, u_k) over its driven steps k = 0..N-1
    (:func:`input_margin`). Here γ(x, u) = max(√(xᵀXx), √(α² xᵀXx + ‖u‖²/s²)) is the gauge of
    the admissible set {(x, u) : x ∈ E, u ∈ U(x)} (:meth:`Certificate.input_gauge`).
    - µ_u is the largest factor by which all states and inputs of the trajectory can be
      scaled together with every step staying admissible.
    - From x0 = 0, the trajectory is certified iff µ_u ≥ 1: every step is admissible, so the
      state never leaves E.
    - γ is finite outside E, so a trajectory that leaves E is graded by how far it goes out.
    - For a model whose state scales with its input (linear, or positively homogeneous),
      µ_u is exactly the largest factor by which the input can be scaled.
    The per-step ratio ‖u_k‖ / (s√(1 - α² x_kᵀXx_k)) used before 8 Dec 2026 is not suited to
    this: its bound shrinks by up to √(1 - α²) at the boundary of E. A trajectory whose input
    needed to shrink by only 1.9x got µ_u = 0.09 that way.

    Per converging trajectory the output margin
    µ_y = 1 / max_k g_y(y_k) over its measured outputs, g_y(y) = √(yᵀYy) with
    Y = (C X⁻¹ Cᵀ)⁻¹; all outputs lie in the certified output set {Cx : x ∈ E} iff µ_y ≥ 1.
    Reported: ``conv/mu_u_min``, ``div/mu_u_max``, ``{conv,div}/n_certified``,
    ``conv/mu_y_min``. Without a certificate nothing is certified (µ = 0); a global
    certificate admits every input and output (µ = ∞). Regional only: ``n_inadmissible``
    (= n_traj - n_certified), and the pooled shares ``conv/input_coverage`` (admissible driven
    steps, γ ≤ 1) and ``conv/output_coverage`` (measured outputs inside the output set).

Violation-factor sweeps (:func:`violation_sweeps`)
    Scale the excitation by increasing factors and report the *critical factor*: the
    smallest factor at which a trajectory diverges (the onset of divergence), and the
    diverged fraction per factor.

    * ``input``      -- test inputs amplified by the factor, from x0 = 0. Same reference for
      every model.
    * ``cert_input`` -- test inputs rescaled to peak ‖u‖ = factor · σ_U from x0 = 0, with
      σ_U = s√(1 - α²) the input radius admissible everywhere in E = {x : xᵀXx ≤ 1}.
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

from ..data import Split, Trajectories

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
    """‖x_N‖ (‖ŷ_N‖ without a state) per trajectory; non-finite becomes +inf. The criterion of
    the earlier divergence count, kept for the evaluation table of old runs."""
    y, x = rollout(model, u, x0)
    v = x[:, -1] if x is not None else y[:, -1]
    n = torch.linalg.vector_norm(v, dim=-1).cpu().numpy()
    return np.where(np.isfinite(n), n, np.inf)


def tail_window(window: int, padding: int) -> int:
    """The escape test's window, within the zero-input tail (the last sample if there is
    none)."""
    return max(1, min(int(window), int(padding)))


def rest_output(model, steps: int, nu: int) -> Tensor:
    """ŷ⁰ (1, steps, ny): the output for zero input from x0 = 0, the model's rest. Zero for a
    model without biases; NaN / inf if the model leaves the floats even at rest."""
    y, _ = rollout(model, torch.zeros(1, int(steps), int(nu), dtype=torch.float64))
    return y


def tail_ends(lengths: Sequence[int], padding: int) -> np.ndarray:
    """Where each trajectory's own zero-input tail ends: its input length + ``padding``
    (:func:`with_zero_tail` pads to the longest input, so the batch runs longer)."""
    return np.asarray(lengths, dtype=np.int64) + int(padding)


def tail_distance(y: Tensor, window: int, y_rest: Optional[Tensor] = None,
                  ends: Optional[Sequence[int]] = None) -> np.ndarray:
    """d_i = max_k ‖ŷ_k - ŷ⁰_k‖ per trajectory over the ``window`` steps before ``ends[i]``
    (exclusive; default: the last ``window`` steps of ``y`` (batch, T, ny)), with
    ŷ⁰ = ``y_rest`` (1, T, ny; zero if None). NaN / inf give ∞."""
    b, T = y.shape[0], y.shape[1]
    w = max(1, int(window))
    end = (torch.full((b,), T, dtype=torch.long) if ends is None
           else torch.as_tensor(np.asarray(ends), dtype=torch.long))
    if bool((end < w).any()) or bool((end > T).any()):
        raise ValueError(f"tail ends must lie in [{w}, {T}], got {end.tolist()}")
    idx = (end[:, None] - w + torch.arange(w)[None, :]).to(y.device)  # (batch, w)
    d = y[torch.arange(b, device=y.device)[:, None], idx]
    if y_rest is not None:
        d = d - y_rest[0].to(device=d.device, dtype=d.dtype)[idx]
    n = torch.linalg.vector_norm(d, dim=-1).max(dim=1).values.cpu().numpy()
    return np.where(np.isfinite(n), n, np.inf)


def escaped_outputs(y: Tensor, eps: float, window: int, y_rest: Optional[Tensor] = None,
                    ends: Optional[Sequence[int]] = None) -> np.ndarray:
    """Per trajectory: True unless d_i ≤ eps (:func:`tail_distance`); NaN / inf escape."""
    return ~(tail_distance(y, window, y_rest, ends) <= eps)


def escaped(model, u: Tensor, x0: Optional[Tensor] = None, eps: float = 0.1,
            window: int = 1, ends: Optional[Sequence[int]] = None) -> np.ndarray:
    """The escape test (:func:`escaped_outputs`, relative to :func:`rest_output`) of the
    rollout from ``x0`` (zero if None); ``u`` must end with the zero-input tail, which ends
    at ``ends`` per trajectory (default: the end of ``u``)."""
    y, _ = rollout(model, u, x0)
    return escaped_outputs(y, eps, window, rest_output(model, u.shape[1], u.shape[2]), ends)


def margins(worst: np.ndarray) -> np.ndarray:
    """µ = 1 / worst gauge per trajectory (∞ if the worst gauge is 0, 0 if it is ∞)."""
    with np.errstate(divide="ignore"):
        return np.where(worst > 0, 1.0 / worst, np.inf)


def input_margin(g: np.ndarray) -> float:
    """µ_u of one trajectory: 1 / max γ over its driven steps. γ is the gauge from
    :meth:`Certificate.input_gauge`, ∞ for a non-finite state, which gives µ_u = 0. With no
    driven steps µ_u = ∞."""
    return float(margins(np.array([g.max() if len(g) else 0.0]))[0])


def output_margins(cert, C: np.ndarray, outputs: Sequence[np.ndarray]) -> np.ndarray:
    """µ_y per trajectory: 1 / max_k g_y(y_k) over its finite measured outputs."""
    worst = []
    for y in outputs:
        y = np.asarray(y, dtype=float)
        y = y[np.isfinite(y).all(1)]
        worst.append(cert.output_gauge(C, y).max() if len(y) else 0.0)
    return margins(np.asarray(worst, dtype=float))


def divergence_counts(model, split: Split, padding: int = 500, eps: float = 0.1,
                      window: int = 100) -> Dict[str, float]:
    """Escape test and certification on the (normalized) converging and diverging
    trajectories of ``split`` (module docstring)."""
    cert = model.certificate() if hasattr(model, "certificate") else None
    kind = "none" if cert is None else cert.kind
    w = tail_window(window, padding)
    out: Dict[str, float] = {}
    agree = total = 0
    for name, traj in (("conv", split.conv), ("div", split.div)):
        if not len(traj):
            continue
        u = with_zero_tail(traj.u, padding)
        y, x = rollout(model, u)
        lengths = [len(a) for a in traj.u]
        d = tail_distance(y, w, rest_output(model, u.shape[1], u.shape[2]),
                          tail_ends(lengths, padding))
        esc = ~(d <= eps)
        n, n_esc = len(traj), int(esc.sum())
        out.update({f"{name}/n_traj": n, f"{name}/n_diverged": n_esc,
                    f"{name}/n_converged": n - n_esc})
        mu_r = margins(d / eps)  # ≥ 1: returned
        out[f"{name}/mu_return_min" if name == "conv" else f"{name}/mu_return_max"] = float(
            mu_r.min() if name == "conv" else mu_r.max())
        agree += n_esc if name == "div" else n - n_esc
        total += n
        if kind == "regional":  # γ on the driven steps k < N_i of each trajectory
            g = [row[:k] for row, k in zip(cert.input_gauge(u, x).cpu().numpy(), lengths)]
            mu_u = np.array([input_margin(gi) for gi in g])
        else:  # global: every input admissible; none: nothing certified
            mu_u = np.full(n, np.inf if kind == "global" else 0.0)
        n_cert = int((mu_u >= 1.0).sum())
        out[f"{name}/n_certified"] = n_cert
        out[f"{name}/mu_u_min" if name == "conv" else f"{name}/mu_u_max"] = float(
            mu_u.min() if name == "conv" else mu_u.max())
        if kind == "regional":
            out[f"{name}/n_inadmissible"] = n - n_cert
        if name != "conv":
            continue  # diverging trajectories leave the certified sets by design
        if kind == "regional":
            C = model.matrices()["C"].detach().cpu().numpy()
            out["conv/mu_y_min"] = float(output_margins(cert, C, traj.y).min())
            out["conv/input_coverage"] = float((np.concatenate(g) <= 1.0).mean())
            y_meas = np.concatenate(traj.y)
            y_meas = y_meas[np.isfinite(y_meas).all(1)]
            out["conv/output_coverage"] = float(cert.output_inside(C, y_meas).mean())
        else:
            out["conv/mu_y_min"] = np.inf if kind == "global" else 0.0
    if total:
        out["stability_agreement"] = agree / total
    return out


# --------------------------------------------------------------------------- sweeps


@dataclass
class Sweep:
    """Fraction of diverged trajectories per factor."""

    factors: List[float]
    model: List[float]

    @staticmethod
    def critical(fracs: Sequence[float], factors) -> Optional[float]:
        """Smallest factor with a diverged trajectory; ``None`` if none diverged."""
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
        """``critical_factor`` (only if something diverged) and ``stable_up_to``."""
        out = {f"{prefix}/stable_up_to": self.stable_up_to(self.model, self.factors)}
        crit = self.critical(self.model, self.factors)
        if crit is not None:
            out[f"{prefix}/critical_factor"] = crit
        return out


def boundary_points(X: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """``n`` random points d on ∂E = {x : xᵀXx = 1}: unit directions mapped through
    X^{-1/2} (Cholesky X = L Lᵀ, d = L⁻ᵀz)."""
    z = np.random.default_rng(seed).standard_normal((n, X.shape[0]))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return np.linalg.solve(np.linalg.cholesky(X).T, z.T).T


def violation_sweeps(
    model,
    test: Trajectories,
    factors: Sequence[float],
    n_traj: int = 20,
    horizon: int = 400,
    padding: int = 500,
    eps: float = 0.1,
    seed: int = 0,
    window: int = 100,
) -> Dict[str, Sweep]:
    """Run the sweeps on the first ``n_traj`` (normalized) test inputs, ``horizon`` steps
    each; diverged = escaped (:func:`escaped`, the divergence count's test)."""
    factors = sorted(float(f) for f in factors)
    base = [u[:horizon] for u in test.u[:n_traj]]
    sweeps: Dict[str, Sweep] = {}
    w = tail_window(window, padding)

    def run_inputs(scaled: List[np.ndarray]) -> float:
        ends = tail_ends([len(a) for a in scaled], padding)
        return float(escaped(model, with_zero_tail(scaled, padding), eps=eps, window=w,
                             ends=ends).mean())

    sweeps["input"] = Sweep(factors, [run_inputs([f * u for u in base]) for f in factors])

    cert = model.certificate() if hasattr(model, "certificate") else None
    if cert is None or not cert.regional:
        return sweeps

    peaks = [float(np.linalg.norm(u, axis=1).max()) or 1.0 for u in base]
    sweeps["cert_input"] = Sweep(factors, [
        run_inputs([f * cert.sigma_u * u / p for u, p in zip(base, peaks)]) for f in factors])

    boundary = boundary_points(cert.X, n_traj, seed)  # x0 = f·d on f·∂E
    u0 = torch.zeros(n_traj, horizon + padding, base[0].shape[1], dtype=torch.float64)
    state_fracs = []
    for f in factors:
        x0 = torch.as_tensor(f * boundary, dtype=torch.float64)
        state_fracs.append(float(escaped(model, u0, x0, eps=eps, window=w).mean()))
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
    return out
