"""Initialization of the DRN variants.

* :func:`identity_init` (free matrices: :class:`FreeDRN`, :class:`LmiDRN`) -- an
  Euler-discretized companion A, inputs entering the last state, C reading the first state
  in normalized output units, random B2, C2, D21. For the interior-point method a draw that
  violates the LMIs is repaired by :func:`bootstrap` (MaxS with D21 free), as in the
  reference runs.
* :func:`esn_init` (:class:`DirectDRN`, :class:`FreeDRN`) -- echo state network: random
  reservoirs, ridge readout for C, keep the best on validation.
"""

from __future__ import annotations

import copy
import logging
import math
from typing import Dict, Optional, Sequence, Union

import numpy as np
import torch

from ..config import IdentityInit
from ..data import Normalizer, Trajectories, masked_mse, pad
from ..models.drn import DirectDRN, FreeDRN
from ..models.lmi import LmiDRN

logger = logging.getLogger(__name__)
Tensor = torch.Tensor


@torch.no_grad()
def identity_init(model: FreeDRN, cfg: IdentityInit, normalizer: Normalizer, ts: float) -> None:
    """Set (A, B, B2, C, C2, D21) in place.

    A = I + ts·A_ct with A_ct a companion matrix whose last row is -a_scale·U(0, 1). For
    nx = 2 this is a stable, lightly damped oscillator at small ts (as in the reference runs);
    for nx ≥ 3 the companion polynomial is usually unstable, which the interior-point method
    cannot start from (a warning names ρ(A)). B = [0; …; σ_u·ts] so the normalized inputs
    enter the last state in physical units;
    C = [I, 0]/σ_y so the state is in physical output units; B2, C2, D21 ~ N(0, std²).
    The random draws happen in the order A, B2, C2, D21 (the order of the reference runs,
    so a seed reproduces their initialization).
    """
    nx, nu, ny, nz = model.nx, model.nu, model.ny, model.nz
    kw = dict(dtype=torch.float64, device=model.A.device)
    A_ct = torch.zeros(nx, nx, **kw)
    if nx > 1:
        A_ct[:-1, 1:] = torch.eye(nx - 1, **kw)
    A_ct[-1, :] = -cfg.a_scale * torch.rand((1, nx), **kw)
    model.A.copy_(torch.eye(nx, **kw) + A_ct * ts)

    rho = float(torch.linalg.eigvals(model.A).abs().max())
    if rho >= 1.0:
        logger.warning("identity init: rho(A) = %.4f >= 1 (nx = %d): the initial model is "
                       "unstable; the interior-point bootstrap needs rho(A) < alpha", rho, nx)

    B = torch.zeros(nx, nu, **kw)
    B[-1, :] = torch.as_tensor(np.asarray(normalizer.u_std, dtype=float).reshape(-1), **kw) * ts
    model.B.copy_(B)
    model.B2.copy_(cfg.b2_std * torch.randn(nx, nz, **kw))
    model.C2.copy_(cfg.c2_std * torch.randn(nz, nx, **kw))

    C = torch.zeros(ny, nx, **kw)
    for i in range(min(ny, nx)):
        C[i, i] = 1.0
    y_std = torch.as_tensor(np.asarray(normalizer.y_std, dtype=float).reshape(-1, 1), **kw)
    model.C.copy_(C / y_std)
    model.D21.copy_(cfg.d21_std * torch.randn(nz, nu, **kw))


def bootstrap(model: LmiDRN) -> Dict[str, float]:
    """Make an infeasible draw feasible: MaxS over (D21, P, L, Λ, s), θ otherwise fixed."""
    if model.check_constraints():
        return {"bootstrap": 0.0}
    sol = model.plant().bootstrap()
    if sol is None:
        rho = float(torch.linalg.eigvals(model.A.detach()).abs().max())
        raise RuntimeError(
            "Initialization failed: the identity draw violates the LMIs and MaxS over "
            f"(D21, P, L, s) found no feasible point. rho(A) = {rho:.4f} must be below "
            f"alpha = {float(model.alpha):.6g}; otherwise lower init.identity.b2_std / c2_std.")
    with torch.no_grad():
        model.D21.copy_(torch.as_tensor(sol.D21, dtype=model.D21.dtype))
    model.apply_solution(sol)
    if not model.check_constraints():
        raise RuntimeError("bootstrap SDP returned a certificate that fails the LMI check")
    logger.info("bootstrap: ‖D21‖ = %.4g, s = %.4g", float(model.D21.norm()), float(model.s))
    return {"bootstrap": 1.0, "s": float(model.s)}


# --------------------------------------------------------------------------- ESN


def _states_and_targets(model, traj: Trajectories, washout: int):
    u, y = pad(traj)
    with torch.no_grad():
        _, x = model.simulate(u)
    x = x[:, :-1]
    keep = torch.isfinite(y).all(-1)
    keep[:, :washout] = False
    return x[keep], y[keep]


def ridge_readout(x: Tensor, y: Tensor, ridge: float) -> Tensor:
    """C minimizing Σ‖y_k - C x_k‖² + λ‖C‖²_F, with λ = ridge · tr(XᵀX)/n.

    The ridge is relative to the state energy because the state scale depends on s (the
    input enters as u/s).
    """
    xtx = x.T @ x
    lam = ridge * torch.trace(xtx) / x.shape[1]
    eye = torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    return torch.linalg.solve(xtx + lam * eye, x.T @ y).T


def _draw_scale(scale: Union[float, Sequence[float]], g: torch.Generator) -> float:
    if isinstance(scale, (int, float)):
        return float(scale)
    lo, hi = (math.log(float(v)) for v in scale)
    return math.exp(lo + (hi - lo) * float(torch.rand((), generator=g, dtype=torch.float64)))


@torch.no_grad()
def esn_init(
    model: Union[DirectDRN, FreeDRN],
    train: Trajectories,
    washout: int,
    val: Optional[Trajectories] = None,
    restarts: int = 10,
    ridge: float = 1e-8,
    scale: Union[float, Sequence[float]] = (0.01, 1.0),
    seed: int = 0,
) -> Dict[str, object]:
    """Initialize ``model`` in place; returns a summary of the restarts.

    Each restart draws a random reservoir θ̂ (for :class:`DirectDRN` every draw satisfies the
    certificate by construction), rolls it out on the converging training inputs from
    x0 = 0 and fits C by ridge regression on the states after the washout. The reservoir with
    the lowest validation error is kept.

    Args:
        scale: std of the entries of (X, Y, Z); a ``[lo, hi]`` pair draws it log-uniformly
            per restart.
    """
    g = torch.Generator().manual_seed(seed)
    select = val if val is not None and len(val) else train
    best, best_err, history = None, math.inf, []
    for r in range(restarts):
        sc = _draw_scale(scale, g)
        model.sample_free_parameters(sc, generator=g)
        x, y = _states_and_targets(model, train, washout)
        model.C.copy_(ridge_readout(x, y, ridge))
        u_sel, y_sel = pad(select)
        err = float(masked_mse(model(u_sel)[:, washout:], y_sel[:, washout:]))
        history.append({"restart": r, "scale": sc, "mse": err})
        logger.info("ESN restart %d: scale %.3g, %s mse %.4g", r, sc,
                    "val" if select is val else "train", err)
        if math.isfinite(err) and err < best_err:
            best, best_err = copy.deepcopy(model.state_dict()), err
    if best is None:
        raise RuntimeError("every ESN restart produced a non-finite error")
    model.load_state_dict(best)
    chosen = min(history, key=lambda h: h["mse"] if math.isfinite(h["mse"]) else math.inf)
    return {"best_mse": best_err, "best_restart": chosen["restart"],
            "best_scale": chosen["scale"], "restarts": history}
