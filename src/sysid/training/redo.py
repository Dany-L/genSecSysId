"""ReDo for a DirectDRN: re-draw dormant dead-zone channels during training.

Channel i of the DRN is w_i = dzn(v_i) with v_i = C2_i x + D21_i u. While v_i stays in the dead
band [-1, 1], w_i and dzn'(v_i) are zero, and with them the gradients of the outgoing column
B2_i and of the incoming row (C2_i, D21_i): the channel is dormant and cannot recover on its
own. Dormant-neuron recycling (Sokar et al., "The Dormant Neuron Phenomenon in Deep
Reinforcement Learning", ICML 2023) re-initializes such units:

* new incoming row: a random direction, scaled such that |v_i| > 1 on half of the converging
  training samples. Now w_i ≠ 0, so B2_i has a gradient again;
* outgoing column B2_i = 0, so the new row cannot disturb the model. B2_i then grows in the
  direction that lowers the loss. (The incoming row gets its gradient one step later.)

On the training data the model's output does not change if the channel was in the dead band on
every sample (``frac`` 1). With a smaller ``frac`` the contribution of the channels that are
rarely active is lost.

**Certificate.** A, B, C, the other channels, H, α and s are kept, only the multiplier λ_i of a
new channel is chosen. With B2_i = 0 the LMI of the new model is, after a Schur complement on
channel i, the LMI without this channel plus λ_i/2 q_i q_iᵀ, where q_i = (C2_i + h_i, D21_i).
The LMI without the channel is a principal submatrix of the old one and holds strictly, hence so
does the new one for every small enough λ_i. λ_i starts at half the free margin of step 3 of Γ
(UUᵀ ≺ I) and is cut by 10 until Γ⁻¹ (:meth:`DirectDRN.set_certified`) reproduces the new
matrices. Usually step 6 (VVᵀ ≺ I: A, B, B2) decides, because training leaves it less margin.
If no λ_i is accepted the model stays as it was. Either way it is Γ(θ̂), so it is certified.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, Optional, Tuple

import torch

from ..models import DirectDRN

logger = logging.getLogger(__name__)
Tensor = torch.Tensor

MAX_TRIES = 12  # λ_i is cut by 10 after every failed one
TOLERANCE = 1e-4  # largest accepted deviation of Γ(Γ⁻¹(·)), see DirectDRN.set_certified
CHUNK = 32  # trajectories simulated at once
SAMPLES = 20000  # about how many samples (x_k, u_k) the new rows are scaled on


@torch.no_grad()
def dead_band_share(model: DirectDRN, U: Tensor, Y: Tensor, washout: int = 0
                    ) -> Tuple[Tensor, Tensor]:
    """How often each v_i lies in [-1, 1], over the samples after the washout of the
    trajectories U (batch, N, nu) that have a finite target Y. Returns the shares (nz) and a
    regular subset of about ``SAMPLES`` of these samples (x_k, u_k)."""
    m = model.matrices()
    W = torch.cat([m["C2"], m["D21"]], dim=1)  # v = W (x, u)
    step = max(1, U.shape[0] * (U.shape[1] - washout) // SAMPLES)
    inside, n, subset = W.new_zeros(model.nz), 0, []
    for u, y in zip(U.split(CHUNK), Y.split(CHUNK)):
        x = model.simulate(u)[1][:, :-1]
        f = torch.cat([x, u.to(x)], dim=-1)[:, washout:]
        f = f[torch.isfinite(y[:, washout:]).all(-1) & torch.isfinite(f).all(-1)]
        inside += ((f @ W.T).abs() <= 1.0).sum(0)
        n += len(f)
        subset.append(f[::step])
    return inside / max(n, 1), torch.cat(subset)


@torch.no_grad()
def redraw_dormant(model: DirectDRN, U: Tensor, Y: Tensor, washout: int, frac: float,
                   generator: torch.Generator, div: Optional[Tuple[Tensor, Tensor]] = None
                   ) -> Dict[str, float]:
    """Re-draw the dormant channels of ``model`` in place: v_i in the dead band on at least
    ``frac`` of the samples of the converging training windows (U, Y) and, if given, of the
    diverging training trajectories ``div`` = (U, Y), which may need a channel that the
    converging ones never use.

    Returns ``dormant_share`` (of the nz channels, before the re-draw) and the number of
    channels ``redrawn`` and ``failed`` (no certificate found, model unchanged)."""
    share, samples = dead_band_share(model, U, Y, washout)
    if div is not None:
        share = torch.minimum(share, dead_band_share(model, *div)[0])
    idx = torch.nonzero(share >= frac).flatten()
    out = {"dormant_share": len(idx) / model.nz, "redrawn": 0, "failed": 0}
    if not len(idx):
        return out

    mats = {k: v.detach().clone() for k, v in model.matrices().items()}  # with Λ and H
    lam, H = mats.pop("Lam"), mats.pop("H")
    alpha, s = float(model.alpha), float(model.s)
    nx = model.nx

    # U = √(Λ/2) [(C2 + H)/α, s D21] (steps 3-4 of Γ); the new rows share half of 1 - ‖U‖²
    U_ = torch.sqrt(lam / 2.0)[:, None] * torch.cat([(mats["C2"] + H) / alpha,
                                                     s * mats["D21"]], dim=1)
    margin = max(1.0 - float(torch.linalg.matrix_norm(U_, ord=2)) ** 2, 1e-12)  # > 0 up to rounding

    rows = torch.randn(len(idx), samples.shape[1], generator=generator,
                       dtype=torch.float64).to(samples)
    # the median, not the standard deviation: a window that escapes would dominate the latter
    rows = rows / (samples @ rows.T).abs().median(0).values.clamp_min(1e-6)[:, None]
    mats["C2"][idx], mats["D21"][idx] = rows[:, :nx], rows[:, nx:]
    mats["B2"][:, idx] = 0.0
    q_sq = (((rows[:, :nx] + H[idx]) / alpha) ** 2).sum(1) + ((s * rows[:, nx:]) ** 2).sum(1)
    lam_new = margin / (len(idx) * q_sq)  # ‖U_i‖² = λ_i q_sq / 2

    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    eye = torch.eye(nx, dtype=lam.dtype, device=lam.device)
    for attempt in range(1, MAX_TRIES + 1):
        lam[idx] = lam_new
        try:
            error = model.set_certified(mats, eye, lam, H, s, alpha)
        except (RuntimeError, ValueError) as exc:  # Γ⁻¹: no strict certificate with this λ_i
            error, reason = math.inf, str(exc).split("\n")[0]
        else:
            reason = f"Γ⁻¹ reproduces the matrices only to {error:.1e}"
        if error <= TOLERANCE:  # False for NaN
            out["redrawn"] = len(idx)
            logger.info("ReDo: re-drew %d of %d dead-zone channels (attempt %d, Γ⁻¹ error %.1e)",
                        len(idx), model.nz, attempt, error)
            return out
        model.load_state_dict(before)
        lam_new = lam_new / 10.0
    out["failed"] = len(idx)
    logger.info("ReDo: %d of %d dead-zone channels are dormant, but no certificate was found: "
                "model unchanged (%s)", len(idx), model.nz, reason)
    return out
