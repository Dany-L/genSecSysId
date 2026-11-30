"""Interior-point method for :class:`~sysid.models.lmi.LmiDRN`.

θ and the certificate (P, L, Λ, s, α) are trained jointly by gradient descent on

    loss + w · Σ -log det(LMI_i)

with the barrier weight w. Around that the method adds, per optimizer step:

* **repair** -- if the step left the feasible set, solve the feasibility SDP for a new
  certificate at the new θ (s fixed first, then s free);
* **rollback** -- if no certificate exists, undo the step.

and per epoch:

* **MaxS on violation** -- the barrier only ever pushes s down, so after an epoch whose
  training rollout violates the input condition (c_k = ‖u_k‖² - s² + α² x_kᵀ P⁻¹ x_k > 0
  for some k), MaxS is solved with the input floor s ≥ max_k ‖u_k‖ and written back;
* **barrier decay** -- w is multiplied by ``barrier_decay`` whenever the learning rate drops
  (and when every step of an epoch was rolled back, together with halving the learning
  rate); training stops once w reaches ``min_barrier_weight``.

After training, MaxS without floor sets the largest regional certificate of the final θ
(:meth:`InteriorPoint.finalize`). This is the algorithm of the reference regional model
(duffing-soft-12, run 3915a97b).
"""

from __future__ import annotations

import logging
import math
from typing import Dict

import torch

from ..config import InteriorPointConfig
from ..models.lmi import LmiDRN

logger = logging.getLogger(__name__)


class InteriorPoint:
    def __init__(self, model: LmiDRN, cfg: InteriorPointConfig, U: torch.Tensor):
        """``U``: the normalized training input windows (batch, N, nu) the margin and the
        input floor are computed on."""
        self.model, self.cfg, self.U = model, cfg, U
        self.weight = cfg.barrier_weight
        u_max_sq = float((U**2).sum(-1).max())
        self.s_floor = math.sqrt(u_max_sq) if u_max_sq > 0 else None
        self.rollbacks = self.free_s_repairs = 0
        self.max_s_solves = self.max_s_unrepaired = 0
        self.epoch_rollbacks = self.epoch_steps = 0

    # ---------------------------------------------------------------- per step

    def penalty(self) -> torch.Tensor:
        return self.weight * self.model.barrier()

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        """``optimizer.step()`` followed by repair, or rollback if no repair exists."""
        params = [p for p in self.model.parameters() if p.requires_grad]
        saved = [p.detach().clone() for p in params]
        optimizer.step()
        self.epoch_steps += 1
        if self.model.check_constraints():
            return
        how = self.model.repair()
        if how == "free_s":
            self.free_s_repairs += 1
        elif how is None:
            with torch.no_grad():
                for p, v in zip(params, saved):
                    p.copy_(v)
            self.rollbacks += 1
            self.epoch_rollbacks += 1
            logger.debug("feasibility SDP failed, step rolled back (total %d)", self.rollbacks)

    # ---------------------------------------------------------------- per epoch

    def start_epoch(self) -> None:
        self.epoch_rollbacks = self.epoch_steps = 0

    @torch.no_grad()
    def input_margin(self) -> float:
        """max_{i,k} c_k over the training windows, rolled out from x0 = 0."""
        cert = self.model.certificate()
        _, x = self.model.simulate(self.U)
        c = cert.margin(self.U, x)
        return float(torch.nan_to_num(c, nan=-math.inf).max())

    def end_epoch(self) -> Dict[str, float]:
        """MaxS when the training data breached the input condition; returns metrics."""
        out: Dict[str, float] = {}
        if not self.model.regional:
            return out
        c_max = self.input_margin()
        out["ip/input_margin"] = c_max
        if c_max > 0:
            s_before = float(self.model.s)
            sol = self.model.maximize_s(s_min=self.s_floor)
            if sol is None:
                logger.warning("MaxS triggered (max c = %.4g) but infeasible under the input "
                               "floor s >= %.4g; s unchanged", c_max, self.s_floor or 0.0)
            else:
                self.max_s_solves += 1
                c_after = self.input_margin()
                if c_after > 0:  # the floor is necessary, not sufficient
                    self.max_s_unrepaired += 1
                logger.info("MaxS: s %.4g -> %.4g, max c %.4g -> %.4g",
                            s_before, sol.s, c_max, c_after)
        return out

    def on_lr_drop(self) -> None:
        old = self.weight
        self.weight = max(self.weight * self.cfg.barrier_decay, self.cfg.min_barrier_weight)
        logger.info("barrier weight %.3e -> %.3e", old, self.weight)

    @property
    def all_rolled_back(self) -> bool:
        return self.epoch_steps > 0 and self.epoch_rollbacks >= self.epoch_steps

    @property
    def converged(self) -> bool:
        return self.cfg.min_barrier_weight > 0 and self.weight <= self.cfg.min_barrier_weight

    def metrics(self) -> Dict[str, float]:
        """Per-epoch ``ip/*`` metrics (rollbacks this epoch, cumulative MaxS solves)."""
        out = {"ip/barrier_weight": self.weight, "ip/rollbacks": self.epoch_rollbacks}
        if self.model.regional:
            out["ip/max_s_solves"] = self.max_s_solves
        return out

    # ---------------------------------------------------------------- after training

    def finalize(self) -> Dict[str, float]:
        """Largest regional certificate of the trained θ (MaxS, no input floor)."""
        m = self.model
        if not m.regional:
            return {}
        s_trained = abs(float(m.s))
        sol = m.maximize_s()
        if sol is None:
            logger.warning("post-training MaxS failed; keeping the trained certificate")
        elif not m.check_constraints():
            raise RuntimeError("post-training MaxS certificate fails the LMI check")
        else:
            logger.info("post-training MaxS: s %.4g -> %.4g", s_trained, sol.s)
        return {"fit/s_trained": s_trained}
