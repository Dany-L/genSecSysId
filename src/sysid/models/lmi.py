"""DRN with free matrices and explicit certificate variables, for the interior-point method.

θ = (A, B, B2, C, C2, D21) and the certificate (P, L, Λ = diag(la), s, α = sigmoid(τ)) are
parameters. The certificate holds when the LMIs of :meth:`LmiDRN.lmis` are positive definite:

    F(θ, P, L, Λ, α) ≻ 0      (stability of V(x) = xᵀP⁻¹x with input supply ‖u‖²)
    G_i = [[1/s², l_i], [l_iᵀ, P]] ⪰ 0      (locality, ‖h_i‖_P ≤ 1/s with H = L P⁻¹)

so E = {xᵀP⁻¹x ≤ s²} is invariant for ‖u_k‖² ≤ s² - α² x_kᵀP⁻¹x_k. In the form of the paper
(:class:`~sysid.models.drn.Certificate`, E = {xᵀXx ≤ 1}) this is X = P⁻¹/s².

The interior-point method (:mod:`sysid.training.interior_point`) adds -log det of every LMI
to the loss, repairs the certificate with an SDP when a step leaves the feasible set and
rolls the step back when no repair exists. ``certificate="global"`` fixes L = 0 (H = 0, the
standard sector condition), which also fixes α and s.
"""

from __future__ import annotations

import math
from typing import List, Optional

import numpy as np
import torch
from torch import nn

from ..optimization.sdp import CertificateSolution, LurePlant
from .drn import MATRICES, Certificate, DirectDRN, FreeDRN

Tensor = torch.Tensor


def _bmat(rows: List[List[Tensor]]) -> Tensor:
    return torch.cat([torch.cat(r, dim=1) for r in rows], dim=0)


class LmiDRN(FreeDRN):
    def __init__(self, nu: int, ny: int, nx: int, nz: int, certificate: str = "regional",
                 alpha: float = 0.9999, s: float = 1.0, train_alpha: bool = True,
                 train_s: bool = True):
        super().__init__(nu, ny, nx, nz, alpha=alpha, s=s)
        if certificate not in ("regional", "global"):
            raise ValueError(f"certificate must be 'regional' or 'global', got {certificate!r}")
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        self.certificate_kind = certificate
        regional = certificate == "regional"
        dt = torch.float64
        self.P = nn.Parameter(torch.eye(nx, dtype=dt))
        if regional:
            self.L = nn.Parameter(torch.zeros(nz, nx, dtype=dt))
        else:
            self.register_buffer("L", torch.zeros(nz, nx, dtype=dt))
        self.la = nn.Parameter(torch.ones(nz, dtype=dt))
        self.tau = nn.Parameter(torch.tensor(math.log(alpha / (1 - alpha)), dtype=dt),
                                requires_grad=regional and train_alpha)
        self.s = nn.Parameter(torch.tensor(float(s), dtype=dt), requires_grad=regional and train_s)

    @property
    def regional(self) -> bool:
        return self.certificate_kind == "regional"

    @property
    def alpha(self) -> Tensor:
        return torch.sigmoid(self.tau)

    # ---------------------------------------------------------------- certificate

    def lmis(self) -> List[Tensor]:
        """[F, G_1, ..., G_nz], each required to be positive definite."""
        nx, nu = self.nx, self.nu
        P, L, M = self.P, self.L, torch.diag(self.la)
        z = lambda r, c: P.new_zeros(r, c)  # noqa: E731
        F = _bmat([
            [-self.alpha**2 * P, z(nx, nu), P @ self.C2.T + L.T, P @ self.A.T],
            [z(nu, nx), -torch.eye(nu, dtype=P.dtype, device=P.device), self.D21.T, self.B.T],
            [self.C2 @ P + L, self.D21, -2 * M, M @ self.B2.T],
            [self.A @ P, self.B, self.B2 @ M, -P],
        ])
        out = [-0.5 * (F + F.T)]
        inv_s2 = (1 / self.s**2).reshape(1, 1)
        for l_i in L:
            l_i = l_i.reshape(1, -1)
            G = _bmat([[inv_s2, l_i], [l_i.T, P]])
            out.append(0.5 * (G + G.T))
        return out

    def barrier(self) -> Tensor:
        """Σ -log det of every LMI (+∞ outside the feasible set)."""
        return sum(-torch.logdet(m) for m in self.lmis())

    @torch.no_grad()
    def check_constraints(self) -> bool:
        return all(torch.linalg.cholesky_ex(m)[1] == 0 for m in self.lmis())

    @torch.no_grad()
    def min_eig(self) -> float:
        """Smallest eigenvalue over all LMIs: the distance to the feasible-set boundary."""
        return min(float(torch.linalg.eigvalsh(m).min()) for m in self.lmis())

    @torch.no_grad()
    def certificate(self) -> Certificate:
        return Certificate.from_lmi(self.certificate_kind, self.P.cpu().numpy(),
                                    self.L.cpu().numpy(), abs(float(self.s)), float(self.alpha))

    @torch.no_grad()
    def copy_direct(self, model: DirectDRN) -> None:
        """Become the model of ``model`` with its certificate (the one of Γ, not a post-processed
        one): X = I and the multipliers Λ, H of the paper's form are P = I/s², M = Λ⁻¹/s² and
        L = H P here. No SDP is needed, and the LMIs hold strictly because Γ's do."""
        mats = model.matrices()
        for k in MATRICES:
            getattr(self, k).copy_(mats[k])
        s2 = model.s**2
        self.P.copy_(torch.eye(self.nx, dtype=self.P.dtype) / s2)
        self.L.copy_(mats["H"] / s2)
        self.la.copy_(1.0 / (mats["Lam"] * s2))
        self.s.copy_(model.s)
        self.tau.copy_(model.alpha_raw)

    # ---------------------------------------------------------------- SDP seams

    def plant(self) -> LurePlant:
        """The current θ as fixed data for the certificate SDPs."""
        return LurePlant.from_model(self)

    @torch.no_grad()
    def apply_solution(self, sol: CertificateSolution) -> None:
        """Write a certificate (P, L, Λ, s) solved for the current θ back."""
        kw = dict(device=self.P.device, dtype=self.P.dtype)
        self.P.copy_(torch.as_tensor(sol.P, **kw))
        if self.regional:
            self.L.copy_(torch.as_tensor(sol.L, **kw))
        self.la.copy_(torch.as_tensor(np.array(np.diag(sol.M)), **kw))
        self.s.copy_(torch.as_tensor(sol.s, **kw))

    def repair(self) -> Optional[str]:
        """Restore feasibility after a step with θ and α fixed.

        First with s fixed (only P, L, Λ move: the smallest repair, leaves the learned s),
        then with s free (ŝ = 1/s² keeps the SDP convex). Returns ``"fixed_s"``,
        ``"free_s"`` or ``None`` when no certificate exists (the caller rolls back).
        """
        plant = self.plant()
        sol = plant.feasibility(float(self.s))
        if sol is not None:
            self.apply_solution(sol)
            return "fixed_s"
        sol = plant.feasibility(None)
        if sol is not None:
            self.apply_solution(sol)
            return "free_s"
        return None

    def maximize_s(self, s_min: Optional[float] = None) -> Optional[CertificateSolution]:
        """MaxS at fixed θ: the largest regional certificate, written back on success."""
        if not self.regional:
            return None
        sol = self.plant().max_s(s_min=s_min)
        if sol is not None:
            self.apply_solution(sol)
        return sol
