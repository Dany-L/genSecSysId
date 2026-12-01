"""Certificate SDPs for a DRN with fixed matrices θ (interior-point method).

* :meth:`LurePlant.max_s` -- MaxS: the largest s for which (P, L, Λ) certify θ. Used after
  an epoch whose training data breached the input condition, and once after training for
  both training methods (:func:`sysid.training.maximize_certificate`).
* :meth:`LurePlant.bootstrap` -- MaxS with D21 free: makes the identity initialization
  feasible.
* :meth:`LurePlant.feasibility` -- certificate repair after an optimizer step, with s fixed
  or free.

All LMIs match :meth:`sysid.models.lmi.LmiDRN.lmis`; solved with MOSEK.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import cvxpy as cp
import numpy as np

logger = logging.getLogger(__name__)

EPS = 1e-6


@dataclass
class CertificateSolution:
    P: np.ndarray
    L: np.ndarray
    M: np.ndarray
    s: float
    D21: Optional[np.ndarray] = None  # bootstrap only


@dataclass
class LurePlant:
    """Fixed θ (normalized units). ``regional=False`` fixes L = 0 and s (global certificate)."""

    A: np.ndarray
    B: np.ndarray
    B2: np.ndarray
    C2: np.ndarray
    D21: np.ndarray
    alpha: float
    regional: bool
    L_fixed: np.ndarray
    s_fixed: float
    eps: float = EPS

    @classmethod
    def from_model(cls, model) -> "LurePlant":
        def np_(t):
            return t.detach().cpu().numpy()

        return cls(A=np_(model.A), B=np_(model.B), B2=np_(model.B2), C2=np_(model.C2),
                   D21=np_(model.D21), alpha=float(model.alpha), regional=model.regional,
                   L_fixed=np_(model.L), s_fixed=float(model.s))

    @classmethod
    def from_matrices(cls, A, B, B2, C2, D21, alpha: float) -> "LurePlant":
        """Regional plant from fixed matrices (numpy arrays or tensors), e.g. the matrices
        of a direct parametrization."""
        def np_(t):
            return t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)

        A, B, B2, C2, D21 = (np_(t).astype(np.float64) for t in (A, B, B2, C2, D21))
        return cls(A=A, B=B, B2=B2, C2=C2, D21=D21, alpha=float(alpha), regional=True,
                   L_fixed=np.zeros((C2.shape[0], A.shape[0])), s_fixed=1.0)

    def holds(self, sol: CertificateSolution) -> bool:
        """Do the stability LMI (F ≺ 0) and the locality LMIs (G_i ≻ 0) hold for ``sol``,
        checked with eigenvalues in numpy (independent of the solver's tolerances)?"""
        F = np.asarray(self._F(sol.P, sol.L, sol.M).value, dtype=np.float64)
        if not np.linalg.eigvalsh(0.5 * (F + F.T)).max() < 0:
            return False
        for l_i in np.atleast_2d(sol.L):
            G = np.block([[np.array([[1.0 / sol.s**2]]), l_i[None, :]], [l_i[:, None], sol.P]])
            if not np.linalg.eigvalsh(0.5 * (G + G.T)).min() > 0:
                return False
        return True

    @property
    def nx(self) -> int:
        return self.A.shape[0]

    @property
    def nz(self) -> int:
        return self.C2.shape[0]

    @property
    def nu(self) -> int:
        return self.B.shape[1]

    def _F(self, P, L, M, D21=None):
        D21 = self.D21 if D21 is None else D21
        nx, nu = self.nx, self.nu
        return cp.bmat([
            [-(self.alpha**2) * P, np.zeros((nx, nu)), P @ self.C2.T + L.T, P @ self.A.T],
            [np.zeros((nu, nx)), -np.eye(nu), D21.T, self.B.T],
            [self.C2 @ P + L, D21, -2 * M, M @ self.B2.T],
            [self.A @ P, self.B, self.B2 @ M, -P],
        ])

    def _locality(self, P, L, s_block):
        return [cp.bmat([[s_block, L[i, :].reshape((1, -1), order="C")],
                         [L[i, :].reshape((1, -1), order="C").T, P]])
                >> self.eps * np.eye(self.nx + 1) for i in range(self.nz)]

    @staticmethod
    def _solve(problem: cp.Problem, what: str, ok=("optimal",)) -> bool:
        try:
            problem.solve(solver=cp.MOSEK, verbose=False)
        except Exception as e:  # MOSEK reports some infeasibilities as exceptions
            logger.debug("%s SDP failed: %s", what, e)
            return False
        if problem.status not in ok:
            logger.debug("%s SDP status: %s", what, problem.status)
            return False
        return True

    def max_s(self, s_min: Optional[float] = None) -> Optional[CertificateSolution]:
        """Maximize s (minimize ŝ = 1/s²) subject to the stability and locality LMIs.

        ``s_min`` adds the input floor s ≥ s_min (e.g. max_k ‖u_k‖ of the training data): the
        input condition ‖u_k‖² ≤ s² - α² x_kᵀ P⁻¹ x_k forces s ≥ ‖u_k‖ for every sample, so a
        certificate below the floor cannot admit the data. ``None`` when infeasible.
        """
        P = cp.Variable((self.nx, self.nx), symmetric=True)
        m = cp.Variable((self.nz, 1))
        M = cp.diag(m)
        if not self.regional:  # s is fixed and L = 0: only (P, Λ) are solved for
            F = self._F(P, self.L_fixed, M)
            cons = [F << -self.eps * np.eye(F.shape[0]), m >= 0]
            if not self._solve(cp.Problem(cp.Minimize(0), cons), "max-s"):
                return None
            return CertificateSolution(P.value, self.L_fixed, M.value, self.s_fixed)
        L = cp.Variable((self.nz, self.nx))
        S_hat = cp.Variable((1, 1))
        F = self._F(P, L, M)
        cons = [F << -self.eps * np.eye(F.shape[0]), m >= 0] + self._locality(P, L, S_hat)
        if s_min is not None:
            cons.append(S_hat <= 1.0 / float(s_min) ** 2)
        if not self._solve(cp.Problem(cp.Minimize(S_hat), cons), "max-s"):
            return None
        s_hat = float(np.asarray(S_hat.value).reshape(-1)[0])
        if s_hat <= 0:
            return None
        return CertificateSolution(P.value, L.value, M.value, float(np.sqrt(1.0 / s_hat)))

    def bootstrap(self) -> Optional[CertificateSolution]:
        """MaxS with D21 as an additional variable (initialization only).

        The identity initialization draws D21 without looking at the data, so the draw is
        usually infeasible; solving for D21 shrinks it and lifts s. B stays fixed: with B free
        the SDP drives B and D21 to zero, a certifiable but dead model. Unlike :meth:`max_s`
        there is no Λ ⪰ 0 constraint (as in the reference runs).
        """
        P = cp.Variable((self.nx, self.nx), symmetric=True)
        la = cp.Variable((self.nz, 1))
        M = cp.diag(la)
        D21 = cp.Variable(self.D21.shape)
        if self.regional:
            L, S_hat = cp.Variable((self.nz, self.nx)), cp.Variable((1, 1))
        else:
            L, S_hat = self.L_fixed, None
        F = self._F(P, L, M, D21=D21)
        cons = [F << -self.eps * np.eye(F.shape[0])]
        if self.regional:
            cons += self._locality(P, L, S_hat)
        if not self._solve(cp.Problem(cp.Minimize(S_hat if self.regional else 0), cons),
                           "bootstrap"):
            return None
        if self.regional:
            s_hat = float(np.asarray(S_hat.value).reshape(-1)[0])
            if s_hat <= 0:
                return None
            s, L_val = float(np.sqrt(1.0 / s_hat)), L.value
        else:
            s, L_val = self.s_fixed, L
        return CertificateSolution(P.value, L_val, M.value, s, D21=D21.value)

    def feasibility(self, s: Optional[float]) -> Optional[CertificateSolution]:
        """Any (P, L, Λ) satisfying the LMIs at fixed θ, α; s fixed, or free if ``None``."""
        P = cp.Variable((self.nx, self.nx), symmetric=True)
        L = cp.Variable((self.nz, self.nx)) if self.regional else self.L_fixed
        m = cp.Variable((self.nz, 1))
        M = cp.diag(m)
        free_s = s is None
        if free_s:
            S_hat = cp.Variable((1, 1))
            s_block = S_hat
        else:
            s_block = np.array([[1.0 / float(s) ** 2]])
        F = self._F(P, L, M)
        cons = [F << -self.eps * np.eye(F.shape[0]), m >= 0]
        if free_s:
            cons.append(S_hat >> self.eps)
        cons += self._locality(P, L, s_block)
        if not self._solve(cp.Problem(cp.Minimize(0), cons), "feasibility",
                           ok=("optimal", "optimal_inaccurate")):
            return None
        if free_s:
            s_hat = float(S_hat.value[0, 0])
            if s_hat <= 0:
                return None
            s = float(np.sqrt(1.0 / s_hat))
        return CertificateSolution(P.value, L.value if self.regional else L, M.value, float(s))
