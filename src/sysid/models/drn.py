"""Dynamic recurrent network (DRN) in Lur'e form.

    x_{k+1} = A x_k + B u_k + B2 w_k,    y_k = C x_k,    w_k = dzn(C2 x_k + D21 u_k)

Every model variant produces the same six matrices and is rolled out by :func:`simulate`;
they differ only in how the matrices are parametrized and which certificate they carry:

* :class:`FreeDRN` -- free matrices, no certificate (the unconstrained arm).
* :class:`DirectDRN` -- (A, B, B2, C2, D21) = Γ(θ̂) satisfies the certificate for every θ̂
  (:mod:`sysid.models.parametrization`), trained without constraints.
* :class:`~sysid.models.lmi.LmiDRN` -- free matrices plus certificate variables (P, L, Λ, s, α)
  kept feasible by the interior-point method.

The certificate is described the same way for all of them (:class:`Certificate`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn

from .parametrization import free_parameter_shapes, gamma

Tensor = torch.Tensor
MATRICES = ("A", "B", "B2", "C", "C2", "D21")


def dzn(v: Tensor) -> Tensor:
    """Deadzone: 0 on [-1, 1], v - 1 above, v + 1 below."""
    return v - v.clamp(-1.0, 1.0)


def simulate(
    A: Tensor, B: Tensor, B2: Tensor, C: Tensor, C2: Tensor, D21: Tensor, u: Tensor,
    x0: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Roll out the DRN.

    Args:
        u: inputs (batch, N, nu).
        x0: initial state (batch, nx); zero if None.

    Returns:
        y (batch, N, ny) with y_k = C x_k, and the states x_0..x_N (batch, N + 1, nx).
    """
    batch, N, _ = u.shape
    nx = A.shape[0]
    x = u.new_zeros(batch, nx) if x0 is None else x0.reshape(batch, nx).to(u)
    # unbind once: indexing [:, k] inside the loop would make every step's backward
    # allocate a full-size gradient, i.e. O(N²) time.
    Bu = (u @ B.T).unbind(1)
    Du = (u @ D21.T).unbind(1)
    AC2 = torch.cat([A, C2], dim=0).T  # one matmul for A x and C2 x
    B2T = B2.T
    xs = [x]
    for k in range(N):
        ax, c2x = (x @ AC2).split([nx, C2.shape[0]], dim=-1)
        w = dzn(c2x + Du[k])
        x = ax + Bu[k] + w @ B2T
        xs.append(x)
    X = torch.stack(xs, dim=1)
    return X[:, :-1] @ C.T, X


@dataclass
class Certificate:
    """Regional (or global) stability certificate of a DRN, in normalized units.

    * invariant set E = {x : xᵀ X x ≤ s²},
    * admissible inputs ‖u_k‖² ≤ s² - α² x_kᵀ X x_k (margin :meth:`margin` ≤ 0),
    * locality polytope {x : |h_i x| ≤ 1} ⊇ E, on which the generalized sector condition of
      the deadzone holds.

    ``kind == "global"`` (H = 0) is the standard sector condition: the model is globally
    stable and every input is admissible, so X and s carry no regional meaning.
    """

    kind: str
    X: np.ndarray
    H: np.ndarray
    s: float
    alpha: float

    @property
    def regional(self) -> bool:
        return self.kind == "regional"

    @property
    def sigma_u(self) -> float:
        """Input radius admissible from anywhere in E: s·√(1 - α²)."""
        return abs(self.s) * math.sqrt(max(1.0 - self.alpha**2, 0.0))

    def margin(self, u: Tensor, x: Tensor) -> Tensor:
        """c_k = ‖u_k‖² - s² + α² x_kᵀ X x_k for u (batch, N, nu) and x (batch, ≥N, nx)."""
        x = x[:, : u.shape[1]]
        X = torch.as_tensor(self.X, dtype=x.dtype, device=x.device)
        quad = torch.einsum("bti,ij,btj->bt", x, X, x)
        return (u**2).sum(-1) - self.s**2 + self.alpha**2 * quad

    def output_inside(self, C: np.ndarray, y: np.ndarray, tol: float = 1e-9) -> np.ndarray:
        """Which outputs y (…, ny) lie in {Cx : x ∈ E} (same units as C); NaN y -> False.

        y is inside iff it is in the range of C and min {xᵀXx : Cx = y} = yᵀ(MMᵀ)⁺y ≤ s² with
        M = C R⁻¹, X = RᵀR. This also covers a degenerate output set (ny > nx).
        """
        R = np.linalg.cholesky(self.X).T
        M = C @ np.linalg.inv(R)
        G = np.linalg.pinv(M @ M.T)
        y = np.nan_to_num(np.asarray(y, dtype=float), nan=np.inf)
        with np.errstate(invalid="ignore"):
            q = np.einsum("...i,ij,...j->...", y, G, y)
            in_range = np.linalg.norm(y - y @ (M @ M.T @ G).T, axis=-1) <= tol * (
                1.0 + np.linalg.norm(y, axis=-1))
        return np.isfinite(q) & in_range & (q <= self.s**2)

    def output_half_width(self, C: np.ndarray, y_scale: np.ndarray) -> float:
        """ȳ: half-width of the certified output set {Cx : x ∈ E} in physical units.

        Worst output direction, √λ_min(W) with W = s² S C X⁻¹ Cᵀ S and S = diag(y_scale);
        for one output this is s·σ_y·√(C X⁻¹ Cᵀ).
        """
        S = np.diag(np.asarray(y_scale, dtype=float).reshape(-1))
        W = self.s**2 * S @ C @ np.linalg.inv(self.X) @ C.T @ S
        return float(np.sqrt(max(np.linalg.eigvalsh(0.5 * (W + W.T))[0], 0.0)))


class DRN(nn.Module):
    """Base class: subclasses define :meth:`matrices` and :meth:`certificate`."""

    certificate_kind = "none"

    def __init__(self, nu: int, ny: int, nx: int, nz: int):
        super().__init__()
        self.nu, self.ny, self.nx, self.nz = nu, ny, nx, nz

    @property
    def certified(self) -> bool:
        return self.certificate_kind != "none"

    def matrices(self) -> Dict[str, Tensor]:
        raise NotImplementedError

    def certificate(self) -> Optional[Certificate]:
        return None

    def simulate(self, u: Tensor, x0: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """(y, x) for inputs u (batch, N, nu); see :func:`simulate`."""
        m = self.matrices()
        u = u.to(m["A"].dtype)
        return simulate(m["A"], m["B"], m["B2"], m["C"], m["C2"], m["D21"], u, x0)

    def forward(self, u: Tensor) -> Tensor:
        return self.simulate(u)[0]


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


class FreeDRN(DRN):
    """Free matrices, no certificate: the unconstrained arm.

    ``alpha`` and ``s`` only shape :meth:`sample_free_parameters`, which draws the matrices
    of a random regional reservoir so that all arms can start from the same distribution.
    """

    def __init__(self, nu: int, ny: int, nx: int, nz: int, alpha: float = 0.99, s: float = 1.0,
                 eps: float = 1e-6):
        super().__init__(nu, ny, nx, nz)
        self.sample_alpha, self.sample_s, self.eps = alpha, s, eps
        dt = torch.float64
        shapes = {"A": (nx, nx), "B": (nx, nu), "B2": (nx, nz), "C": (ny, nx),
                  "C2": (nz, nx), "D21": (nz, nu)}
        for name, shape in shapes.items():
            setattr(self, name, nn.Parameter(torch.zeros(*shape, dtype=dt)))

    def matrices(self) -> Dict[str, Tensor]:
        return {k: getattr(self, k) for k in MATRICES}

    @torch.no_grad()
    def sample_free_parameters(self, scale: float = 0.1, generator: Optional[torch.Generator] = None):
        ref = DirectDRN(self.nu, self.ny, self.nx, self.nz, "regional",
                        alpha=self.sample_alpha, s=self.sample_s, eps=self.eps)
        ref.sample_free_parameters(scale, generator)
        mats = ref.matrices()
        for k in ("A", "B", "B2", "C2", "D21"):
            getattr(self, k).copy_(mats[k])


class DirectDRN(DRN):
    """(A, B, B2, C2, D21) = Γ(θ̂): the certificate holds for every θ̂ (X = I).

    ``certificate``: ``regional`` (H from z, ‖h_i‖ < 1) or ``global`` (H = 0). α = sigmoid(α̂)
    and s = exp(ŝ) are parameters; whether they are trained is set by ``train_alpha`` /
    ``train_s``. C is free.
    """

    def __init__(self, nu: int, ny: int, nx: int, nz: int, certificate: str = "regional",
                 alpha: float = 0.99, s: float = 1.0, train_alpha: bool = True,
                 train_s: bool = True, eps: float = 1e-6):
        super().__init__(nu, ny, nx, nz)
        if certificate not in ("regional", "global"):
            raise ValueError(f"certificate must be 'regional' or 'global', got {certificate!r}")
        if not 0.0 < alpha < 1.0 or s <= 0.0:
            raise ValueError(f"need 0 < alpha < 1 and s > 0, got alpha={alpha}, s={s}")
        self.certificate_kind = certificate
        self.eps = eps
        dt = torch.float64
        self.C = nn.Parameter(torch.randn(ny, nx, dtype=dt) / math.sqrt(nx))
        shapes = free_parameter_shapes(nx, nu, nz, regional=certificate == "regional")
        self.theta = nn.ParameterDict(
            {k: nn.Parameter(torch.zeros(*v, dtype=dt)) for k, v in shapes.items()})
        self.alpha_raw = nn.Parameter(torch.tensor(_logit(alpha), dtype=dt), train_alpha)
        self.log_s = nn.Parameter(torch.tensor(math.log(s), dtype=dt), train_s)
        self.sample_free_parameters(scale=0.1)

    @property
    def alpha(self) -> Tensor:
        return torch.sigmoid(self.alpha_raw)

    @property
    def s(self) -> Tensor:
        return torch.exp(self.log_s)

    def _gamma(self) -> Dict[str, Tensor]:
        return gamma(dict(self.theta.items()), self.nx, self.nu, self.nz, self.alpha, self.s,
                     regional=self.certificate_kind == "regional", eps=self.eps)

    def matrices(self) -> Dict[str, Tensor]:
        mats = self._gamma()
        mats["C"] = self.C
        return mats

    @torch.no_grad()
    def certificate(self) -> Certificate:
        mats = self._gamma()
        s = float(self.s)
        return Certificate(self.certificate_kind, X=s**2 * np.eye(self.nx),
                           H=mats["H"].cpu().numpy(), s=s, alpha=float(self.alpha))

    @torch.no_grad()
    def sample_free_parameters(self, scale: float = 0.1, generator: Optional[torch.Generator] = None):
        """Draw a random reservoir; α, s and C are left unchanged.

        Every entry of θ̂ ~ N(0, scale²), except d ~ N(0, 1) (Λ ≈ I) and z ~ N(0, 1). The
        scale of (X, Y, Z) sets the dynamics: small scales give A close to α·(rotation),
        i.e. slow, lightly damped modes.
        """
        for k, p in self.theta.items():
            std = 1.0 if k in ("d", "z") else scale
            p.copy_(torch.randn(p.shape, generator=generator, dtype=p.dtype) * std)
