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
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn

from ..optimization.sdp import CertificateSolution, LurePlant, UnitBallSolution
from .parametrization import free_parameter_shapes, gamma, gamma_inverse

Tensor = torch.Tensor
MATRICES = ("A", "B", "B2", "C", "C2", "D21")
NO_GRAD_CHUNK = 2048  # time steps per block of a rollout without gradients


def dzn(v: Tensor) -> Tensor:
    """Deadzone: 0 on [-1, 1], v - 1 above, v + 1 below."""
    return v - v.clamp(-1.0, 1.0)


def needs_grad(*tensors: Tensor) -> bool:
    return torch.is_grad_enabled() and any(t.requires_grad for t in tensors)


@torch.no_grad()
def simulate_in_blocks(sim: Callable, mats: Sequence[Tensor], u: Tensor, x0: Tensor
                       ) -> Tuple[Tensor, Tensor]:
    """``sim(*mats, u, x0)`` without gradients, ``NO_GRAD_CHUNK`` time steps at a time.

    A rollout holds D21 u, (batch, N, nz), which for long records and many channels is by far
    its largest array (F16, nz 724: 3.8 GB). Here it exists for one block only."""
    batch, N, _ = u.shape
    y = u.new_empty(batch, N, mats[3].shape[0])
    X = u.new_empty(batch, N + 1, mats[0].shape[0])
    X[:, 0] = x0
    for k in range(0, N, NO_GRAD_CHUNK):
        end = min(k + NO_GRAD_CHUNK, N)
        y[:, k:end], X[:, k:end + 1] = sim(*mats, u[:, k:end], X[:, k])
    return y, X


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

    Long rollouts without gradients run in blocks (:func:`simulate_in_blocks`).
    """
    batch, N, _ = u.shape
    nx = A.shape[0]
    x = u.new_zeros(batch, nx) if x0 is None else x0.reshape(batch, nx).to(u)
    if N > NO_GRAD_CHUNK and not needs_grad(A, B, B2, C, C2, D21, u, x):
        return simulate_in_blocks(simulate, (A, B, B2, C, C2, D21), u, x)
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
    """Regional (or global) stability certificate of a DRN in normalized units, in the form
    of the paper (Theorem 1, Lyapunov function V(x) = xᵀXx):

    * invariant set E = {x : xᵀXx ≤ 1},
    * admissible inputs ‖u_k‖² ≤ s²(1 - α² x_kᵀXx_k) (margin :meth:`margin` ≤ 0),
    * locality polytope {x : |h_i x| ≤ 1} ⊇ E, on which the generalized sector condition of
      the deadzone holds.

    The direct parametrization has X = I, so E is the unit ball. The interior-point model
    writes its LMIs in P with E = {xᵀP⁻¹x ≤ s²}, i.e. X = P⁻¹/s².

    ``kind == "global"`` (H = 0) is the standard sector condition: the model is globally
    stable and every input is admissible, so X and s carry no regional meaning.
    """

    kind: str
    X: np.ndarray
    H: np.ndarray
    s: float
    alpha: float

    @classmethod
    def from_lmi(cls, kind: str, P: np.ndarray, L: np.ndarray, s: float,
                 alpha: float) -> "Certificate":
        """From the interior-point variables, E = {xᵀP⁻¹x ≤ s²} and H = L P⁻¹: X = P⁻¹/s²."""
        P_inv = np.linalg.inv(P)
        return cls(kind, X=P_inv / s**2, H=L @ P_inv, s=s, alpha=alpha)

    @property
    def regional(self) -> bool:
        return self.kind == "regional"

    @property
    def sigma_u(self) -> float:
        """Input radius admissible from anywhere in E: s·√(1 - α²)."""
        return abs(self.s) * math.sqrt(max(1.0 - self.alpha**2, 0.0))

    def margin(self, u: Tensor, x: Tensor) -> Tensor:
        """c_k = ‖u_k‖² - s²(1 - α² x_kᵀXx_k) for u (batch, N, nu) and x (batch, ≥N, nx)."""
        x = x[:, : u.shape[1]]
        X = torch.as_tensor(self.X, dtype=x.dtype, device=x.device)
        quad = torch.einsum("bti,ij,btj->bt", x, X, x)
        return (u**2).sum(-1) - self.s**2 * (1.0 - self.alpha**2 * quad)

    def input_gauge(self, u: Tensor, x: Tensor) -> Tensor:
        """γ(x_k, u_k) = max(√(x_kᵀXx_k), √(α² x_kᵀXx_k + ‖u_k‖²/s²)) for u (batch, N, nu) and
        x (batch, ≥N, nx); ∞ for a non-finite state.

        γ is the gauge of the admissible set {(x, u) : x ∈ E, u ∈ U(x)}: the smallest c with
        (x_k, u_k)/c admissible. So the step is admissible iff γ ≤ 1. γ is positively
        homogeneous and finite outside E as well. Its second term is √(1 + c_k/s²), with c_k
        from :meth:`margin`."""
        x = x[:, : u.shape[1]]
        X = torch.as_tensor(self.X, dtype=x.dtype, device=x.device)
        quad = torch.einsum("bti,ij,btj->bt", x, X, x).clamp_min(0.0)
        joint = self.alpha**2 * quad + (u**2).sum(-1) / self.s**2
        g = torch.sqrt(torch.maximum(quad, joint))
        return torch.where(torch.isfinite(g), g, torch.full_like(g, math.inf))

    def output_gauge(self, C: np.ndarray, y: np.ndarray, tol: float = 1e-9) -> np.ndarray:
        """g_y(y) = √(yᵀYy) with Y = (C X⁻¹ Cᵀ)⁻¹, for outputs y (…, ny) in the units of C:
        y lies in the certified output set {Cx : x ∈ E} iff g_y ≤ 1.

        Computed as min {√(xᵀXx) : Cx = y} = √(yᵀ(MMᵀ)⁺y) with M = C R⁻¹, X = RᵀR; ∞ for y
        outside the range of C (a degenerate output set, ny > nx) and for non-finite y.
        """
        R = np.linalg.cholesky(self.X).T
        M = C @ np.linalg.inv(R)
        G = np.linalg.pinv(M @ M.T)
        y = np.nan_to_num(np.asarray(y, dtype=float), nan=np.inf)
        with np.errstate(invalid="ignore"):
            q = np.einsum("...i,ij,...j->...", y, G, y)
            in_range = np.linalg.norm(y - y @ (M @ M.T @ G).T, axis=-1) <= tol * (
                1.0 + np.linalg.norm(y, axis=-1))
        ok = np.isfinite(q) & in_range
        return np.where(ok, np.sqrt(np.clip(np.where(ok, q, 0.0), 0.0, None)), np.inf)

    def output_inside(self, C: np.ndarray, y: np.ndarray, tol: float = 1e-9) -> np.ndarray:
        """Which outputs y (…, ny) lie in {Cx : x ∈ E} (:meth:`output_gauge` ≤ 1); NaN y ->
        False."""
        return self.output_gauge(C, y, tol) <= 1.0

    def output_half_width(self, C: np.ndarray, y_scale: np.ndarray) -> float:
        """ȳ: half-width of the certified output set {Cx : x ∈ E} in physical units.

        Worst output direction, √λ_min(W) with W = S C X⁻¹ Cᵀ S and S = diag(y_scale);
        for one output this is σ_y·√(C X⁻¹ Cᵀ).
        """
        S = np.diag(np.asarray(y_scale, dtype=float).reshape(-1))
        W = S @ C @ np.linalg.inv(self.X) @ C.T @ S
        return float(np.sqrt(max(np.linalg.eigvalsh(0.5 * (W + W.T))[0], 0.0)))


class DRN(nn.Module):
    """Base class: subclasses define :meth:`matrices` and :meth:`certificate`.

    ``fast_rollout`` (off by default, not saved with the model) makes :meth:`simulate` use the
    compiled rollout of :mod:`sysid.models.fast_rollout` (same map and gradient up to rounding).
    Training switches it on with :func:`rollout_mode` (``train.fast_rollout``); evaluation and
    every saved or reloaded model use the reference :func:`simulate`.
    """

    certificate_kind = "none"
    fast_rollout = False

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
        if self.fast_rollout:
            from .fast_rollout import fast_simulate
            return fast_simulate(m["A"], m["B"], m["B2"], m["C"], m["C2"], m["D21"], u, x0)
        return simulate(m["A"], m["B"], m["B2"], m["C"], m["C2"], m["D21"], u, x0)

    def forward(self, u: Tensor) -> Tensor:
        return self.simulate(u)[0]


@contextmanager
def rollout_mode(model: nn.Module, fast: bool) -> Iterator[None]:
    """Within the block, a DRN ``model`` rolls out with the fast (compiled) rollout if ``fast``;
    the previous setting is restored afterwards. With ``fast`` False nothing changes.

    Raises if ``fast`` is asked for a model that is not a DRN, or if numba is missing.
    """
    if not fast:
        yield
        return
    if not isinstance(model, DRN):
        raise ValueError(f"train.fast_rollout is for DRN models, not {type(model).__name__}")
    from . import fast_rollout  # noqa: F401 - fails here, before training, without numba
    previous = model.fast_rollout
    model.fast_rollout = True
    try:
        yield
    finally:
        model.fast_rollout = previous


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

    After training, :meth:`maximize_s` may find a larger s for the trained matrices on the same
    invariant set, the unit ball (post-processing). It is stored in the buffers ``cert_X``,
    ``cert_H``, ``cert_s`` (saved with the model; ``cert_s`` is 0 while there is none) and
    returned by :meth:`certificate` instead of the parametrization's. Changing θ̂ or switching
    to training mode drops it, since it only holds for the matrices it was computed for.
    ``cert_X`` is then I. The earlier MaxS, which also freed X, is ``maximize_s(unit_ball=
    False)``; its checkpoints hold an ellipsoid in ``cert_X`` and are evaluated on it.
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
        self.register_buffer("cert_X", torch.eye(nx, dtype=dt))
        self.register_buffer("cert_H", torch.zeros(nz, nx, dtype=dt))
        self.register_buffer("cert_s", torch.zeros((), dtype=dt))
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
    def set_certified(self, mats: Dict[str, Tensor], X: Tensor, Lam: Tensor, H: Tensor,
                      s: float, alpha: float) -> float:
        """Set θ̂, α, s and C to a DRN (A, B, B2, C, C2, D21) that carries a strict
        certificate in the paper's form: E = {xᵀXx ≤ 1}, multipliers Λ = diag(``Lam``) and
        H, for this α and s.

        Γ needs X = I, so the state is transformed first: x̃ = T x with TᵀT = X gives
        (TAT⁻¹, TB, TB2, CT⁻¹, C2T⁻¹, D21) and HT⁻¹, the same input-output map with the unit
        ball as invariant set. Then θ̂ = Γ⁻¹ (:func:`gamma_inverse`). Returns the largest
        deviation of Γ(θ̂) from the transformed matrices, per matrix relative to its largest
        entry (absolute for a zero matrix, e.g. B2 = 0).
        """
        like = dict(dtype=torch.float64, device=self.C.device)
        X, Lam, H = (torch.as_tensor(v, **like) for v in (X, Lam, H))
        m = {k: torch.as_tensor(mats[k], **like) for k in MATRICES}
        T = torch.linalg.cholesky(0.5 * (X + X.T)).T  # X = TᵀT
        T_inv = torch.linalg.inv(T)
        target = {"A": T @ m["A"] @ T_inv, "B": T @ m["B"], "B2": T @ m["B2"],
                  "C2": m["C2"] @ T_inv, "D21": m["D21"]}
        theta = gamma_inverse(target, Lam, H @ T_inv, alpha, s,
                              regional=self.certificate_kind == "regional", eps=self.eps)
        for k, v in theta.items():
            self.theta[k].copy_(v)
        self.alpha_raw.fill_(_logit(alpha))
        self.log_s.fill_(math.log(s))
        self.C.copy_(m["C"] @ T_inv)
        self.drop_post_processing()
        got = self._gamma()
        errors = [(got[k] - v).abs().max() / (v.abs().max() if v.any() else 1.0)
                  for k, v in target.items() if v.numel()]
        return float(torch.stack(errors).max())  # NaN if any error is NaN

    @property
    def post_processed(self) -> bool:
        """Whether :meth:`maximize_s` stored a larger certificate."""
        return bool(self.cert_s > 0)

    @torch.no_grad()
    def certificate(self) -> Certificate:
        if self.post_processed:
            return Certificate(self.certificate_kind, X=self.cert_X.cpu().numpy(),
                               H=self.cert_H.cpu().numpy(), s=float(self.cert_s),
                               alpha=float(self.alpha))
        mats = self._gamma()
        return Certificate(self.certificate_kind, X=np.eye(self.nx), H=mats["H"].cpu().numpy(),
                           s=float(self.s), alpha=float(self.alpha))

    @torch.no_grad()
    def maximize_s(self, unit_ball: bool = True
                   ) -> Optional[Union[UnitBallSolution, CertificateSolution]]:
        """Post-processing: the largest regional certificate of the trained matrices on the
        unit ball.

        Γ certifies (A, B, B2, C2, D21) with X = I and the trained s, which need not be the
        largest s for these matrices. MaxS (:meth:`LurePlant.max_s_unit_ball`, the LMIs of the
        regional ISS theorem) keeps the matrices, α and the invariant set (the unit ball,
        X = I) fixed and frees Λ, N = ΛH and ŝ = 1/s², so a larger s enlarges the input map at
        every state, U_new(x) ⊇ U_old(x). Its certificate is stored if s grows and the LMIs
        hold numerically; the model and its predictions do not change. Returns the stored
        solution, else ``None`` (global certificate, MaxS infeasible or not larger).

        ``unit_ball=False`` is the earlier MaxS (until 8 Dec 2026), kept to reproduce older
        results: :meth:`LurePlant.max_s` frees X as well, so the invariant set becomes an
        ellipsoid {xᵀXx ≤ 1} and the input maps before and after are not nested.
        """
        if self.certificate_kind != "regional":
            return None
        m = self.matrices()
        plant = LurePlant.from_matrices(m["A"], m["B"], m["B2"], m["C2"], m["D21"],
                                        float(self.alpha))
        if unit_ball:
            sol = plant.max_s_unit_ball()
            if sol is None or sol.s <= self.certificate().s or not plant.holds_unit_ball(sol):
                return None
            X, H, s = np.eye(self.nx), sol.H, sol.s
        else:
            sol = plant.max_s()
            if sol is None or sol.s <= self.certificate().s or not plant.holds(sol):
                return None
            cert = Certificate.from_lmi(self.certificate_kind, sol.P, sol.L, sol.s,
                                        float(self.alpha))
            X, H, s = cert.X, cert.H, cert.s
        self.cert_X.copy_(torch.as_tensor(X, dtype=self.cert_X.dtype))
        self.cert_H.copy_(torch.as_tensor(H, dtype=self.cert_H.dtype))
        self.cert_s.fill_(s)
        return sol

    def drop_post_processing(self) -> None:
        """Forget the certificate of :meth:`maximize_s` (it belongs to the old θ̂)."""
        self.cert_s.fill_(0.0)

    def train(self, mode: bool = True):
        if mode:
            self.drop_post_processing()
        return super().train(mode)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # checkpoints from before the post-processing have no stored certificate
        for name in ("cert_X", "cert_H", "cert_s"):
            state_dict.setdefault(prefix + name, getattr(self, name).clone())
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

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
        self.drop_post_processing()
