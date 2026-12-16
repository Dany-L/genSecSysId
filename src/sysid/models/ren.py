"""Contracting recurrent equilibrium network (C-REN): acyclic, direct parametrization.

Revay, Wang, Manchester, "Recurrent Equilibrium Networks: Flexible Dynamic Models With
Guaranteed Stability and Robustness", IEEE TAC 69(5), 2024. Ported from the pre-merge pipeline
(python/src/sysid/models/ren.py, commit 6f5e33e), with a compiled rollout.

Model (explicit form, eqs. (6)-(10) of the paper)::

    x_{k+1} = A x_k + B1 w_k + B2 u_k + b_x
    v_k     = C1 x_k + D11 w_k + D12 u_k + b_v,     w_k = σ(v_k)   (elementwise)
    y_k     = C2 x_k + D21 w_k + D22 u_k + b_y

D11 is strictly lower triangular ("acyclic"), so w_k is computed neuron by neuron, and σ is
slope-restricted in [0, 1] (tanh, relu).

Direct parametrization (Section V-A): every value of the free parameters (X, Y1, B2, D12, C2,
D21, D22, biases) gives a contracting model. With n = nx, q = nv,

    H = XᵀX + εI, partitioned into blocks of size n, q, n:
        F = H31,  B1~ = H32,  P = H33,  C1~ = -H21                       (22)
        E = (H11 + P / ᾱ² + Y1 - Y1ᵀ) / 2                                (23)
        H22 = Φ - L - Lᵀ  (Φ diagonal, L strictly lower triangular)       (25)
        Λ = Φ / 2,  D11~ = L                                             (26)

and A = E⁻¹F, B1 = E⁻¹B1~, B2 = E⁻¹B2~, C1 = Λ⁻¹C1~, D11 = Λ⁻¹L, D12 = Λ⁻¹D12~. The implicit
parameters satisfy the contraction LMI (19) for every parameter value
(:meth:`ContractingREN.contraction_lmi`). ᾱ = 1 is the paper's C-REN; ᾱ < 1 also bounds the
contraction rate.

The contraction is GLOBAL: every trajectory forgets its initial state, and with zero input the
model returns to its rest response. A C-REN therefore cannot reproduce the diverging
trajectories of a regionally stable system; it is the globally stable baseline for the
regionally certified DRN. For the evaluation its certificate is ``global`` (every input
admissible, µ = ∞), like a DRN with ``certificate: global``.

Rollout: :func:`ren_simulate` runs the recursion in compiled loops (numba) with a hand-written
backward pass (float64, CPU), the same scheme as :mod:`sysid.models.fast_rollout`.
:func:`ren_simulate_reference` is the plain PyTorch loop the tests compare it with.

Backward, with row vectors λ_k = dL/dx_k, μ_k = dL/dw_k (direct part) and ν_k = dL/dv_k::

    μ_k = dL/dw_k|direct + λ_{k+1} B1
    ν_{k,j} = σ'(v_{k,j}) (μ_{k,j} + Σ_{i>j} D11[i, j] ν_{k,i})      (j = q-1 .. 0)
    λ_k = dL/dx_k|direct + λ_{k+1} A + ν_k C1,    λ_N = dL/dx_N
    dA = Σ λ_{k+1}ᵀ x_k,  dB1 = Σ λ_{k+1}ᵀ w_k,  dC1 = Σ ν_kᵀ x_k,  dD11 = tril(Σ ν_kᵀ w_k, -1),
    d(B2 u_k + b_x) = λ_{k+1},  d(D12 u_k + b_v) = ν_k,  dx0 = λ_0.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .drn import Certificate

try:
    from numba import njit
except ImportError:  # numba is optional: the other models and the tests work without it
    njit = None

Tensor = torch.Tensor

ACTIVATIONS = ("tanh", "relu")


# --- compiled rollout ----------------------------------------------------------------------

def _require_numba() -> None:
    if njit is None:
        raise ImportError("the C-REN (model.type 'ren') needs numba: pip install \"numba==0.60.0\"")


def _compiled(f):
    return f if njit is None else njit(cache=True)(f)


@_compiled
def _forward(A, B1, C1, D11, Bu, Du, x0, X, V, W, act):
    """States X (b, N+1, nx), pre-activations V and activations W (b, N, q)."""
    b, N, nx = Bu.shape
    q = C1.shape[0]
    for i in range(b):
        for r in range(nx):
            X[i, 0, r] = x0[i, r]
        for k in range(N):
            for j in range(q):
                s = Du[i, k, j]
                for c in range(nx):
                    s += C1[j, c] * X[i, k, c]
                for m in range(j):
                    s += D11[j, m] * W[i, k, m]
                V[i, k, j] = s
                if act == 0:
                    W[i, k, j] = math.tanh(s)
                elif s > 0.0:
                    W[i, k, j] = s
                elif s != s:  # NaN stays NaN
                    W[i, k, j] = s
                else:
                    W[i, k, j] = 0.0
            for r in range(nx):
                s = Bu[i, k, r]
                for c in range(nx):
                    s += A[r, c] * X[i, k, c]
                for j in range(q):
                    s += B1[r, j] * W[i, k, j]
                X[i, k + 1, r] = s


@_compiled
def _backward(A, B1, C1, D11, GX, GW, V, W, Lam, NU, act):
    """Adjoint recursion: Lam = dL/dx_k (b, N+1, nx), NU = dL/dv_k (b, N, q), from the direct
    contributions GX (b, N+1, nx), GW (b, N, q) and the stored V, W."""
    b, N1, nx = GX.shape
    N = N1 - 1
    q = C1.shape[0]
    mu = np.empty(q)
    for i in range(b):
        for r in range(nx):
            Lam[i, N, r] = GX[i, N, r]
        for k in range(N - 1, -1, -1):
            for j in range(q):
                s = GW[i, k, j]
                for r in range(nx):
                    s += Lam[i, k + 1, r] * B1[r, j]
                mu[j] = s
            for j in range(q - 1, -1, -1):
                s = mu[j]
                for m in range(j + 1, q):
                    s += D11[m, j] * NU[i, k, m]
                if act == 0:
                    w = W[i, k, j]
                    NU[i, k, j] = (1.0 - w * w) * s
                elif V[i, k, j] > 0.0:
                    NU[i, k, j] = s
                else:
                    NU[i, k, j] = 0.0
            for c in range(nx):
                s = GX[i, k, c]
                for r in range(nx):
                    s += Lam[i, k + 1, r] * A[r, c]
                for j in range(q):
                    s += NU[i, k, j] * C1[j, c]
                Lam[i, k, c] = s


def _np(t: Tensor) -> np.ndarray:
    return t.detach().contiguous().numpy()


def _run_forward(A, B1, C1, D11, Bu, Du, x0, act: int):
    b, N, nx = Bu.shape
    q = C1.shape[0]
    X = np.empty((b, N + 1, nx))
    V, W = np.empty((b, N, q)), np.empty((b, N, q))
    _forward(_np(A), _np(B1), _np(C1), _np(D11), _np(Bu), _np(Du), _np(x0), X, V, W, act)
    return torch.from_numpy(X), torch.from_numpy(V), torch.from_numpy(W)


class _RenRollout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, B1, C1, D11, Bu, Du, x0, act):
        X, V, W = _run_forward(A, B1, C1, D11, Bu, Du, x0, act)
        ctx.act = act
        ctx.save_for_backward(A, B1, C1, D11, X, V, W)
        return X, W

    @staticmethod
    def backward(ctx, gX, gW):
        A, B1, C1, D11, X, V, W = ctx.saved_tensors
        b, N, q = W.shape
        nx = A.shape[0]
        GX = torch.zeros(b, N + 1, nx, dtype=X.dtype) if gX is None else gX.contiguous()
        GW = torch.zeros(b, N, q, dtype=X.dtype) if gW is None else gW.contiguous()
        Lam, NU = np.empty((b, N + 1, nx)), np.empty((b, N, q))
        _backward(_np(A), _np(B1), _np(C1), _np(D11), _np(GX), _np(GW), _np(V), _np(W),
                  Lam, NU, ctx.act)
        Lam, NU = torch.from_numpy(Lam), torch.from_numpy(NU)
        L1, NUf = Lam[:, 1:].reshape(-1, nx), NU.reshape(-1, q)
        Xf, Wf = X[:, :-1].reshape(-1, nx), W.reshape(-1, q)
        need = ctx.needs_input_grad
        dA = L1.T @ Xf if need[0] else None
        dB1 = L1.T @ Wf if need[1] else None
        dC1 = NUf.T @ Xf if need[2] else None
        dD11 = torch.tril(NUf.T @ Wf, -1) if need[3] else None
        dBu = Lam[:, 1:].clone() if need[4] else None
        dDu = NU if need[5] else None
        dx0 = Lam[:, 0].clone() if need[6] else None
        return dA, dB1, dC1, dD11, dBu, dDu, dx0, None


def _check(tensors) -> None:
    _require_numba()
    if any(t.dtype != torch.float64 or t.device.type != "cpu" for t in tensors):
        raise TypeError("the C-REN rollout needs float64 tensors on the CPU")


def ren_simulate(m: Dict[str, Tensor], u: Tensor, x0: Optional[Tensor] = None,
                 activation: str = "tanh") -> Tuple[Tensor, Tensor]:
    """(y, x) for u (batch, N, nu): y (batch, N, ny), states x_0..x_N (batch, N + 1, nx); x0
    zero if None. ``m`` holds the explicit parameters (:meth:`ContractingREN.matrices`)."""
    act = ACTIVATIONS.index(activation)
    batch, nx = u.shape[0], m["A"].shape[0]
    x0 = u.new_zeros(batch, nx) if x0 is None else x0.reshape(batch, nx).to(u)
    _check((m["A"], m["B1"], m["C1"], m["D11"], m["B2"], m["D12"], u, x0))
    if not (torch.is_grad_enabled() and any(t.requires_grad for t in (*m.values(), u, x0))):
        return _simulate_chunked(m, u, x0, act)
    Bu = u @ m["B2"].T + m["bx"]
    Du = u @ m["D12"].T + m["bv"]
    X, W = _RenRollout.apply(m["A"], m["B1"], m["C1"], m["D11"], Bu, Du, x0, act)
    y = X[:, :-1] @ m["C2"].T + W @ m["D21"].T + u @ m["D22"].T + m["by"]
    return y, X


def _simulate_chunked(m: Dict[str, Tensor], u: Tensor, x0: Tensor, act: int,
                      chunk: int = 2048) -> Tuple[Tensor, Tensor]:
    """The rollout without gradients, ``chunk`` steps at a time: the (batch, N, nv) arrays exist
    for one chunk only. In one piece, evaluating a long, padded split at nv 256 took ~5 GB."""
    b, N, _ = u.shape
    X = u.new_empty(b, N + 1, x0.shape[1])
    y = u.new_empty(b, N, m["C2"].shape[0])
    X[:, 0] = x0
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        uc = u[:, s:e]
        Bu = uc @ m["B2"].T + m["bx"]
        Du = uc @ m["D12"].T + m["bv"]
        Xc, _, Wc = _run_forward(m["A"], m["B1"], m["C1"], m["D11"], Bu, Du, X[:, s], act)
        X[:, s + 1:e + 1] = Xc[:, 1:]
        y[:, s:e] = Xc[:, :-1] @ m["C2"].T + Wc @ m["D21"].T + uc @ m["D22"].T + m["by"]
    return y, X


def ren_simulate_reference(m: Dict[str, Tensor], u: Tensor, x0: Optional[Tensor] = None,
                           activation: str = "tanh") -> Tuple[Tensor, Tensor]:
    """The same map as :func:`ren_simulate`, one step and one neuron at a time in PyTorch."""
    sigma = torch.tanh if activation == "tanh" else torch.relu
    batch, N, _ = u.shape
    nx, q = m["A"].shape[0], m["C1"].shape[0]
    x = u.new_zeros(batch, nx) if x0 is None else x0.reshape(batch, nx).to(u)
    xs, ys = [x], []
    for k in range(N):
        uk = u[:, k]
        acc = x @ m["C1"].T + uk @ m["D12"].T + m["bv"]
        cols = []
        for j in range(q):
            pre = acc[:, j]
            if j:
                pre = pre + torch.stack(cols, 1) @ m["D11"][j, :j]
            cols.append(sigma(pre))
        w = torch.stack(cols, 1)
        ys.append(x @ m["C2"].T + w @ m["D21"].T + uk @ m["D22"].T + m["by"])
        x = x @ m["A"].T + w @ m["B1"].T + uk @ m["B2"].T + m["bx"]
        xs.append(x)
    return torch.stack(ys, 1), torch.stack(xs, 1)


# --- model ---------------------------------------------------------------------------------

class ContractingREN(nn.Module):
    """Acyclic C-REN with the direct parametrization of Revay et al. (2024).

    Args:
        nu, ny: input and output dimension.
        nx: state dimension n.
        nv: neurons q of the equilibrium layer.
        activation: ``tanh`` or ``relu``.
        eps: ε in H = XᵀX + εI.
        alpha_bar: contraction-rate bound ᾱ (1 = the paper's C-REN).
        init: ``identity`` (E = P = I, A = init_a·I, small couplings; :meth:`init_identity`)
            or ``random`` (X ~ N(0, 1/(2n + q)): fast dynamics, spectral radius ~0.4).
        init_a: the diagonal of A for ``identity``.
    """

    certificate_kind = "global"

    def __init__(self, nu: int, ny: int, nx: int, nv: int, activation: str = "tanh",
                 eps: float = 1e-3, alpha_bar: float = 1.0, init: str = "identity",
                 init_a: float = 0.99):
        super().__init__()
        _require_numba()
        if activation not in ACTIVATIONS:
            raise ValueError(f"C-REN activation must be one of {ACTIVATIONS}, got {activation!r}")
        if init not in ("random", "identity"):
            raise ValueError(f"C-REN init must be 'random' or 'identity', got {init!r}")
        if not 0.0 < alpha_bar <= 1.0:
            raise ValueError(f"alpha_bar must lie in (0, 1], got {alpha_bar}")
        self.nu, self.ny, self.nx, self.nv = nu, ny, nx, nv
        self.activation = activation
        self.eps = float(eps)
        self.alpha_bar = float(alpha_bar)
        dt = torch.float64

        def glorot(rows: int, cols: int) -> nn.Parameter:
            return nn.Parameter(torch.randn(rows, cols, dtype=dt) * math.sqrt(2.0 / (rows + cols)))

        d = 2 * nx + nv
        self.X = nn.Parameter(torch.randn(d, d, dtype=dt) * math.sqrt(1.0 / d))
        self.Y1 = glorot(nx, nx)
        self.B2_tilde = glorot(nx, nu)
        self.D12_tilde = glorot(nv, nu)
        self.C2 = glorot(ny, nx)
        self.D21 = glorot(ny, nv)
        self.D22 = nn.Parameter(torch.zeros(ny, nu, dtype=dt))
        self.bx = nn.Parameter(torch.zeros(nx, dtype=dt))
        self.bv = nn.Parameter(torch.zeros(nv, dtype=dt))
        self.by = nn.Parameter(torch.zeros(ny, dtype=dt))
        if init == "identity":
            self.init_identity(a=init_a)

    @property
    def certified(self) -> bool:
        return True

    @torch.no_grad()
    def init_identity(self, a: float = 0.99, coupling_std: float = 0.05,
                      generator: Optional[torch.Generator] = None) -> None:
        """Start from slow, decoupled linear dynamics A = a·I (like the DRN's identity init).

        Builds the target H (blocks n, q, n) with H11 = 2I - P/ᾱ², H33 = P = I, H31 = F = a·I
        (so E = I, A = a·I), H22 = 2I - L - Lᵀ (Λ = I, D11 = L small, strictly lower), and
        small random couplings H21 = -C1~, H32 = B1~; then X = chol(H - εI)ᵀ, so XᵀX + εI = H,
        and Y1 = 0. The couplings are halved until H > 0. Contraction holds either way; this
        only chooses where in the contracting set training starts.
        """
        n, q = self.nx, self.nv
        dt = self.X.dtype
        g = generator
        scale = coupling_std
        for _ in range(30):
            P = torch.eye(n, dtype=dt)
            L = torch.tril(torch.randn(q, q, generator=g, dtype=dt), -1) * scale
            H = torch.zeros(2 * n + q, 2 * n + q, dtype=dt)
            H[:n, :n] = 2 * torch.eye(n, dtype=dt) - P / self.alpha_bar ** 2
            H[n:n + q, :n] = torch.randn(q, n, generator=g, dtype=dt) * scale
            H[n:n + q, n:n + q] = 2 * torch.eye(q, dtype=dt) - L - L.T
            H[n + q:, :n] = a * torch.eye(n, dtype=dt)
            H[n + q:, n:n + q] = torch.randn(n, q, generator=g, dtype=dt) * scale
            H[n + q:, n + q:] = P
            H = torch.tril(H) + torch.tril(H, -1).T
            target = H - self.eps * torch.eye(2 * n + q, dtype=dt)
            if torch.linalg.eigvalsh(target).min() > 1e-9:
                self.X.copy_(torch.linalg.cholesky(target).T)
                self.Y1.zero_()
                return
            scale *= 0.5
        raise RuntimeError("init_identity: could not build a positive definite H; lower init_a")

    # --- parametrization ----------------------------------------------------------------
    def implicit_parameters(self) -> Dict[str, Tensor]:
        """E, F, P, Λ, B1~, C1~, D11~ (= L), W from the direct parametrization."""
        n, q = self.nx, self.nv
        d = 2 * n + q
        H = self.X.T @ self.X + self.eps * torch.eye(d, dtype=self.X.dtype, device=self.X.device)
        H11, H21, H22 = H[:n, :n], H[n:n + q, :n], H[n:n + q, n:n + q]
        H31, H32, H33 = H[n + q:, :n], H[n + q:, n:n + q], H[n + q:, n + q:]
        P = H33
        E = 0.5 * (H11 + P / self.alpha_bar ** 2 + self.Y1 - self.Y1.T)
        Phi = torch.diagonal(H22)
        L = -torch.tril(H22, diagonal=-1)
        Lam = 0.5 * Phi
        W = torch.diag(2 * Lam) - L - L.T
        return {"E": E, "F": H31, "P": P, "B1": H32, "C1": -H21, "Lambda": Lam, "D11": L, "W": W}

    def matrices(self) -> Dict[str, Tensor]:
        """The explicit parameters A, B1, B2, C1, D11, D12, C2, D21, D22 and the biases."""
        imp = self.implicit_parameters()
        E_inv = torch.linalg.inv(imp["E"])
        lam = imp["Lambda"].unsqueeze(1)
        return {"A": E_inv @ imp["F"], "B1": E_inv @ imp["B1"], "B2": E_inv @ self.B2_tilde,
                "C1": imp["C1"] / lam, "D11": imp["D11"] / lam, "D12": self.D12_tilde / lam,
                "C2": self.C2, "D21": self.D21, "D22": self.D22,
                "bx": self.bx, "bv": self.bv, "by": self.by}

    def contraction_lmi(self) -> Tensor:
        """The LMI matrix of (19); positive definite for every parameter value."""
        imp = self.implicit_parameters()
        top = torch.cat([imp["E"] + imp["E"].T - imp["P"] / self.alpha_bar ** 2,
                         -imp["C1"].T, imp["F"].T], 1)
        mid = torch.cat([-imp["C1"], imp["W"], imp["B1"].T], 1)
        bot = torch.cat([imp["F"], imp["B1"], imp["P"]], 1)
        return torch.cat([top, mid, bot], 0)

    # --- interface of the sysid models --------------------------------------------------
    def certificate(self):
        """Global: every input admissible (µ = ∞ in the evaluation). X, H and s carry no
        regional meaning (as for a DRN with ``certificate: global``)."""
        return Certificate("global", X=np.eye(self.nx), H=np.zeros((self.nv, self.nx)),
                           s=1.0, alpha=self.alpha_bar)

    def simulate(self, u: Tensor, x0: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """(y, x) for inputs u (batch, N, nu), states x_0..x_N."""
        m = self.matrices()
        return ren_simulate(m, u.to(m["A"].dtype), x0, self.activation)

    def forward(self, u: Tensor) -> Tensor:
        return self.simulate(u)[0]
