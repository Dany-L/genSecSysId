"""Fast DRN rollout for training (``train.fast_rollout``): compiled loops (numba) and a
hand-written backward pass.

Computes the same map as :func:`sysid.models.drn.simulate`::

    v_k = C2 x_k + D21 u_k,   w_k = dzn(v_k) = v_k - clamp(v_k, -1, 1),
    x_{k+1} = A x_k + B u_k + B2 w_k,   y_k = C x_k,

and its gradient. Only the order of the floating-point additions differs from the reference, so
outputs and gradients agree up to rounding (~1e-15 relative). The reference rollout runs one
step at a time through PyTorch and autograd; for the small DRNs that costs ~100 µs per step,
almost all of it per-call overhead.

Backward, with row vectors λ_k = dL/dx_k, g_k = dL/dy_k and m_k = dzn'(v_k)::

    gv_k = m_k ⊙ (λ_{k+1} B2)                           (dL/dv_k)
    λ_k  = λ_{k+1} A + gv_k C2 + g_k C + dL/dX_k,         λ_N = dL/dX_N
    dA = Σ λ_{k+1}ᵀ x_k,   dB = Σ λ_{k+1}ᵀ u_k,   dB2 = Σ λ_{k+1}ᵀ w_k,
    dC2 = Σ gv_kᵀ x_k,     dD21 = Σ gv_kᵀ u_k,    dC = Σ g_kᵀ x_k,
    du_k = λ_{k+1} B + gv_k D21,   dx0 = λ_0.

The recursions in x and λ are numba loops; the sums over k are single matrix products. m_k is 1
where torch's clamp backward passes no gradient (v < -1, v > 1, or NaN), as in autograd.

float64 on the CPU only. Without a gradient (``torch.no_grad`` or no input requiring one) only
the states are stored and the time steps are processed in blocks, as in the reference.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch

try:
    from numba import njit
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise ImportError("train.fast_rollout needs numba (pip install \"numba==0.60.0\")") from exc

from .drn import NO_GRAD_CHUNK, needs_grad, simulate_in_blocks  # noqa: E402

Tensor = torch.Tensor


@njit(cache=True)
def _forward(A, B2, C2, Bu, Du, x0, X, V, W, keep):
    """States X (b, N+1, nx); with ``keep`` also v (V) and w = dzn(v) (W), (b, N, nz) each,
    for the backward pass. Without ``keep``, V and W are (1, 1, nz) scratch arrays."""
    b, N, nx = Bu.shape
    nz = C2.shape[0]
    for i in range(b):
        for r in range(nx):
            X[i, 0, r] = x0[i, r]
        for k in range(N):
            ii = i if keep else 0
            kk = k if keep else 0
            for j in range(nz):
                s = Du[i, k, j]
                for l in range(nx):
                    s += C2[j, l] * X[i, k, l]
                V[ii, kk, j] = s
                if s > 1.0:
                    W[ii, kk, j] = s - 1.0
                elif s < -1.0:
                    W[ii, kk, j] = s + 1.0
                elif s != s:          # NaN: the reference gives NaN - NaN = NaN
                    W[ii, kk, j] = s
                else:
                    W[ii, kk, j] = 0.0
            for r in range(nx):
                s = Bu[i, k, r]
                for l in range(nx):
                    s += A[r, l] * X[i, k, l]
                for j in range(nz):
                    s += B2[r, j] * W[ii, kk, j]
                X[i, k + 1, r] = s


@njit(cache=True)
def _backward(A, B2, C2, G, V, Lam, GV):
    """Adjoint recursion: Lam = dL/dx_k (b, N+1, nx), GV = dL/dv_k (b, N, nz), from the direct
    contributions G (b, N+1, nx) and the stored dead-zone inputs V."""
    b, N1, nx = G.shape
    N = N1 - 1
    nz = C2.shape[0]
    for i in range(b):
        for r in range(nx):
            Lam[i, N, r] = G[i, N, r]
        for k in range(N - 1, -1, -1):
            for j in range(nz):
                v = V[i, k, j]
                if v >= -1.0 and v <= 1.0:   # inside the dead zone: dzn' = 0
                    GV[i, k, j] = 0.0
                else:                         # outside it, or NaN (as torch's clamp backward)
                    s = 0.0
                    for r in range(nx):
                        s += Lam[i, k + 1, r] * B2[r, j]
                    GV[i, k, j] = s
            for l in range(nx):
                s = G[i, k, l]
                for r in range(nx):
                    s += Lam[i, k + 1, r] * A[r, l]
                for j in range(nz):
                    s += GV[i, k, j] * C2[j, l]
                Lam[i, k, l] = s


def _np(t: Tensor) -> np.ndarray:
    return t.detach().contiguous().numpy()


def _run_forward(A, B, B2, C2, D21, u, x0, keep: bool):
    b, N, _ = u.shape
    nx, nz = A.shape[0], C2.shape[0]
    with torch.no_grad():
        Bu, Du = _np(u @ B.T), _np(u @ D21.T)
    X = np.empty((b, N + 1, nx))
    shape = (b, N, nz) if keep else (1, 1, nz)
    V, W = np.empty(shape), np.empty(shape)
    _forward(_np(A), _np(B2), _np(C2), Bu, Du, _np(x0), X, V, W, keep)
    return torch.from_numpy(X), torch.from_numpy(V), torch.from_numpy(W)


class _FastRollout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, B, B2, C, C2, D21, u, x0):
        X, V, W = _run_forward(A, B, B2, C2, D21, u, x0, keep=True)
        ctx.save_for_backward(A, B, B2, C, C2, D21, u, X, V, W)
        return X[:, :-1] @ C.T, X

    @staticmethod
    def backward(ctx, gY, gX):
        A, B, B2, C, C2, D21, u, X, V, W = ctx.saved_tensors
        b, N, nu = u.shape
        nx, nz = A.shape[0], C2.shape[0]
        G = torch.zeros(b, N + 1, nx, dtype=X.dtype)
        if gY is not None:
            G[:, :N] = gY @ C
        if gX is not None:
            G += gX
        Lam = np.empty((b, N + 1, nx))
        GV = np.empty((b, N, nz))
        _backward(_np(A), _np(B2), _np(C2), _np(G), _np(V), Lam, GV)
        Lam, GV = torch.from_numpy(Lam), torch.from_numpy(GV)
        L1, GVf = Lam[:, 1:].reshape(-1, nx), GV.reshape(-1, nz)
        Xf, uf, Wf = X[:, :-1].reshape(-1, nx), u.reshape(-1, nu), W.reshape(-1, nz)
        need = ctx.needs_input_grad
        dA = L1.T @ Xf if need[0] else None
        dB = L1.T @ uf if need[1] else None
        dB2 = L1.T @ Wf if need[2] else None
        dC = gY.reshape(-1, gY.shape[-1]).T @ Xf if need[3] and gY is not None else None
        dC2 = GVf.T @ Xf if need[4] else None
        dD21 = GVf.T @ uf if need[5] else None
        du = (L1 @ B + GVf @ D21).reshape(b, N, nu) if need[6] else None
        dx0 = Lam[:, 0] if need[7] else None
        return dA, dB, dB2, dC, dC2, dD21, du, dx0


def fast_simulate(
    A: Tensor, B: Tensor, B2: Tensor, C: Tensor, C2: Tensor, D21: Tensor, u: Tensor,
    x0: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Drop-in for :func:`sysid.models.drn.simulate`: (y, x) for u (batch, N, nu), y (batch, N,
    ny) and the states x_0..x_N (batch, N + 1, nx); x0 zero if None."""
    tensors = (A, B, B2, C, C2, D21, u) + (() if x0 is None else (x0,))
    if any(t.dtype != torch.float64 or t.device.type != "cpu" for t in tensors):
        raise TypeError("the fast rollout (train.fast_rollout) needs float64 tensors on the CPU")
    batch, nx = u.shape[0], A.shape[0]
    x0 = u.new_zeros(batch, nx) if x0 is None else x0.reshape(batch, nx).to(u)
    if needs_grad(A, B, B2, C, C2, D21, u, x0):
        return _FastRollout.apply(A, B, B2, C, C2, D21, u, x0)
    if u.shape[1] > NO_GRAD_CHUNK:
        return simulate_in_blocks(fast_simulate, (A, B, B2, C, C2, D21), u, x0)
    X, _, _ = _run_forward(A, B, B2, C2, D21, u, x0, keep=False)
    with torch.no_grad():
        return X[:, :-1] @ C.T, X
