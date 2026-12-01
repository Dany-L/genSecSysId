"""Direct parametrization Γ: free parameters θ̂ -> DRN matrices with a regional certificate.

Model (paper, eq. ``state-space-model``)::

    x_{k+1} = A x_k + B u_k + B2 w_k
    y_k     = C x_k
    v_k     = C2 x_k + D21 u_k,      w_k = dzn(v_k)

Certificate (Theorem ``regional_iss`` with X = I): for α ∈ (0, 1), s > 0 there exist
Λ ∈ D+ and N = ΛH such that, with K = ΛC2 + N and D̄ = ΛD21,

    F = [[-α²I, 0,      Kᵀ,  Aᵀ ],
         [ 0,  -I/s²,   D̄ᵀ,  Bᵀ ],
         [ K,   D̄,    -2Λ,   B2ᵀ],
         [ A,   B,     B2,  -I  ]]  ≺ 0        and      ‖h_i‖ ≤ 1  (⇔ G_i ⪰ 0).

Then the unit ball is forward invariant for inputs with ‖u_k‖² ≤ s²(1 - α²‖x_k‖²).

Construction (paper, Theorem ``direct-parametrization``, and
``notebooks/direct_parametrization-small.ipynb``; n = nx, m = nu, q = nz). :func:`gamma`
follows these steps with the same names:

1. Λ = diag(exp(d)) and R_Λ = √(2Λ), so R_Λ R_Λᵀ = 2Λ.
2. h_i = z_i / √(1 + ‖z_i‖²), so ‖h_i‖ < 1 (H = 0 for the global certificate), and N = ΛH.
3. U = Cayley(X2, Y2, Z2) ∈ R^{q×(n+m)} with UUᵀ ≺ I.
4. Gᵀ = R_Λ U = [K/α, sD̄], which gives K and D̄.
5. J = [[α²I, 0, -Kᵀ], [0, I/s², -D̄ᵀ], [-K, -D̄, 2Λ]] ≻ 0, because its Schur complement is
   2Λ - GᵀG = R_Λ(I - UUᵀ)R_Λ ≻ 0, and its Cholesky factor R_J (R_J R_Jᵀ = J).
6. V = Cayley(X1, Y1, Z1)ᵀ ∈ R^{n×(n+m+q)} with VVᵀ ≺ I.
7. W = V R_Jᵀ = [A, B, B2]. Then W J⁻¹ Wᵀ = VVᵀ ≺ I, which together with J ≻ 0 is F ≺ 0
   (Schur complement of F = [[-J, Wᵀ], [W, -I]]).
8. D21 = Λ⁻¹D̄ and C2 = Λ⁻¹(K - N).

Step 5 writes the Cholesky factor in closed form (:func:`cholesky_J`) instead of factorizing
J numerically, whose I/s² block makes it ill-conditioned for large s. Γ is evaluated in
float64.

Γ maps onto every (A, B, B2, C2, D21) with a strict certificate (X = I) but is not
injective; :func:`gamma_inverse` runs the steps backwards and returns one preimage.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

Tensor = torch.Tensor


def contraction_shapes(rows: int, cols: int) -> Dict[str, Tuple[int, int]]:
    """Free-parameter shapes for a ``rows × cols`` matrix with spectral norm < 1."""
    c, r = min(rows, cols), max(rows, cols)
    return {"X": (c, c), "Y": (c, c), "Z": (r - c, c)}


def cayley(X: Tensor, Y: Tensor, Z: Tensor, eps: float) -> Tensor:
    """Tall Cayley transform with ‖N‖₂ < 1.

    N = [(I - M)(I + M)⁻¹; -2Z(I + M)⁻¹] with M = XᵀX + Y - Yᵀ + ZᵀZ + εI.
    Since M + Mᵀ = 2(XᵀX + ZᵀZ + εI), NᵀN = I - 4(I+M)⁻ᵀ(XᵀX + εI)(I+M)⁻¹ ≺ I.
    """
    c = Y.shape[-1]
    I = torch.eye(c, dtype=Y.dtype, device=Y.device)
    M = X.T @ X + Y - Y.T + Z.T @ Z + eps * I
    inv = torch.linalg.inv(I + M)
    return torch.cat([(I - M) @ inv, -2.0 * Z @ inv], dim=0)


def contraction(X: Tensor, Y: Tensor, Z: Tensor, rows: int, cols: int, eps: float) -> Tensor:
    """``rows × cols`` matrix with spectral norm < 1 (transposed Cayley for wide shapes)."""
    N = cayley(X, Y, Z, eps)
    return N if rows >= cols else N.T


def free_parameter_shapes(nx: int, nu: int, nz: int, regional: bool) -> Dict[str, Tuple[int, ...]]:
    """Shapes of θ̂ (without the output matrix C, which is free)."""
    n, m, q = nx, nu, nz
    shapes: Dict[str, Tuple[int, ...]] = {"d": (q,)}
    if regional:
        shapes["z"] = (q, n)
    for k, v in contraction_shapes(q, n + m).items():
        shapes[f"{k}2"] = v
    for k, v in contraction_shapes(n, n + m + q).items():
        shapes[f"{k}1"] = v
    return shapes


def cholesky_J(alpha: Tensor, s: Tensor, Gt: Tensor, R_Lam: Tensor, U: Tensor, n: int,
               m: int) -> Tensor:
    """Cholesky factor R_J of J = [[α²I, 0, -Kᵀ], [0, I/s², -D̄ᵀ], [-K, -D̄, 2Λ]] (step 5).

    With Gᵀ = [K/α, sD̄] = R_Λ U::

        R_J = [[diag(αI, I/s),  0                 ],
               [-Gᵀ,            R_Λ chol(I - UUᵀ)]]

    is lower triangular with a positive diagonal and R_J R_Jᵀ = J (bottom right:
    GᵀG + R_Λ(I - UUᵀ)R_Λ = R_Λ R_Λ = 2Λ), so it is chol(J), obtained without factorizing
    the ill-conditioned J.
    """
    q = U.shape[0]
    like = dict(dtype=U.dtype, device=U.device)
    D = torch.diag(torch.cat([alpha * torch.ones(n, **like), torch.ones(m, **like) / s]))
    L_S = R_Lam @ torch.linalg.cholesky(torch.eye(q, **like) - U @ U.T)  # 2Λ - GᵀG = L_S L_Sᵀ
    top = torch.cat([D, torch.zeros(n + m, q, **like)], dim=1)
    bottom = torch.cat([-Gt, L_S], dim=1)
    return torch.cat([top, bottom], dim=0)


def gamma(
    p: Dict[str, Tensor],
    nx: int,
    nu: int,
    nz: int,
    alpha: Tensor,
    s: Tensor,
    regional: bool,
    eps: float = 1e-6,
) -> Dict[str, Tensor]:
    """Map the free parameters θ̂ to (A, B, B2, C2, D21) and the certificate (Λ, H).

    Steps 1-8 of the module docstring, named as in
    ``notebooks/direct_parametrization-small.ipynb``.

    Args:
        p: free parameters with the shapes of :func:`free_parameter_shapes`.
        alpha: contraction rate in (0, 1) (scalar tensor).
        s: input scaling > 0 (scalar tensor).
        regional: H from ``p["z"]`` if True, H = 0 (standard sector condition) if False.
    """
    n, m, q = nx, nu, nz
    like = dict(dtype=p["d"].dtype, device=p["d"].device)

    # 1. Λ = diag(exp(d)) and R_Λ with R_Λ R_Λᵀ = 2Λ
    lam = torch.exp(p["d"])
    Lam = torch.diag(lam)
    R_Lam = torch.diag(torch.sqrt(2.0 * lam))

    # 2. H with ‖h_i‖ < 1 (H = 0 for the global certificate) and N = ΛH
    if regional:
        z = p["z"]
        H = z / torch.sqrt(1.0 + (z**2).sum(dim=1, keepdim=True))
    else:
        H = torch.zeros(q, n, **like)
    N = Lam @ H

    # 3. U ∈ R^{q×(n+m)} with UUᵀ ≺ I (the transposed Cayley transform if q < n+m)
    U = contraction(p["X2"], p["Y2"], p["Z2"], q, n + m, eps)

    # 4. Gᵀ = R_Λ U = [K/α, sD̄]
    Gt = R_Lam @ U
    K, Dbar = alpha * Gt[:, :n], Gt[:, n:] / s

    # 5. R_J R_Jᵀ = J = [[α²I, 0, -Kᵀ], [0, I/s², -D̄ᵀ], [-K, -D̄, 2Λ]]
    R_J = cholesky_J(alpha, s, Gt, R_Lam, U, n, m)

    # 6. V ∈ R^{n×(n+m+q)} with VVᵀ ≺ I (wide, so the Cayley transform gives Vᵀ)
    V = cayley(p["X1"], p["Y1"], p["Z1"], eps).T

    # 7. W = V R_Jᵀ = [A, B, B2]
    W = V @ R_J.T
    A, B, B2 = W[:, :n], W[:, n : n + m], W[:, n + m :]

    # 8. D̄ = ΛD21 and K = ΛC2 + N (Λ is diagonal, so Λ⁻¹ divides the rows)
    D21 = Dbar / lam[:, None]
    C2 = (K - N) / lam[:, None]
    return {"A": A, "B": B, "B2": B2, "C2": C2, "D21": D21, "Lam": lam, "H": H}


def cayley_inverse(N: Tensor, eps: float) -> Tuple[Tensor, Tensor, Tensor]:
    """(X, Y, Z) with ``cayley(X, Y, Z, eps) = N`` for a tall N with ‖N‖₂ < 1.

    From N = [N1; N2]: M = (I + N1)⁻¹(I - N1) and Z = -½ N2 (I + M). Since
    I - NᵀN = 4(I+M)⁻ᵀ(sym(M) - ZᵀZ)(I+M)⁻¹, ‖N‖ < 1 makes S = sym(M) - ZᵀZ positive
    definite; X is the Cholesky factor of S - εI (needs S ≻ εI, i.e. N not too close to norm
    1) and Y = ¼(M - Mᵀ). Not unique: any X' with X'ᵀX' = XᵀX, and Y plus any symmetric
    matrix, map to the same N.
    """
    c = N.shape[-1]
    I = torch.eye(c, dtype=N.dtype, device=N.device)
    N1, N2 = N[:c], N[c:]
    M = torch.linalg.solve(I + N1, I - N1)
    Z = -0.5 * N2 @ (I + M)
    S = 0.5 * (M + M.T) - Z.T @ Z - eps * I
    L, info = torch.linalg.cholesky_ex(0.5 * (S + S.T))
    if int(info) != 0:
        raise ValueError("cayley_inverse: ‖N‖ is too close to 1 for the dissipation ε = "
                         f"{eps:g} (smallest eigenvalue of S - εI: "
                         f"{float(torch.linalg.eigvalsh(0.5 * (S + S.T)).min()):.3g})")
    return L.T, 0.25 * (M - M.T), Z


def gamma_inverse(
    mats: Dict[str, Tensor],
    Lam: Tensor,
    H: Tensor,
    alpha: float,
    s: float,
    regional: bool,
    eps: float = 1e-6,
) -> Dict[str, Tensor]:
    """A preimage of Γ: free parameters θ̂ with Γ(θ̂, α, s) = (A, B, B2, C2, D21).

    The matrices must carry a strict certificate with X = I (unit ball): the multipliers
    Λ = diag(``Lam``) ≻ 0 and H (‖h_i‖ < 1; H = 0 for ``regional=False``) such that F ≺ 0
    for this α and s. Γ is surjective onto such matrices but not injective; this runs steps
    8 to 1 of the module docstring backwards and picks one θ̂ (see :func:`cayley_inverse`).
    """
    A, B, B2, C2, D21 = (mats[k] for k in ("A", "B", "B2", "C2", "D21"))
    n, m = B.shape
    q = C2.shape[0]
    alpha_t = torch.as_tensor(alpha, dtype=A.dtype)
    s_t = torch.as_tensor(s, dtype=A.dtype)
    p: Dict[str, Tensor] = {"d": torch.log(Lam)}  # 1. Λ = diag(exp(d))

    # 2. h_i = z_i / √(1 + ‖z_i‖²)  <=>  z_i = h_i / √(1 - ‖h_i‖²)
    if regional:
        h2 = (H**2).sum(dim=1, keepdim=True)
        if bool((h2 >= 1).any()):
            raise ValueError(f"gamma_inverse: max ‖h_i‖ = {float(h2.max().sqrt()):.6g} ≥ 1")
        p["z"] = H / torch.sqrt(1.0 - h2)
    elif bool((H != 0).any()):
        raise ValueError("gamma_inverse: a global certificate needs H = 0")

    # 8. (backwards) K = Λ(C2 + H), D̄ = ΛD21;  4. Gᵀ = [K/α, sD̄] = R_Λ U
    K = Lam[:, None] * (C2 + H)
    Dbar = Lam[:, None] * D21
    R_Lam = torch.diag(torch.sqrt(2.0 * Lam))
    Gt = torch.cat([K / alpha_t, s_t * Dbar], dim=1)
    U = torch.linalg.solve(R_Lam, Gt)  # 3. U = R_Λ⁻¹ Gᵀ, ‖U‖ < 1 because J ≻ 0
    X2, Y2, Z2 = cayley_inverse(U if q >= n + m else U.T, eps)
    p.update({"X2": X2, "Y2": Y2, "Z2": Z2})

    # 5. R_J, 7. W = V R_Jᵀ  =>  V = W R_J⁻ᵀ, ‖V‖ < 1 because F ≺ 0
    R_J = cholesky_J(alpha_t, s_t, Gt, R_Lam, U, n, m)
    W = torch.cat([A, B, B2], dim=1)
    V = torch.linalg.solve_triangular(R_J, W.T, upper=False).T  # W R_J⁻ᵀ
    X1, Y1, Z1 = cayley_inverse(V.T, eps)  # 6. V = Cayley(X1, Y1, Z1)ᵀ
    p.update({"X1": X1, "Y1": Y1, "Z1": Z1})
    return p


def certificate_margins(
    A, B, B2, C2, D21, Lam, H, alpha: float, s: float
) -> Dict[str, float]:
    """Check the conditions of Theorem 1 numerically (float64 numpy).

    Returns ``max_eig_F`` (< 0 when F ≺ 0) and ``max_h_norm`` (≤ 1 when every G_i ⪰ 0).
    """
    A, B, B2, C2, D21, H = (np.asarray(t, dtype=np.float64) for t in (A, B, B2, C2, D21, H))
    lam = np.asarray(Lam, dtype=np.float64).reshape(-1)
    n, m, q = A.shape[0], B.shape[1], lam.shape[0]
    L = np.diag(lam)
    K = L @ C2 + L @ H
    Dbar = L @ D21
    F = np.block(
        [
            [-(alpha**2) * np.eye(n), np.zeros((n, m)), K.T, A.T],
            [np.zeros((m, n)), -np.eye(m) / s**2, Dbar.T, B.T],
            [K, Dbar, -2.0 * L, B2.T],
            [A, B, B2, -np.eye(n)],
        ]
    )
    F = 0.5 * (F + F.T)
    return {
        "max_eig_F": float(np.linalg.eigvalsh(F).max()),
        "max_h_norm": float(np.linalg.norm(H, axis=1).max()) if q else 0.0,
    }
