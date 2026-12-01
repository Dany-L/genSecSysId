"""Γ produces matrices that satisfy Theorem 1 for every free parameter value."""

import numpy as np
import pytest
import torch

from sysid.models.parametrization import (cayley, cayley_inverse, certificate_margins,
                                          cholesky_J, contraction, contraction_shapes,
                                          free_parameter_shapes, gamma, gamma_inverse)

SHAPES = [(2, 1, 20), (2, 1, 4), (3, 2, 2), (1, 1, 1), (8, 2, 64), (4, 3, 5)]  # incl. q < n+m


def _random_theta(nx, nu, nz, regional, scale, g):
    shapes = free_parameter_shapes(nx, nu, nz, regional)
    return {k: torch.randn(*v, generator=g, dtype=torch.float64) * scale
            for k, v in shapes.items()}


def _margins(m, alpha, s):
    return certificate_margins(*(m[k].detach().numpy() for k in
                                 ("A", "B", "B2", "C2", "D21", "Lam", "H")), alpha=alpha, s=s)


@pytest.mark.parametrize("rows,cols", [(5, 3), (3, 5), (4, 4), (1, 6)])
def test_contraction_has_norm_below_one(rows, cols):
    g = torch.Generator().manual_seed(0)
    for scale in (0.01, 1.0, 10.0):
        p = {k: torch.randn(*v, generator=g, dtype=torch.float64) * scale
             for k, v in contraction_shapes(rows, cols).items()}
        N = contraction(p["X"], p["Y"], p["Z"], rows, cols, eps=1e-6)
        assert N.shape == (rows, cols)
        assert torch.linalg.matrix_norm(N, ord=2) < 1.0


def test_cayley_without_dissipation_is_semi_orthogonal():
    g = torch.Generator().manual_seed(1)
    Y = torch.randn(3, 3, generator=g, dtype=torch.float64)
    Z = torch.randn(2, 3, generator=g, dtype=torch.float64)
    N = cayley(torch.zeros(3, 3, dtype=torch.float64), Y, Z, eps=0.0)
    assert torch.allclose(N.T @ N, torch.eye(3, dtype=torch.float64), atol=1e-12)


@pytest.mark.parametrize("nx,nu,nz", SHAPES)
@pytest.mark.parametrize("regional", [True, False])
def test_conditions_hold_by_construction(nx, nu, nz, regional):
    g = torch.Generator().manual_seed(nx * 100 + nu * 10 + nz)
    for scale in (0.01, 0.1, 1.0, 3.0):
        for alpha, s in ((0.5, 0.1), (0.99, 1.0), (0.9999, 100.0)):
            p = _random_theta(nx, nu, nz, regional, scale, g)
            m = gamma(p, nx, nu, nz, torch.tensor(alpha, dtype=torch.float64),
                      torch.tensor(s, dtype=torch.float64), regional)
            mg = _margins(m, alpha, s)
            # F ≺ 0 up to round-off relative to the size of F
            size = 1.0 + float(m["Lam"].max()) + 1.0 / s**2
            assert mg["max_eig_F"] < 1e-12 * size, (scale, alpha, s, mg)
            assert mg["max_h_norm"] <= 1.0
            if not regional:
                assert mg["max_h_norm"] == 0.0


def test_shapes_and_contraction_rate():
    nx, nu, nz = 3, 2, 7
    g = torch.Generator().manual_seed(3)
    p = _random_theta(nx, nu, nz, True, 0.5, g)
    alpha = 0.9
    m = gamma(p, nx, nu, nz, torch.tensor(alpha, dtype=torch.float64),
              torch.tensor(2.0, dtype=torch.float64), True)
    assert m["A"].shape == (nx, nx) and m["B"].shape == (nx, nu) and m["B2"].shape == (nx, nz)
    assert m["C2"].shape == (nz, nx) and m["D21"].shape == (nz, nu) and m["H"].shape == (nz, nx)
    # ‖A‖ ≤ α because A = α V[:, :n] with ‖V‖ < 1
    assert torch.linalg.matrix_norm(m["A"], ord=2) < alpha


def test_gradients_flow_to_all_free_parameters_and_scalars():
    nx, nu, nz = 2, 1, 6
    g = torch.Generator().manual_seed(4)
    p = {k: v.requires_grad_() for k, v in _random_theta(nx, nu, nz, True, 0.3, g).items()}
    alpha = torch.tensor(0.95, dtype=torch.float64, requires_grad=True)
    s = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    m = gamma(p, nx, nu, nz, alpha, s, True)
    loss = sum((m[k] ** 2).sum() for k in ("A", "B", "B2", "C2", "D21"))
    loss.backward()
    for k, v in p.items():
        assert v.grad is not None and torch.isfinite(v.grad).all(), k
    assert torch.isfinite(alpha.grad) and alpha.grad != 0
    assert torch.isfinite(s.grad) and s.grad != 0


def test_input_channel_scales_with_one_over_s():
    """B and D21 are proportional to 1/s for fixed θ̂ (the input enters as u/s)."""
    nx, nu, nz = 2, 1, 5
    g = torch.Generator().manual_seed(5)
    p = _random_theta(nx, nu, nz, True, 0.3, g)
    a = torch.tensor(0.9, dtype=torch.float64)
    m1 = gamma(p, nx, nu, nz, a, torch.tensor(1.0, dtype=torch.float64), True)
    m4 = gamma(p, nx, nu, nz, a, torch.tensor(4.0, dtype=torch.float64), True)
    assert torch.allclose(m4["B"], m1["B"] / 4) and torch.allclose(m4["D21"], m1["D21"] / 4)
    for k in ("A", "B2", "C2"):
        assert torch.allclose(m4[k], m1[k])


def test_certificate_margins_detects_violation():
    nx, nu, nz = 2, 1, 3
    g = torch.Generator().manual_seed(6)
    p = _random_theta(nx, nu, nz, True, 0.3, g)
    m = gamma(p, nx, nu, nz, torch.tensor(0.9, dtype=torch.float64),
              torch.tensor(1.0, dtype=torch.float64), True)
    mats = {k: v.detach().numpy().copy() for k, v in m.items()}
    mats["A"] = mats["A"] + 2.0 * np.eye(nx)  # unstable
    mg = certificate_margins(*(mats[k] for k in ("A", "B", "B2", "C2", "D21", "Lam", "H")),
                             alpha=0.9, s=1.0)
    assert mg["max_eig_F"] > 0


def _notebook_gamma(p, nx, nd, nz, alpha, s):
    """The construction of ``notebooks/direct_parametrization-small.ipynb``, cell by cell."""
    def cayley_np(X, Y, Z, eps=1e-6):
        q = Y.shape[0]
        M = X.T @ X + Y - Y.T + Z.T @ Z + eps * np.eye(q)
        IM_inv = np.linalg.inv(np.eye(q) + M)
        return np.vstack([(np.eye(q) - M) @ IM_inv, -2 * Z @ IM_inv])

    p = {k: v.detach().numpy() for k, v in p.items()}
    Lam = np.diag(np.exp(p["d"]))
    R_Lam = np.linalg.cholesky(2 * Lam)
    H_t = p["z"] / np.sqrt(1 + np.sum(p["z"] ** 2, axis=1, keepdims=True))
    N_t = Lam @ H_t
    U = cayley_np(p["X2"], p["Y2"], p["Z2"])
    if U.shape[0] != nz:  # nz < nx + nd (the notebook assumes U tall): Cayley gives Uᵀ
        U = U.T
    Gt = R_Lam @ U
    K, Dbar = alpha * Gt[:, :nx], Gt[:, nx:] / s
    J = np.block([
        [alpha**2 * np.eye(nx), np.zeros((nx, nd)), -K.T],
        [np.zeros((nd, nx)), np.eye(nd) / s**2, -Dbar.T],
        [-K, -Dbar, 2 * Lam],
    ])
    R_J = np.linalg.cholesky(J)
    V = cayley_np(p["X1"], p["Y1"], p["Z1"]).T
    W = V @ R_J.T
    A_t, B_t, B2_t = W[:, :nx], W[:, nx:nx + nd], W[:, nx + nd:]
    D21 = np.linalg.solve(Lam, Dbar)
    C2_t = np.linalg.solve(Lam, K - N_t)
    return {"A": A_t, "B": B_t, "B2": B2_t, "C2": C2_t, "D21": D21, "Lam": np.diag(Lam),
            "H": H_t}


@pytest.mark.parametrize("nx,nu,nz", SHAPES)
def test_gamma_follows_the_notebook_construction(nx, nu, nz):
    g = torch.Generator().manual_seed(7)
    for alpha, s in ((0.5, 0.1), (0.99, 1.0), (0.95, 30.0)):
        p = _random_theta(nx, nu, nz, True, 1.0, g)
        m = gamma(p, nx, nu, nz, torch.tensor(alpha, dtype=torch.float64),
                  torch.tensor(s, dtype=torch.float64), True)
        ref = _notebook_gamma(p, nx, nu, nz, alpha, s)
        for k, v in ref.items():
            np.testing.assert_allclose(m[k].numpy(), v, rtol=1e-9, atol=1e-12, err_msg=k)


@pytest.mark.parametrize("nx,nu,nz", SHAPES)
def test_closed_form_R_J_is_the_cholesky_factor_of_J(nx, nu, nz):
    g = torch.Generator().manual_seed(8)
    p = _random_theta(nx, nu, nz, True, 1.0, g)
    alpha, s = torch.tensor(0.9, dtype=torch.float64), torch.tensor(5.0, dtype=torch.float64)
    lam = torch.exp(p["d"])
    R_Lam = torch.diag(torch.sqrt(2.0 * lam))
    U = contraction(p["X2"], p["Y2"], p["Z2"], nz, nx + nu, eps=1e-6)
    Gt = R_Lam @ U
    K, Dbar = alpha * Gt[:, :nx], Gt[:, nx:] / s
    J = torch.block_diag(alpha**2 * torch.eye(nx, dtype=torch.float64),
                         torch.eye(nu, dtype=torch.float64) / s**2, 2.0 * torch.diag(lam))
    J[nx + nu:, :nx], J[nx + nu:, nx:nx + nu] = -K, -Dbar
    J[:nx, nx + nu:], J[nx:nx + nu, nx + nu:] = -K.T, -Dbar.T
    R_J = cholesky_J(alpha, s, Gt, R_Lam, U, nx, nu).detach()
    assert torch.equal(R_J, torch.tril(R_J)) and bool((torch.diagonal(R_J) > 0).all())
    assert torch.allclose(R_J @ R_J.T, J.detach(), rtol=1e-12, atol=1e-12)
    assert torch.allclose(R_J, torch.linalg.cholesky(J.detach()), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("nx,nu,nz", SHAPES)
@pytest.mark.parametrize("regional", [True, False])
def test_gamma_inverse_is_a_right_inverse(nx, nu, nz, regional):
    """Γ(Γ⁻¹(A, B, B2, C2, D21)) = (A, B, B2, C2, D21) for matrices in the image of Γ."""
    g = torch.Generator().manual_seed(11)
    for scale in (0.1, 1.0):
        for alpha, s in ((0.5, 0.1), (0.99, 1.0), (0.95, 30.0)):
            p = _random_theta(nx, nu, nz, regional, scale, g)
            a, st = (torch.tensor(v, dtype=torch.float64) for v in (alpha, s))
            m = gamma(p, nx, nu, nz, a, st, regional)
            p2 = gamma_inverse(m, m["Lam"], m["H"], alpha, s, regional)
            assert {k: v.shape for k, v in p2.items()} == {k: v.shape for k, v in p.items()}
            m2 = gamma(p2, nx, nu, nz, a, st, regional)
            for k in ("A", "B", "B2", "C2", "D21", "Lam", "H"):
                scale_k = float(m[k].abs().max()) if m[k].numel() else 1.0
                torch.testing.assert_close(m2[k], m[k], rtol=0, atol=1e-10 * max(scale_k, 1e-3))


def test_cayley_inverse_recovers_a_preimage():
    g = torch.Generator().manual_seed(12)
    X, Y, Z = (torch.randn(*sh, generator=g, dtype=torch.float64)
               for sh in ((3, 3), (3, 3), (2, 3)))
    N = cayley(X, Y, Z, eps=1e-6)
    torch.testing.assert_close(cayley(*cayley_inverse(N, eps=1e-6), eps=1e-6), N)


def test_gamma_inverse_rejects_matrices_outside_the_image():
    g = torch.Generator().manual_seed(13)
    a, s = torch.tensor(0.9, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64)
    m = gamma(_random_theta(2, 1, 3, True, 1.0, g), 2, 1, 3, a, s, True)
    H = m["H"].clone()
    H[0] = H[0] / H[0].norm()  # ‖h_1‖ = 1: z would be infinite
    with pytest.raises(ValueError, match="‖h_i‖"):
        gamma_inverse(m, m["Lam"], H, 0.9, 1.0, regional=True)
    with pytest.raises(ValueError, match="H = 0"):
        gamma_inverse(m, m["Lam"], m["H"], 0.9, 1.0, regional=False)
