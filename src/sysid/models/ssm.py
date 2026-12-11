"""Deep diagonal state-space model (S4D) baseline, no certificate: ``model(u) -> y`` from a
zero state, float64, like :class:`sysid.models.LSTM`.

* A. Gu, K. Goel, C. Ré, "Efficiently Modeling Long Sequences with Structured State Spaces",
  ICLR 2022 (S4).
* A. Gu, A. Gupta, K. Goel, C. Ré, "On the Parameterization and Initialization of Diagonal
  State Space Models", NeurIPS 2022 (S4D).

The standalone S4D block of the S4 repository::

    encoder  Linear(nu -> H)
    L x      z = [LayerNorm](x) -> S4D(z) -> GELU -> Linear(H -> 2H) -> GLU
             x = x + z                      [-> LayerNorm (post-norm)]
    decoder  Linear(H -> ny)

S4D layer, per channel with N/2 complex modes (conjugate pairs: a real state of size N),
zero-order hold, B = 1 folded into C::

    A = -exp(A_re) + i A_im  (a_real="exp": Re(A) < 0, stable; "free": any sign)
    A_bar = exp(dt A),  B_bar = (A_bar - 1) / A
    x_k = A_bar x_{k-1} + B_bar u_k,   y_k = 2 Re(C x_k) + D u_k

computed as the causal convolution y = K * u + D u, K_l = 2 Re(C B_bar A_bar^l), via FFT.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

DT = torch.float64


class S4DKernel(nn.Module):
    """Convolution kernel of ``h`` independent diagonal SSMs with ``n / 2`` complex modes."""

    def __init__(self, h: int, n: int, dt_min: float = 1e-3, dt_max: float = 1e-1,
                 a_real: str = "exp", chunk: int = 2048):
        super().__init__()
        self.a_real, self.chunk, m = a_real, chunk, n // 2
        self.log_dt = nn.Parameter(
            torch.rand(h, dtype=DT) * math.log(dt_max / dt_min) + math.log(dt_min))
        # S4D-Lin initialization A = -1/2 + i pi n; C complex with variance 1/2 per part
        self.A_re = nn.Parameter(torch.full((h, m), math.log(0.5) if a_real == "exp" else -0.5,
                                            dtype=DT))
        self.A_im = nn.Parameter(math.pi * torch.arange(m, dtype=DT).repeat(h, 1))
        self.C_re = nn.Parameter(torch.randn(h, m, dtype=DT) * math.sqrt(0.5))
        self.C_im = nn.Parameter(torch.randn(h, m, dtype=DT) * math.sqrt(0.5))

    def discrete(self):
        """``(dt A, B_bar, C)``, complex, each (h, m); A_bar = exp(dt A)."""
        A = torch.complex(-torch.exp(self.A_re) if self.a_real == "exp" else self.A_re, self.A_im)
        dtA = A * torch.exp(self.log_dt).unsqueeze(-1)
        return dtA, (torch.exp(dtA) - 1.0) / A, torch.complex(self.C_re, self.C_im)

    def forward(self, length: int) -> torch.Tensor:
        """Kernel K (h, length), real; in chunks to cap the (h, m, chunk) temporary.

        A product and a sum, not einsum: the batched complex matmul on the CPU (torch 2.7, MKL
        2025, several threads) returns wrong values."""
        dtA, B_bar, C = self.discrete()
        CB = (C * B_bar).unsqueeze(-1)
        parts = []
        for start in range(0, length, self.chunk):
            steps = torch.arange(start, min(start + self.chunk, length), device=dtA.device,
                                 dtype=DT)
            parts.append(2.0 * (CB * torch.exp(dtA.unsqueeze(-1) * steps)).real.sum(1))
        return torch.cat(parts, dim=-1)


class S4DLayer(nn.Module):
    """y = K * u + D u, per channel, via FFT. Input and output (batch, h, length)."""

    def __init__(self, h: int, n: int, **kernel_kwargs):
        super().__init__()
        self.kernel = S4DKernel(h, n, **kernel_kwargs)
        self.D = nn.Parameter(torch.randn(h, dtype=DT))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        length = u.shape[-1]
        # FFT length: the next power of two >= 2 length (a linear convolution, no wrap-around).
        # Exactly 2 length can have a large prime factor (108 477 samples, F16 benchmark), for
        # which cuFFT needs GBs of workspace.
        n_fft = 1 << (2 * length - 1).bit_length()
        k = self.kernel(length)
        y = torch.fft.irfft(torch.fft.rfft(u, n=n_fft) * torch.fft.rfft(k, n=n_fft), n=n_fft)
        return y[..., :length] + u * self.D.unsqueeze(-1)


class S4D(nn.Module):
    """Deep diagonal SSM: ``model(u) -> y`` with u (batch, T, nu), y (batch, T, ny)."""

    certified = False
    certificate_kind = "none"

    def __init__(self, nu: int, ny: int, width: int = 64, state_size: int = 64,
                 num_layers: int = 4, dt_min: float = 1e-3, dt_max: float = 1e-1,
                 a_real: str = "exp", norm: str = "none", dropout: float = 0.0):
        super().__init__()
        self.nu, self.ny, self.norm = nu, ny, norm
        h = width
        self.encoder = nn.Linear(nu, h, dtype=DT)
        self.layers = nn.ModuleList(
            S4DLayer(h, state_size, dt_min=dt_min, dt_max=dt_max, a_real=a_real)
            for _ in range(num_layers))
        self.mix = nn.ModuleList(nn.Linear(h, 2 * h, dtype=DT) for _ in range(num_layers))
        self.norms = nn.ModuleList(
            nn.LayerNorm(h, dtype=DT) if norm != "none" else nn.Identity()
            for _ in range(num_layers))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(h, ny, dtype=DT)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        x = self.encoder(u.to(DT))                            # (B, T, H)
        for ssm, mix, ln in zip(self.layers, self.mix, self.norms):
            z = ln(x) if self.norm == "prenorm" else x
            z = ssm(z.transpose(1, 2)).transpose(1, 2)
            z = F.glu(mix(self.drop(F.gelu(z))), dim=-1)
            x = x + self.drop(z)
            if self.norm == "postnorm":
                x = ln(x)
        return self.fc(x)

    def certificate(self):
        return None

    def spectral_radii(self) -> torch.Tensor:
        """max |A_bar| = max exp(Re(dt A)) per layer (< 1 with a_real="exp")."""
        return torch.stack([torch.exp(layer.kernel.discrete()[0].real).max()
                            for layer in self.layers])
