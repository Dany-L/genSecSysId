"""LSTM baseline (no certificate)."""

from __future__ import annotations

import torch
from torch import nn


class LSTM(nn.Module):
    """LSTM with a linear output layer. Attribute names (``lstm``, ``fc``) match the
    checkpoints of the pre-merge pipeline, so those load unchanged."""

    certified = False
    certificate_kind = "none"

    def __init__(self, nu: int, ny: int, hidden_size: int = 32, num_layers: int = 1):
        super().__init__()
        self.nu, self.ny = nu, ny
        self.lstm = nn.LSTM(nu, hidden_size, num_layers, batch_first=True, dtype=torch.float64)
        self.fc = nn.Linear(hidden_size, ny, dtype=torch.float64)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(u.to(torch.float64))
        return self.fc(h)

    def certificate(self):
        return None
