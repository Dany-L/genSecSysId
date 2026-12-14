"""Build a model from the config, and save / load trained models."""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from ..config import Config, config_from_dict
from ..data import Normalizer
from .drn import DirectDRN, FreeDRN
from .lmi import LmiDRN
from .lstm import LSTM
from .ren import ContractingREN
from .ssm import S4D

logger = logging.getLogger(__name__)


def build_model(cfg: Config, nu: int, ny: int, max_input: float) -> torch.nn.Module:
    """``max_input`` (max ‖u_k‖ over the normalized training inputs) resolves
    ``model.s.init: max_input``."""
    m = cfg.model
    if m.type == "lstm":
        return LSTM(nu, ny, m.hidden_size, m.num_layers)
    if m.type == "ren":  # initialized by sysid.training.pipeline.initialize
        r = m.ren
        return ContractingREN(nu, ny, m.nx, r.nv, activation=r.activation, eps=r.eps,
                              alpha_bar=r.alpha_bar, init="random", init_a=r.init_a)
    if m.type == "ssm":
        q = m.ssm
        return S4D(nu, ny, width=q.width, state_size=q.state_size, num_layers=q.num_layers,
                   dt_min=q.dt_min, dt_max=q.dt_max, a_real=q.a_real, norm=q.norm,
                   dropout=q.dropout)
    s0 = m.s.init
    if s0 == "max_input":
        s0 = max_input
    elif isinstance(s0, str):
        raise ValueError(f"model.s.init must be a number or 'max_input', got {s0!r}")
    alpha0 = float(m.alpha.init)
    if m.certificate == "none":
        return FreeDRN(nu, ny, m.nx, m.nz, alpha=alpha0, s=float(s0), eps=m.eps)
    if cfg.train.method == "interior_point":
        return LmiDRN(nu, ny, m.nx, m.nz, m.certificate, alpha=alpha0, s=float(s0),
                      train_alpha=m.alpha.trainable, train_s=m.s.trainable)
    rc = cfg.regularization
    if m.certificate == "global" and m.s.trainable and (rc.input.weight or rc.output.weight):
        logger.warning(
            "certificate 'global' with size regularization: with H = 0 the state can be "
            "rescaled without changing the input-output map, so s and C grow along that "
            "gauge without bound. Consider regularization weights 0 for the global arm.")
    return DirectDRN(nu, ny, m.nx, m.nz, m.certificate, alpha=alpha0, s=float(s0),
                     train_alpha=m.alpha.trainable, train_s=m.s.trainable, eps=m.eps)


def save_model(path, model, cfg: Config, normalizer: Normalizer, nu: int, ny: int,
               **extra) -> None:
    torch.save({"config": cfg.to_dict(), "nu": nu, "ny": ny, "state_dict": model.state_dict(),
                "normalizer": normalizer.state_dict(), **extra}, Path(path))


def load_model(path):
    """Rebuild a model saved by :func:`save_model`; returns (model, normalizer, config)."""
    ckpt = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=False)
    cfg = config_from_dict(ckpt["config"])
    model = build_model(cfg, ckpt["nu"], ckpt["ny"], max_input=1.0)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, Normalizer.from_state_dict(ckpt["normalizer"]), cfg
