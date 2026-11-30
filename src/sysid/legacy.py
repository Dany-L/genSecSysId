"""Load runs trained before the merge of ``regstab`` into ``sysid``, for evaluation.

Those runs stored ``outputs/config.yaml`` (old config layout), ``models/best_model.pt``
(``SimpleLure`` or LSTM state dict) and ``models/normalizer.json``. This module maps them
onto the current classes:

* ``crnn`` with the barrier and ``learn_L: true``  -> :class:`LmiDRN` (regional)
* ``crnn`` with the barrier and ``learn_L: false`` -> :class:`LmiDRN` (global)
* ``crnn`` without the barrier                    -> :class:`FreeDRN`
* ``lstm``                                         -> :class:`LSTM`

Only what evaluation needs is converted; the old training options have no counterpart.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import yaml

from .config import Config, config_from_dict
from .data import Normalizer
from .models import FreeDRN, LmiDRN, LSTM

logger = logging.getLogger(__name__)

_DROPPED = ("D", "D12", "D22", "delta", "max_norm_x0_buffer", "u_max", "dual_penalty")
_CERTIFICATE = ("P", "L", "la", "s", "tau")


class _SafeLoaderWithTuple(yaml.SafeLoader):
    """SafeLoader plus ``!!python/tuple`` (older run configs carry one for Adam's betas)."""


_SafeLoaderWithTuple.add_constructor(
    "tag:yaml.org,2002:python/tuple", lambda loader, node: loader.construct_sequence(node))


def read_legacy_yaml(path) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.load(f, Loader=_SafeLoaderWithTuple)


def is_legacy_config(d: Dict[str, Any]) -> bool:
    return "training" in d or "optimizer" in d


def config_from_legacy(old: Dict[str, Any]) -> Config:
    d, m, t = old.get("data", {}), old.get("model", {}), old.get("training", {})
    o, ml = old.get("optimizer", {}), old.get("mlflow", {})
    cp = m.get("custom_params") or {}
    mtype = m.get("type") or m.get("model_type")
    width = m.get("nw") or m.get("hidden_size")
    if mtype == "crnn":
        if m.get("activation", "dzn") != "dzn":
            raise ValueError(f"legacy activation {m.get('activation')!r} is not supported")
        if t.get("use_custom_regularization"):
            cert = "regional" if cp.get("learn_L", True) else "global"
        else:
            cert = "none"
        model = {"type": "drn", "certificate": cert, "nx": m["nx"], "nz": width,
                 "alpha": {"init": float(cp.get("alpha_0", 0.9999)),
                           "trainable": not cp.get("freeze_alpha", False)},
                 "s": {"init": 1.0, "trainable": True}}
        method = "interior_point" if cert != "none" else "direct"
        init = {"method": "identity"}
    elif mtype == "lstm":
        model = {"type": "lstm", "hidden_size": width, "num_layers": m.get("num_layers", 1)}
        method, init = "direct", {"method": "random"}
    else:
        raise ValueError(f"legacy model type {mtype!r} is not supported")
    norm = d.get("normalization_method", "scale_only") if d.get("normalize", True) else "none"
    new = {
        "data": {"path": d["train_path"], "inputs": list(d.get("input_col") or ["d"]),
                 "outputs": list(d.get("output_col") or ["e"]), "normalization": norm,
                 "sampling_time": d.get("sampling_time", 0.05),
                 "sequence_length": d.get("train_sequence_length"),
                 "stride": d.get("sequence_stride"), "batch_size": d.get("batch_size", 32),
                 "washout": t.get("warmup_steps", 0),
                 "diverging": bool(d.get("use_diverging_trajectories", False)),
                 "diverging_batch_size": d.get("diverging_batch_size", 1),
                 "diverging_loss": "mse", "diverging_steps": "separate"},
        "model": model,
        "init": init,
        "train": {"method": method, "epochs": t.get("max_epochs", 1000),
                  "lr": o.get("learning_rate", 1e-3), "monitor": "conv"},
        "mlflow": {"tracking_uri": ml.get("tracking_uri"),
                   "experiment": ml.get("experiment_name", "sysid"),
                   "run_name": ml.get("run_name")},
        "seed": old.get("seed") or 0,
        "output_dir": "~/genSecSysId-Data/outputs",
    }
    return config_from_dict(new)


def model_from_legacy(cfg: Config, state_dict: Dict[str, torch.Tensor], nu: int, ny: int):
    m = cfg.model
    if m.type == "lstm":
        model = LSTM(nu, ny, m.hidden_size, m.num_layers)
        model.load_state_dict(state_dict)
        return model.eval()
    sd = {k: v for k, v in state_dict.items() if not k.startswith("lure.")}
    for k in ("D", "D12", "D22"):
        if k in sd and float(sd[k].abs().max()) != 0.0:
            raise ValueError(f"legacy checkpoint has a nonzero {k}; the DRN has y = Cx only")
    sd = {k: v.to(torch.float64) for k, v in sd.items() if k not in _DROPPED}
    if m.certificate == "none":
        model = FreeDRN(nu, ny, m.nx, m.nz)
        sd = {k: v for k, v in sd.items() if k not in _CERTIFICATE}
    else:
        model = LmiDRN(nu, ny, m.nx, m.nz, m.certificate, alpha=float(m.alpha.init))
    model.load_state_dict(sd)
    return model.eval()


def load_legacy_run(folder) -> Tuple[Any, Normalizer, Config]:
    """``folder`` holds ``config.yaml``, ``best_model.pt`` and ``normalizer.json`` (as
    downloaded from the ``outputs/`` and ``models/`` artifacts)."""
    folder = Path(folder)
    cfg = config_from_legacy(read_legacy_yaml(folder / "config.yaml"))
    norm = Normalizer.from_legacy_json(folder / "normalizer.json")
    ckpt = torch.load(folder / "best_model.pt", map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    model = model_from_legacy(cfg, sd, len(cfg.data.inputs), len(cfg.data.outputs))
    return model, norm, cfg
