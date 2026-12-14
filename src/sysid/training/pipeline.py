"""One training run: data, model, initialization, training, evaluation, artifacts."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml

from ..config import Config
from ..data import Normalizer, Split, load_dataset, max_input_norm, save_json
from ..models import ContractingREN, DirectDRN, FreeDRN, LmiDRN, build_model, save_model
from ..models.drn import rollout_mode
from .init import bootstrap, esn_init, identity_init, identity_init_direct
from .postprocess import maximize_certificate
from .trainer import Tracker, check_fast_rollout, flatten, fit, validate

logger = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def initialize(model, cfg: Config, data: Dict[str, Split], normalizer: Normalizer
               ) -> Dict[str, Any]:
    """Apply ``init.method`` to ``model`` in place; returns a summary."""
    method = cfg.init.method
    if isinstance(model, ContractingREN):
        if method == "identity":
            model.init_identity(a=cfg.model.ren.init_a)
        return {"method": method}
    if method == "identity":
        if isinstance(model, DirectDRN):
            return {"method": "identity", **identity_init_direct(
                model, cfg.init.identity, normalizer, cfg.data.sampling_time, cfg.seed)}
        if not isinstance(model, FreeDRN):
            raise ValueError("init.method 'identity' needs a DRN")
        identity_init(model, cfg.init.identity, normalizer, cfg.data.sampling_time)
        info: Dict[str, Any] = {"method": "identity"}
        if isinstance(model, LmiDRN) and cfg.init.identity.bootstrap:
            info.update(bootstrap(model))
        if isinstance(model, LmiDRN) and not model.check_constraints():
            raise RuntimeError("the initial parameters violate the LMIs; the interior-point "
                               "method needs a feasible start (enable init.identity.bootstrap)")
        return info
    if method == "esn":
        if not isinstance(model, (DirectDRN, FreeDRN)):
            raise ValueError("init.method 'esn' needs a DRN")
        start = model
        if isinstance(model, LmiDRN):  # the start of the direct method with the same seed
            with torch.random.fork_rng(devices=[]):
                start = DirectDRN(model.nu, model.ny, model.nx, model.nz,
                                  model.certificate_kind, alpha=float(model.alpha),
                                  s=float(model.s), eps=cfg.model.eps)
            start.fast_rollout = model.fast_rollout
        e = cfg.init.esn
        info = esn_init(start, data["train"].conv, cfg.data.washout, data["validation"].conv,
                        e.restarts, e.ridge, e.scale, cfg.seed)
        if start is not model:
            model.copy_direct(start)
            if not model.check_constraints():
                raise RuntimeError("the certificate of the ESN start fails the LMI check of the "
                                   "interior-point method (too close to the boundary)")
        return {"method": "esn", **info}
    if isinstance(model, (DirectDRN, FreeDRN)) and not isinstance(model, LmiDRN):
        model.sample_free_parameters(scale=0.1)
    return {"method": "random"}


def arm(cfg: Config) -> str:
    """One label per compared model: regional-ip, regional-direct, global-ip, global-direct,
    none, lstm, ssm, ren."""
    if cfg.model.type in ("lstm", "ssm", "ren"):
        return cfg.model.type
    if cfg.model.certificate == "none":
        return "none"
    method = "ip" if cfg.train.method == "interior_point" else "direct"
    return f"{cfg.model.certificate}-{method}"


def run_params(cfg: Config) -> Dict[str, Any]:
    """The config entries that matter for this arm (the full config is ``config.yaml``)."""
    d = cfg.to_dict()
    data = {k: v for k, v in d["data"].items()
            if cfg.data.diverging or not k.startswith("diverging_")}
    m = d["model"]
    if cfg.model.type == "lstm":
        model = {"type": m["type"], "hidden_size": m["hidden_size"], "num_layers": m["num_layers"]}
    elif cfg.model.type == "ssm":
        model = {"type": m["type"], "ssm": m["ssm"]}
    elif cfg.model.type == "ren":
        model = {"type": m["type"], "nx": m["nx"], "ren": m["ren"]}
    else:
        keys = ["type", "certificate", "nx", "nz"]
        if cfg.model.certificate != "none":
            keys += ["alpha", "s"] + (["eps"] if cfg.train.method == "direct" else [])
        model = {k: m[k] for k in keys}
    init = {"method": cfg.init.method}
    if cfg.init.method in ("esn", "identity") and cfg.model.type == "drn":
        init[cfg.init.method] = d["init"][cfg.init.method]
    train = {k: v for k, v in d["train"].items() if k != "interior_point"}
    out = {"data": data, "model": model, "init": init, "train": train, "seed": cfg.seed,
           "evaluation": {k: v for k, v in d["evaluation"].items() if k != "enabled"}}
    if cfg.model.type == "drn" and cfg.model.certificate != "none":
        if cfg.train.method == "interior_point":
            train["interior_point"] = d["train"]["interior_point"]
        else:
            out["regularization"] = d["regularization"]
    return flatten(out)


def run(cfg: Config, tags: Optional[Dict[str, str]] = None, evaluate: bool = True
        ) -> Dict[str, Any]:
    """Train one model per ``cfg``; with ``evaluate`` also run the test evaluation (not with
    ``data.load_test`` false: then test/ is never opened)."""
    from ..evaluation import evaluate_all

    seed_everything(cfg.seed)
    dc = cfg.data
    splits = ("train", "validation", "test") if dc.load_test else ("train", "validation")
    raw = load_dataset(dc.path, dc.inputs, dc.outputs, dc.diverging, splits)
    norm = Normalizer(dc.normalization).fit(raw["train"].conv)
    data = {k: Split(norm.apply(v.conv), norm.apply(v.div)) for k, v in raw.items()}
    nu, ny = len(dc.inputs), len(dc.outputs)
    model = build_model(cfg, nu, ny, max_input_norm(data["train"].conv))

    stamp = time.strftime("%Y%m%d-%H%M%S")
    # the C-REN is contracting, i.e. globally stable for every parameter value
    certificate = {"drn": cfg.model.certificate, "ren": "global"}.get(cfg.model.type, "none")
    name = cfg.mlflow.run_name or f"{cfg.model.type}-{certificate}-{cfg.train.method}-{stamp}"
    tags = {"arm": arm(cfg), "model.type": cfg.model.type, "model.certificate": certificate,
            "train.method": cfg.train.method, **(tags or {})}
    tracker = Tracker(cfg, tags)
    out_dir = Path(cfg.output_dir).expanduser() / (tracker.run_id or name)
    out_dir.mkdir(parents=True, exist_ok=True)
    status = "FAILED"
    try:
        tracker.params(run_params(cfg))
        tracker.params({"model.trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad)})
        # train.fast_rollout: the start (ESN states), the initial validation and the training
        # use the compiled rollout; everything after fit (MaxS, saving, evaluation) the reference.
        with rollout_mode(model, check_fast_rollout(cfg)):
            init_info = initialize(model, cfg, data, norm)  # on the CPU (SDPs, ridge readout)
            model.to(cfg.device)
            init_eval = validate(model, data["validation"], dc.washout, cfg.device, dc.outputs)
            tracker.metrics({f"val/{k}": v for k, v in init_eval.items()}, step=0)
            logger.info("initial validation: %s", init_eval)

            result = fit(model, cfg, data["train"], data["validation"], tracker)
        final = dict(result["fit"])
        if cfg.train.post_maxs:
            final.update(maximize_certificate(model))  # post-processing (regional certificates)
        else:
            logger.info("train.post_maxs is false: no post-training MaxS, the trained "
                        "certificate is kept")
        tracker.metrics(final)

        model.cpu()
        save_model(out_dir / "model.pt", model, cfg, norm, nu, ny)
        (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
        save_json({"init": init_info, "final": final, "history": result["history"]},
                  out_dir / "results.json")
        tracker.artifacts(out_dir)

        evaluate = evaluate and cfg.evaluation.enabled
        if evaluate and not dc.load_test:
            logger.info("data.load_test is false: no test evaluation")
            evaluate = False
        metrics = evaluate_all(model, norm, cfg, out_dir, tracker) if evaluate else {}
        status = "FINISHED"
    finally:
        tracker.end(status)
    return {"metrics": metrics, "final": final, "init": init_info, "out_dir": str(out_dir),
            "model": model, "normalizer": norm, "run_id": tracker.run_id, **result}
