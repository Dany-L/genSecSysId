"""Evaluate a trained model on a test folder and log everything to the MLflow run.

Logged metrics (``<cat>`` is ``id`` or ``ood``):

* ``<cat>/{conv,div,overall}/{rmse,nrmse}`` -- accuracy in physical units (converging after
  the washout, diverging from x0 = 0), pooled over the outputs; NRMSE divides by the mean std
  of the training outputs; ∞ if a prediction is not finite where the measurement is;
* ``<cat>/{conv,div,overall}/{rmse,nrmse}_<output>`` -- the same per output (several outputs
  only); this NRMSE divides by the training std of that output;
* ``<cat>/{conv,div}/{n_traj,n_diverged,n_converged}`` and ``<cat>/stability_agreement``
  -- the escape test of :mod:`sysid.evaluation.stability` (n_diverged: escaped), graded by
  the return margins ``<cat>/conv/mu_return_min`` (≥ 1: all returned) and
  ``<cat>/div/mu_return_max`` (< 1: all escaped);
* ``<cat>/{conv,div}/n_certified``, ``<cat>/conv/{mu_u_min,mu_y_min}``,
  ``<cat>/div/mu_u_max`` -- input and output margins (0 without a certificate, ∞ for a
  global one); regional certificate also ``<cat>/{conv,div}/n_inadmissible`` and
  ``<cat>/conv/{input_coverage,output_coverage}``;
* ``certificate/{s,alpha,sigma_u,y_bar,sigma_over_umax,ybar_over_ymax}`` (``id`` only);
* ``rv/{input,cert_input,cert_state}/{critical_factor,stable_up_to}`` (``id`` only).

Figures under ``evaluation/<cat>/`` (png, and tex when tikzplotlib works):

* ``test_trajectories/``: ``predictions_{conv,div}`` (test trajectory 0 and four random
  others, measured vs predicted outputs, one axis each, and the input), ``zoom_{conv,div}``
  (short windows at the beginning, middle and end after the washout of the first of them,
  ``evaluation.plot_horizon`` steps, one axis per output), ``phase_plane_{conv,div}`` (every
  test trajectory, then zero input), ``outputs_zero_input_tail``;
* ``initial_states/phase_plane`` (``id``): random initial states, zero input;
* ``violation/sweeps`` (``id``): diverged fraction over the violation factor.

``evaluation.json`` holds the metrics and the diverged fraction per factor of every sweep.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch

from ..data import Normalizer, Split, load_split, pad, save_json
from .metrics import compute_metrics
from .plots import (_output_names, predictions_figure, save_figure, state_trajectories_figure,
                    sweep_figure, time_series_figure, windows_figure)
from .stability import (divergence_counts, sweep_metrics, sweep_table, violation_sweeps,
                        with_zero_tail)

logger = logging.getLogger(__name__)
METRICS = ("rmse", "nrmse")


def category_of(path) -> str:
    """``ood`` if a path component is exactly ``ood``, else ``id``."""
    return "ood" if any(p.lower() == "ood" for p in Path(path).expanduser().parts) else "id"


def ood_sibling(path) -> Optional[Path]:
    """``.../id`` -> ``.../ood`` if that folder exists."""
    parts = list(Path(path).expanduser().resolve().parts)
    for i, part in enumerate(parts):
        if part.lower() == "id":
            cand = Path(*parts[:i], "ood", *parts[i + 1:])
            return cand if cand.is_dir() else None
    return None


def predict(model, traj, normalizer: Normalizer) -> np.ndarray:
    """Physical-unit predictions for raw trajectories, NaN-padded to the longest one."""
    u, _ = pad(normalizer.apply(traj))
    with torch.no_grad():
        model.eval()
        y_hat = model(u).cpu().numpy()
    return normalizer.y_inverse(y_hat)


def accuracy(model, raw: Split, normalizer: Normalizer, washout: int,
             output_names: Optional[Sequence[str]] = None) -> Dict[str, float]:
    """Errors in physical units, pooled over the outputs (NRMSE: divided by the mean training
    output std) and, with several outputs, per output (``rmse_<name>``, ``nrmse_<name>``: divided
    by the training std of that output). ``output_names`` default to y1, y2, ..."""
    std = np.asarray(normalizer.y_train_std if normalizer.y_train_std is not None
                     else normalizer.y_std, dtype=float).reshape(-1)
    scale = float(np.mean(std))
    out = {}
    _, y = pad(raw.conv)
    y_hat = predict(model, raw.conv, normalizer)
    ny = y.shape[-1]
    pairs = {"conv": (y_hat[:, washout:].reshape(-1, ny), y.numpy()[:, washout:].reshape(-1, ny))}
    if len(raw.div):
        _, yd = pad(raw.div)
        pairs["div"] = (predict(model, raw.div, normalizer).reshape(-1, ny),
                        yd.numpy().reshape(-1, ny))
        pairs["overall"] = tuple(np.concatenate([pairs["conv"][i], pairs["div"][i]])
                                 for i in range(2))
    names, std = _output_names(ny, output_names), np.broadcast_to(std, (ny,))
    for kind, (yh, yt) in pairs.items():
        m = compute_metrics(yh, yt, output_scale=scale)
        out.update({f"{kind}/{k}": m[k] for k in METRICS})
        if ny > 1:
            for j, name in enumerate(names):
                mj = compute_metrics(yh[:, j], yt[:, j], output_scale=float(std[j]))
                out.update({f"{kind}/{k}_{name}": mj[k] for k in METRICS})
    return out


def certificate_summary(model, normalizer: Normalizer, test: Split) -> Dict[str, float]:
    """Size of a regional certificate, absolute and relative to the converging test data
    (normalized max ‖u_k‖ for s and σ_U, physical max ‖y_k‖ for ȳ)."""
    cert = model.certificate() if hasattr(model, "certificate") else None
    if cert is None or not cert.regional:
        return {}
    C = model.matrices()["C"].detach().cpu().numpy()
    y_bar = cert.output_half_width(C, normalizer.y_std)
    u_max = max(float(np.linalg.norm(u, axis=1).max()) for u in test.conv.u)
    y_max = max(float(np.nanmax(np.linalg.norm(normalizer.y_inverse(y), axis=1)))
                for y in test.conv.y)
    return {"certificate/s": cert.s, "certificate/alpha": cert.alpha,
            "certificate/sigma_u": cert.sigma_u, "certificate/y_bar": y_bar,
            "certificate/sigma_over_umax": cert.sigma_u / u_max,
            "certificate/ybar_over_ymax": y_bar / y_max}


def plotted_indices(n_traj: int, rng: np.random.Generator, k: int = 5) -> list:
    """Trajectory 0 plus ``k - 1`` others drawn at random, sorted. The first one is always
    shown so that the same trajectory can be compared across models."""
    if n_traj == 0:
        return []
    rest = rng.choice(np.arange(1, n_traj), size=min(k, n_traj) - 1, replace=False)
    return [0] + sorted(int(i) for i in rest)


def test_trajectory_figures(model, normalizer: Normalizer, raw: Split, test: Split, cfg,
                            y_bar: Optional[float], folder: Path, at_rest: bool) -> None:
    """``predictions_{conv,div}``: test trajectory 0 and four random others, measured vs
    predicted outputs (one axis each) and the input. ``zoom_{conv,div}``: the first two of them
    on short windows (``evaluation.plot_horizon`` steps at the beginning, middle and end after
    the washout), one axis
    per output. ``phase_plane_{conv,div}``: every test trajectory, driven
    by its input and then held at zero input for ``evaluation.padding`` steps (as in the
    divergence count). ``outputs_zero_input_tail``: the outputs of five of each over that
    tail, with ±ȳ."""
    ec, washout = cfg.evaluation, cfg.data.washout
    rng = np.random.default_rng(cfg.seed)
    y_rest = np.asarray(normalizer.y_mean, dtype=float).reshape(-1)
    names = list(cfg.data.outputs)
    for kind, traj in (("conv", raw.conv), ("div", raw.div)):
        if not len(traj):
            continue
        idx = plotted_indices(len(traj), rng)
        y_hat = predict(model, traj, normalizer)
        wash = washout if kind == "conv" else 0
        fig = predictions_figure(traj.u, traj.y, list(y_hat), idx, washout=wash, y_bar=y_bar,
                                 y_rest=y_rest, title=f"{kind} test trajectories",
                                 output_names=names)
        save_figure(fig, folder / f"predictions_{kind}")
        fig = windows_figure(traj.y, [("predicted", list(y_hat))], idx[:2],
                             horizon=ec.plot_horizon, washout=wash, output_names=names,
                             title=f"{kind} test trajectories, {ec.plot_horizon}-step windows")
        save_figure(fig, folder / f"zoom_{kind}", tex=False)
    if not at_rest:
        return
    for kind, traj in (("conv", test.conv), ("div", test.div)):
        if not len(traj):
            continue
        fig = state_trajectories_figure(
            model, with_zero_tail(traj.u, ec.padding), eps=ec.eps,
            title=f"{kind} test inputs + {ec.padding} zero-input steps")
        if fig is not None:
            save_figure(fig, folder / f"phase_plane_{kind}")
    save_figure(time_series_figure(model, normalizer, test.conv, test.div, padding=ec.padding,
                                   y_bar=y_bar, title="test inputs (first 200 steps), then zero"),
                folder / "outputs_zero_input_tail")


def initial_states_figure(model, test: Split, cfg, folder: Path) -> None:
    """Random initial states, zero input: ``evaluation.n_verification`` x0 drawn uniformly
    from a box twice the state range of the converging test rollouts."""
    from .stability import rollout

    ec, nx = cfg.evaluation, getattr(model, "nx", None)
    if nx not in (1, 2):
        return
    _, x = rollout(model, with_zero_tail(test.conv.u, 0))
    xs = x.cpu().numpy()
    half = 2.0 * np.nanmax(np.abs(np.where(np.isfinite(xs), xs, np.nan)), axis=(0, 1))
    half = np.where(np.isfinite(half) & (half > 0), half, 1.0)
    rng = np.random.default_rng(cfg.seed + 1)
    x0 = rng.uniform(-half, half, size=(ec.n_verification, nx))
    u = torch.zeros(ec.n_verification, ec.padding, model.nu, dtype=torch.float64)
    fig = state_trajectories_figure(model, u, torch.as_tensor(x0), eps=ec.eps, lim=1.1 * half,
                                    title=f"random x0, zero input for {ec.padding} steps")
    save_figure(fig, folder / "phase_plane")


def evaluate_model(model, normalizer: Normalizer, cfg, data_path, out_dir, tracker=None,
                   sweeps: bool = True) -> Dict[str, float]:
    """Evaluate on ``<data_path>/test`` (+ ``test_div``) and log under ``id/`` or ``ood/``."""
    ec, dc = cfg.evaluation, cfg.data
    model.cpu()
    cat = category_of(data_path)
    eval_dir = Path(out_dir) / "evaluation" / cat
    eval_dir.mkdir(parents=True, exist_ok=True)
    raw = load_split(data_path, "test", dc.inputs, dc.outputs, diverging=None)
    test = Split(normalizer.apply(raw.conv), normalizer.apply(raw.div))

    metrics = {f"{cat}/{k}": v
               for k, v in accuracy(model, raw, normalizer, dc.washout, dc.outputs).items()}
    # zero input / zero state are rest only if the normalization keeps the origin
    at_rest = normalizer.method != "standard"
    if not at_rest:
        logger.warning("normalization 'standard' shifts the origin: skipping the divergence "
                       "counts, the violation sweeps and the certificate ratios")
    else:
        metrics.update({f"{cat}/{k}": v for k, v in divergence_counts(
            model, test, ec.padding, ec.eps, ec.tail_window).items()})
    cert = certificate_summary(model, normalizer, test) if at_rest else {}
    if cat == "id":
        metrics.update(cert)

    summary: Dict[str, object] = {"metrics": metrics}
    if sweeps and at_rest:
        sw = violation_sweeps(model, test.conv, ec.factors, ec.n_verification,
                              padding=ec.padding, eps=ec.eps, seed=cfg.seed,
                              window=ec.tail_window)
        metrics.update(sweep_metrics(sw))
        summary["sweeps"] = sweep_table(sw)
        save_figure(sweep_figure(sw), eval_dir / "violation" / "sweeps")
        if hasattr(model, "simulate"):
            initial_states_figure(model, test, cfg, eval_dir / "initial_states")

    test_trajectory_figures(model, normalizer, raw, test, cfg, cert.get("certificate/y_bar"),
                            eval_dir / "test_trajectories", at_rest)
    save_json(summary, eval_dir / "evaluation.json")
    for k in sorted(metrics):
        logger.info("%-45s %.6g", k, metrics[k])
    if tracker is not None:
        tracker.metrics(metrics)
        tracker.artifacts(eval_dir, f"evaluation/{cat}")
    return metrics


def evaluate_all(model, normalizer: Normalizer, cfg, out_dir, tracker=None,
                 data_path=None) -> Dict[str, float]:
    """In-distribution test set (with sweeps) and the ``ood`` sibling folder if it exists."""
    path = Path(os.path.expanduser(data_path or cfg.data.path))
    metrics = evaluate_model(model, normalizer, cfg, path, out_dir, tracker, sweeps=True)
    ood = ood_sibling(path)
    if ood is not None and category_of(path) == "id":
        metrics.update(evaluate_model(model, normalizer, cfg, ood, out_dir, tracker,
                                      sweeps=False))
    return metrics
