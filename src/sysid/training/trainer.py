"""Training loop and run pipeline, shared by every model arm.

One epoch: shuffled minibatches of converging windows (loss after the washout), optionally
with diverging trajectories (``data.diverging_steps``: added to every converging step, or as
separate steps after the converging pass). The loss gets

* the size penalties of the certificate (``regularization``, direct parametrization), or
* the log-det barrier and the repair / rollback / MaxS machinery of the interior-point
  method (:class:`~sysid.training.interior_point.InteriorPoint`) for :class:`LmiDRN`.

After every epoch the validation set decides the learning-rate schedule and the best
checkpoint (``train.monitor``), which is restored at the end. With MLflow on,
:mod:`sysid.training.progress` logs figures of the validation predictions during training.

Optional, all off by default: ``train.max_time_sec`` and ``train.stop_file`` end training
early (after an epoch, keeping the best checkpoint); ``train.recover_linalg`` rolls a failed
step back instead of aborting the run (direct method); ``train.redo_dormant_frac`` re-draws
dead-zone channels that never leave the dead band (:mod:`sysid.training.redo`, direct method).
"""

from __future__ import annotations

import copy
import logging
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence

import torch

from ..config import Config
from ..data import DIVERGING_LOSSES, Split, masked_mse, pad, relative_mse, windows
from ..models import DirectDRN, LmiDRN
from ..models.drn import rollout_mode
from .interior_point import InteriorPoint
from .measures import input_size, output_size, penalty
from .progress import Progress
from .redo import redraw_dormant

logger = logging.getLogger(__name__)
Tensor = torch.Tensor

# train.recover_linalg: give up after this many failures in a row (a persistent bug, not an
# ill-conditioned step, would otherwise loop forever).
RECOVER_MAX_CONSECUTIVE = 30
_LINALG_WORDS = ("cholesky", "singular", "positive-definite", "positive definite",
                 "invertible", "linalg")


def recoverable(exc: BaseException) -> bool:
    """A numerical failure that train.recover_linalg rolls back (not a programming error)."""
    if isinstance(exc, (getattr(torch.linalg, "LinAlgError", FloatingPointError),
                        FloatingPointError)):
        return True
    return isinstance(exc, (RuntimeError, ValueError)) and any(
        w in str(exc).lower() for w in _LINALG_WORDS)


# --------------------------------------------------------------------------- objective


def size_penalty(model, cfg: Config) -> Tensor:
    """ν₁ pen(size_U) + ν₂ pen(size_Y) (direct parametrization; zero otherwise)."""
    rc = cfg.regularization
    if not isinstance(model, DirectDRN):
        return torch.zeros((), dtype=torch.float64)
    reg = model.C.new_zeros(())
    if rc.input.weight:
        reg = reg + rc.input.weight * penalty(input_size(rc.input.measure, model.s, model.alpha,
                                                         model.nx), rc.form)
    if rc.output.weight:
        reg = reg + rc.output.weight * penalty(output_size(rc.output.measure, model.C), rc.form)
    return reg


@torch.no_grad()
def validate(model, split: Split, washout: int, device: str = "cpu",
             output_names: Optional[Sequence[str]] = None,
             predictions: Optional[list] = None) -> Dict[str, float]:
    """Normalized-unit errors on full trajectories: converging (after the washout) and
    diverging (from x0 = 0, no washout). With several ``output_names``, also ``loss_<name>``
    per output (converging). A ``predictions`` list receives the converging predictions."""
    model.eval()
    u, y = pad(split.conv, device=device)
    y_full = model(u)
    if predictions is not None:
        predictions.append(y_full)
    y_hat, y = y_full[:, washout:], y[:, washout:]
    out = {"loss": float(masked_mse(y_hat, y))}
    if output_names is not None and len(output_names) > 1:
        out.update({f"loss_{n}": float(masked_mse(y_hat[..., j], y[..., j]))
                    for j, n in enumerate(output_names)})
    if len(split.div):
        ud, yd = pad(split.div, device=device)
        yd_hat = model(ud)
        out["loss_div"] = float(masked_mse(yd_hat, yd))
        out["loss_div_rel"] = float(relative_mse(yd_hat, yd))
    return out


# --------------------------------------------------------------------------- tracking


class Tracker:
    """Thin MLflow wrapper that is a no-op when disabled."""

    def __init__(self, cfg: Config, tags: Optional[Dict[str, str]] = None,
                 run_id: Optional[str] = None):
        self.enabled = cfg.mlflow.enabled
        self.run_id = run_id
        if not self.enabled:
            return
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        import mlflow

        self.mlflow = mlflow
        if cfg.mlflow.tracking_uri:
            mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
        if run_id is None:
            mlflow.set_experiment(cfg.mlflow.experiment)
            run = mlflow.start_run(run_name=cfg.mlflow.run_name)
        else:
            run = mlflow.start_run(run_id=run_id)
        self.run_id = run.info.run_id
        if tags:
            mlflow.set_tags({k: str(v) for k, v in tags.items()})

    def params(self, d: Dict[str, Any]):
        if self.enabled:
            self.mlflow.log_params({k: str(v)[:500] for k, v in d.items()})

    def metrics(self, d: Dict[str, float], step: Optional[int] = None):
        if self.enabled:
            finite = {k: float(v) for k, v in d.items()
                      if v is not None and math.isfinite(float(v))}
            self.mlflow.log_metrics(finite, step=step)

    def artifacts(self, folder: Path, path: Optional[str] = None):
        if self.enabled:
            self.mlflow.log_artifacts(str(folder), path)

    def figure(self, fig, artifact_file: str):
        """Log a matplotlib figure as ``artifact_file`` (png) and close it."""
        import matplotlib.pyplot as plt

        try:
            if self.enabled:
                self.mlflow.log_figure(fig, artifact_file)
        finally:
            plt.close(fig)

    def end(self, status: str = "FINISHED"):
        if self.enabled:
            self.mlflow.end_run(status=status)


def flatten(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


# --------------------------------------------------------------------------- training


def check_fast_rollout(cfg: Config) -> bool:
    """Whether ``train.fast_rollout`` is on; raises if it cannot run (not on the CPU)."""
    if not cfg.train.fast_rollout:
        return False
    if not str(cfg.device).startswith("cpu"):
        raise ValueError(f"train.fast_rollout runs on the CPU, not on device {cfg.device!r}")
    return True


def fit(model, cfg: Config, train: Split, val: Split, tracker: Optional[Tracker] = None
        ) -> Dict[str, Any]:
    """Train ``model`` in place and restore the best validation checkpoint.

    With ``train.fast_rollout`` the training steps and the per-epoch validation use the compiled
    rollout (:func:`~sysid.models.drn.rollout_mode`); the model is back on the reference
    rollout when this returns."""
    fast = check_fast_rollout(cfg)
    if fast:
        logger.info("train.fast_rollout: compiled rollout for training and validation")
    with rollout_mode(model, fast):
        return _fit(model, cfg, train, val, tracker)


def _fit(model, cfg: Config, train: Split, val: Split, tracker: Optional[Tracker] = None
         ) -> Dict[str, Any]:
    dc, tc = cfg.data, cfg.train
    device, washout = cfg.device, dc.washout
    U, Y = pad(windows(train.conv, dc.sequence_length, dc.stride), device=device)
    if not torch.isfinite(Y[:, washout:]).any():
        raise ValueError(f"no converging training targets after the washout of {washout} steps "
                         f"(windows of {U.shape[1]} steps): nothing to fit")
    use_div = dc.diverging and len(train.div) > 0
    div_loss_fn = DIVERGING_LOSSES[dc.diverging_loss]
    div_key = "loss_div_rel" if dc.diverging_loss == "relative" else "loss_div"
    ip = InteriorPoint(model, tc.interior_point, U) if isinstance(model, LmiDRN) else None

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=tc.lr, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=tc.lr_factor, patience=tc.lr_patience, min_lr=tc.min_lr)
    g = torch.Generator().manual_seed(cfg.seed)
    best_obj, best_state, best_epoch, bad = math.inf, copy.deepcopy(model.state_dict()), 0, 0
    history, epoch_times, total_skipped = [], [], 0
    t_fit = time.time()
    stopped_on_time_budget = stopped_on_request = False
    sizes_penalized = isinstance(model, DirectDRN) and bool(
        cfg.regularization.input.weight or cfg.regularization.output.weight)
    redo = tc.redo_dormant_frac > 0 and isinstance(model, DirectDRN)
    g_redo = torch.Generator().manual_seed(cfg.seed + 7919)  # keeps the minibatch order of g
    redo_redrawn, redo_failed, redo_share = 0, 0, -1.0  # share -1: not checked yet
    names = list(dc.outputs)
    progress = None
    if tc.progress_figures and getattr(tracker, "enabled", False):
        progress = Progress(val.conv, tc.progress_trajectories, cfg.evaluation.plot_horizon,
                            washout, names, device, tc.progress_snapshots)
    if progress:  # False without validation trajectories
        progress.snapshot(model, "initialization", tracker, "progress/epoch_00000")

    def extra_penalty() -> Tensor:
        return ip.penalty() if ip is not None else size_penalty(model, cfg)

    def optimize(total: Tensor) -> bool:
        if not torch.isfinite(total):
            return False
        opt.zero_grad()
        total.backward()
        if tc.grad_clip:
            torch.nn.utils.clip_grad_norm_(params, tc.grad_clip)
        ip.step(opt) if ip is not None else opt.step()
        return True

    def div_batches(perm: Tensor) -> Iterable[Tensor]:
        for start in range(0, len(perm), dc.diverging_batch_size):
            yield perm[start : start + dc.diverging_batch_size]

    # ---- train.recover_linalg: roll back a failed step instead of aborting the run
    recover = bool(tc.recover_linalg) and ip is None
    recoveries = consecutive = 0

    def snapshot():
        return copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict())

    good = snapshot() if recover else None

    def restore(exc: BaseException, where: str) -> None:
        """Back to the last parameters whose forward pass succeeded, at half the lr."""
        nonlocal good, recoveries, consecutive
        recoveries += 1
        consecutive += 1
        if consecutive > RECOVER_MAX_CONSECUTIVE:
            raise RuntimeError(f"train.recover_linalg: {consecutive} failures in a row, last "
                               f"in {where}") from exc
        current = [group["lr"] for group in opt.param_groups]
        model.load_state_dict(good[0])
        opt.load_state_dict(copy.deepcopy(good[1]))
        for group, lr in zip(opt.param_groups, current):
            group["lr"] = 0.5 * min(lr, group["lr"])
        opt.zero_grad(set_to_none=True)
        good = snapshot()
        logger.warning("%s failed (%s: %s): restored the last good parameters, lr %.2e",
                       where, type(exc).__name__, str(exc).splitlines()[0][:200] if str(exc)
                       else "", opt.param_groups[0]["lr"])

    def step(objective):
        """objective() runs the forward pass and returns (..., total); then one optimizer
        step. Returns (parts, stepped), or None when recover_linalg rolled the step back."""
        nonlocal good, consecutive
        if not recover:
            parts = objective()
            return parts, optimize(parts[-1])
        try:
            parts = objective()
            good = snapshot()  # the forward pass succeeded at these (not yet stepped) parameters
            stepped = optimize(parts[-1])
            if stepped and not all(bool(torch.isfinite(p).all()) for p in params):
                raise FloatingPointError("non-finite parameters after the optimizer step")
        except Exception as exc:  # noqa: BLE001 - filtered by recoverable()
            if not recoverable(exc):
                raise
            restore(exc, "training step")
            return None
        consecutive = 0
        return parts, stepped

    def conv_objective(idx: Tensor):
        loss = masked_mse(model(U[idx])[:, washout:], Y[idx, washout:])
        total, loss_div = loss, None
        if use_div and dc.diverging_steps == "joint":
            didx = torch.randperm(len(train.div), generator=g)[: dc.diverging_batch_size]
            ud, yd = pad(train.div, didx.tolist(), device=device)
            loss_div = div_loss_fn(model(ud), yd)
            total = total + dc.diverging_weight * loss_div
        pen = extra_penalty()
        return loss, loss_div, pen, total + pen

    def div_objective(didx: Tensor):
        ud, yd = pad(train.div, didx.tolist(), device=device)
        loss_div = div_loss_fn(model(ud), yd)
        return loss_div, dc.diverging_weight * loss_div + extra_penalty()

    for epoch in range(1, tc.epochs + 1):
        t0 = time.time()
        model.train()
        if ip is not None:
            ip.start_epoch()
        sums, counts, skipped = defaultdict(float), defaultdict(int), 0
        perm = torch.randperm(len(U), generator=g)
        for start in range(0, len(U), dc.batch_size):
            idx = perm[start : start + dc.batch_size]
            res = step(lambda: conv_objective(idx))
            if res is None:
                continue
            (loss, loss_div, pen, _), stepped = res
            if stepped:
                sums["loss"] += float(loss)
                sums["penalty"] += float(pen)
                sums["loss_div"] += float(loss_div) if loss_div is not None else 0.0
                counts["conv"] += 1
            else:
                skipped += 1
        if use_div and dc.diverging_steps == "separate":
            for didx in div_batches(torch.randperm(len(train.div), generator=g)):
                res = step(lambda: div_objective(didx))
                if res is None:
                    continue
                (loss_div, _), stepped = res
                if stepped:
                    sums["loss_div"] += float(loss_div)
                    counts["div"] += 1
                else:
                    skipped += 1

        total_skipped += skipped
        rec: Dict[str, float] = {"train/loss": sums["loss"] / max(counts["conv"], 1)}
        if use_div:
            n_div = counts["div"] if dc.diverging_steps == "separate" else counts["conv"]
            rec["train/loss_div"] = sums["loss_div"] / max(n_div, 1)
        if sizes_penalized:
            rec["train/size_penalty"] = sums["penalty"] / max(counts["conv"], 1)
        if ip is not None:
            rec["ip/barrier"] = sums["penalty"] / max(counts["conv"], 1)
            rec.update(ip.end_epoch())

        val_pred = [] if progress else None
        if recover:
            try:
                v = validate(model, val, washout, device, names, val_pred)
            except Exception as exc:  # noqa: BLE001 - filtered by recoverable()
                if not recoverable(exc):
                    raise
                restore(exc, f"validation of epoch {epoch}")
                v, val_pred = {"loss": math.inf}, None
            rec["fit/recoveries"] = float(recoveries)
        else:
            v = validate(model, val, washout, device, names, val_pred)
        if progress and val_pred:
            progress.offer(epoch, val_pred[0])
        with torch.no_grad():
            reg_now = float(size_penalty(model, cfg))
        total_obj = v["loss"] + (dc.diverging_weight * v.get(div_key, 0.0) if use_div else 0.0)
        total_obj += reg_now
        monitor = v["loss"] if tc.monitor == "conv" else total_obj
        if not math.isfinite(monitor):
            monitor = math.inf

        prev_lr = opt.param_groups[0]["lr"]
        sched.step(monitor)
        if ip is not None:
            if opt.param_groups[0]["lr"] < prev_lr:
                ip.on_lr_drop()
            if ip.all_rolled_back:
                logger.warning("all %d steps of epoch %d rolled back: halving the learning "
                               "rate and decaying the barrier", ip.epoch_steps, epoch)
                for group in opt.param_groups:
                    group["lr"] *= 0.5
                ip.on_lr_drop()

        rec.update({f"val/{k}": val_ for k, val_ in v.items()})
        rec.update({"val/monitor": monitor, "train/lr": opt.param_groups[0]["lr"]})
        if ip is not None:
            rec.update(ip.metrics())
        epoch_times.append(time.time() - t0)
        history.append(rec)
        if tracker:
            tracker.metrics(rec, step=epoch)
        cert = model.certificate() if hasattr(model, "certificate") else None
        logger.info("epoch %4d  train %.4g  val %.4g  monitor %.4g  %slr %.1e  (%.1fs)", epoch,
                    rec["train/loss"], v["loss"], monitor,
                    f"s {cert.s:.3g} α {cert.alpha:.4f} " if cert and cert.regional else "",
                    rec["train/lr"], epoch_times[-1])

        if monitor < best_obj:
            best_obj, best_epoch, bad = monitor, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= tc.early_stopping_patience:
                logger.info("early stopping at epoch %d (best %d)", epoch, best_epoch)
                break
        if ip is not None and ip.converged:
            logger.info("barrier weight reached its minimum: stopping at epoch %d", epoch)
            break
        if tc.max_time_sec is not None and time.time() - t_fit >= tc.max_time_sec:
            stopped_on_time_budget = True
            logger.info("time budget of %.0fs reached at epoch %d (best %d)", tc.max_time_sec,
                        epoch, best_epoch)
            break
        if tc.stop_file and os.path.exists(tc.stop_file):
            stopped_on_request = True
            logger.info("stop file %s found at epoch %d (best %d)", tc.stop_file, epoch,
                        best_epoch)
            break
        if redo and epoch % tc.redo_every == 0 and epoch < tc.epochs:
            info = redraw_dormant(model, U, Y, washout, tc.redo_dormant_frac, g_redo,
                                  pad(train.div, device=device) if use_div else None)
            redo_redrawn += info["redrawn"]
            redo_failed += info["failed"]
            redo_share = info["dormant_share"]
            if info["redrawn"]:
                opt.state.clear()  # θ̂ is another preimage of Γ now: Adam's moments are stale
            if tracker:
                tracker.metrics({"train/redo_dormant_share": info["dormant_share"],
                                 "train/redo_redrawn": info["redrawn"]}, step=epoch)

    model.load_state_dict(best_state)
    if progress:
        progress.finish(model, best_epoch, tracker)
    fit_metrics = {"fit/best_epoch": best_epoch, "fit/epochs": len(history),
                   "fit/train_time": float(sum(epoch_times)),
                   "fit/epoch_time": float(sum(epoch_times) / max(len(epoch_times), 1)),
                   "fit/skipped_steps": total_skipped,
                   "fit/stopped_on_time_budget": float(stopped_on_time_budget),
                   "fit/stopped_on_request": float(stopped_on_request)}
    if ip is not None:
        fit_metrics.update({"fit/rollbacks": ip.rollbacks, "fit/repairs": ip.repairs,
                            "fit/sdp_time": ip.sdp_time})
    if recover:
        fit_metrics["fit/recoveries"] = recoveries
    if redo:
        fit_metrics.update({"fit/redo_redrawn": redo_redrawn, "fit/redo_failed": redo_failed,
                            "fit/redo_dormant_share": redo_share})
    return {"best_epoch": best_epoch, "best_monitor": best_obj, "history": history,
            "fit": fit_metrics, "interior_point": ip}
