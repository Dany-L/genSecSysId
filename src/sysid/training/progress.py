"""Progress figures: validation predictions during training, on short windows.

The first ``train.progress_trajectories`` converging validation trajectories, simulated from
x0 = 0, are cut to the windows of :func:`~sysid.evaluation.plots.zoom_windows`. Logged to MLflow:
``progress/epoch_00000`` (the initialized model), about ``train.progress_snapshots`` evenly
spaced epochs (``progress/epoch_<n>``), ``progress/best`` and ``progress/evolution`` (all in one).
A run's length is unknown in advance (early stopping, external stops), so the epochs are kept
in memory on a grid that is thinned whenever it holds twice that number, and logged when
training ends. Plotting never aborts a run.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence

import numpy as np
import torch

from ..data import Trajectories, pad

logger = logging.getLogger(__name__)


class Progress:
    def __init__(self, conv: Trajectories, n_traj: int, horizon: int, washout: int,
                 output_names: Optional[Sequence[str]] = None, device: str = "cpu",
                 n_snapshots: int = 10):
        from ..evaluation.plots import zoom_windows

        n = min(int(n_traj), len(conv))
        self.traj = Trajectories(list(conv.u[:n]), list(conv.y[:n]))
        self.horizon, self.washout, self.device = horizon, washout, device
        self.names, self.n_snapshots = output_names, n_snapshots
        self.windows = [zoom_windows(len(y), horizon, washout) for y in self.traj.y]
        self.every = 1  # spacing of the kept epochs
        self.kept: List[tuple] = []  # (epoch, windows)
        self.snapshots: List[tuple] = []  # (label, windows) logged, for the evolution figure

    def __bool__(self) -> bool:
        return len(self.traj) > 0

    def _cut(self, y_hat: torch.Tensor) -> list:
        y_hat = y_hat[: len(self.traj)].detach().cpu().numpy()
        return [{(a, b): y_hat[i, a:b].copy() for a, b in wins}
                for i, wins in enumerate(self.windows)]

    def _log(self, tracker, artifact: str, preds: list, title: str) -> None:
        from ..evaluation.plots import windows_figure

        try:
            tracker.figure(windows_figure(self.traj.y, preds, list(range(len(self.traj))),
                                          horizon=self.horizon, washout=self.washout,
                                          output_names=self.names, title=title,
                                          units="(normalized)"), f"{artifact}.png")
        except Exception as e:  # noqa: BLE001 - a figure must never abort training
            logger.warning("progress figure %s failed: %s: %s", artifact, type(e).__name__, e)

    def _add(self, label: str, pred: list, tracker, artifact: str) -> None:
        self.snapshots.append((label, pred))
        self._log(tracker, artifact, [(label, pred)], f"validation, {label}")

    @torch.no_grad()
    def snapshot(self, model, label: str, tracker, artifact: str) -> None:
        """Predict now and log ``<artifact>.png`` (the initialized and the best model)."""
        model.eval()
        try:
            pred = self._cut(model(pad(self.traj, device=self.device)[0]))
        except Exception as e:  # noqa: BLE001
            logger.warning("progress figure %s failed: %s: %s", artifact, type(e).__name__, e)
            return
        self._add(label, pred, tracker, artifact)

    def offer(self, epoch: int, y_hat: torch.Tensor) -> None:
        """The validation predictions of ``epoch`` (padded, the progress trajectories first)."""
        if self.n_snapshots == 0 or epoch % self.every:
            return
        self.kept.append((epoch, self._cut(y_hat)))
        if len(self.kept) > 2 * self.n_snapshots:
            self.every *= 2
            self.kept = [(e, p) for e, p in self.kept if e % self.every == 0]

    def finish(self, model, best_epoch: int, tracker) -> None:
        """After training, ``model`` restored to ``best_epoch``: log about ``n_snapshots`` of
        the kept epochs (evenly spaced), the best model and the evolution figure."""
        k = len(self.kept)
        for i in np.unique(np.round(np.linspace(0, k - 1, min(self.n_snapshots, k))).astype(int)):
            epoch, pred = self.kept[i]
            self._add(f"epoch {epoch}", pred, tracker, f"progress/epoch_{epoch:05d}")
        self.kept = []
        self.snapshot(model, f"best (epoch {best_epoch})", tracker, "progress/best")
        if len(self.snapshots) > 1:
            first, last = self.snapshots[0][0], self.snapshots[-1][0]
            self._log(tracker, "progress/evolution", self.snapshots,
                      f"validation, {first} to {last} (light to dark)")


__all__ = ["Progress"]
