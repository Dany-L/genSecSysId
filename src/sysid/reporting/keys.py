"""Metric names of the current pipeline and the names runs used before the merge.

The tables read the current names. :func:`with_current_names` fills them in for runs logged
by the pre-merge pipeline (e.g. the ``l4dc`` runs), so both can be ranked and tabulated
together.
"""

from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd

LEGACY_METRICS: Dict[str, Tuple[str, ...]] = {
    f"{cat}/{traj}/{m}": (f"{cat}/{traj}/eval_{m}",)
    for cat in ("id", "ood") for traj in ("conv", "div", "overall") for m in ("rmse", "nrmse")
}
LEGACY_METRICS.update({
    "fit/train_time": ("total_train_time_sec",),
    "fit/best_epoch": ("best_epoch",),
    "certificate/y_bar": ("post_process/max_s/y_bar", "post_process/y_bar"),
    "certificate/s": ("post_process/max_s/s",),
})


def with_current_names(runs: pd.DataFrame) -> pd.DataFrame:
    """Copy legacy ``metrics.<old>`` columns into ``metrics.<new>`` where the new one is
    missing (an ``mlflow.search_runs`` frame; returned for chaining)."""
    if runs is None or runs.empty:
        return runs
    for new, olds in LEGACY_METRICS.items():
        col = f"metrics.{new}"
        for old in olds:
            legacy = f"metrics.{old}"
            if legacy not in runs.columns:
                continue
            runs[col] = runs[legacy] if col not in runs.columns else runs[col].fillna(runs[legacy])
    return runs
