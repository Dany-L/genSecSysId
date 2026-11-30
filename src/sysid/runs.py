"""Fetch a trained model from its MLflow run (current or pre-merge layout)."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Optional, Tuple

from .config import Config
from .data import Normalizer

logger = logging.getLogger(__name__)


def allow_file_store() -> None:
    """Let MLflow >= 3.16 use the file store (``./mlruns``) unless the user opted out."""
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")


def load_run(run_id: str, tracking_uri: Optional[str] = None, dst: Optional[str] = None
             ) -> Tuple[Any, Normalizer, Config, bool]:
    """Returns ``(model, normalizer, config, legacy)``.

    Current runs log ``model.pt`` at the artifact root; pre-merge runs log
    ``models/best_model.pt``, ``models/normalizer.json`` and ``outputs/config.yaml``.
    """
    allow_file_store()
    import mlflow

    from .legacy import load_legacy_run
    from .models import load_model

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    dst = Path(dst or tempfile.mkdtemp(prefix=f"run-{run_id[:8]}-"))
    dst.mkdir(parents=True, exist_ok=True)
    names = {a.path for a in mlflow.MlflowClient().list_artifacts(run_id)}
    if "model.pt" in names:
        path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="model.pt",
                                                   dst_path=str(dst))
        model, norm, cfg = load_model(path)
        return model, norm, cfg, False
    folder = dst / "legacy"
    folder.mkdir(exist_ok=True)
    for p in ("outputs/config.yaml", "models/best_model.pt", "models/normalizer.json"):
        local = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=p,
                                                    dst_path=str(dst / "download"))
        (folder / Path(p).name).write_bytes(Path(local).read_bytes())
    model, norm, cfg = load_legacy_run(folder)
    logger.info("run %s uses the pre-merge layout; converted %s", run_id, type(model).__name__)
    return model, norm, cfg, True
