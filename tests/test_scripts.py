"""The command-line scripts against a local MLflow file store."""

import os
import re
import subprocess
import sys
from pathlib import Path

import mlflow
import pytest
import yaml

from tests.helpers import make_lure_dataset
from tests.solver_utils import mosek_available

REPO = Path(__file__).resolve().parents[1]
LEGACY = Path(__file__).parent / "resources" / "legacy_run_3915a97b"


def _env():
    env = dict(os.environ, MLFLOW_ALLOW_FILE_STORE="true", MLFLOW_DISABLE_AGENT_HINT="1")
    env["PYTHONPATH"] = f"{REPO / 'src'}{os.pathsep}{env.get('PYTHONPATH', '')}"
    return env


def _run(*args):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=REPO, env=_env(),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


@pytest.fixture
def setup(tmp_path):
    root = make_lure_dataset(tmp_path / "Lure" / "id")
    uri = (tmp_path / "mlruns").as_uri()
    cfg = {
        "data": {"path": str(root), "inputs": ["u"], "outputs": ["q"], "sequence_length": 60,
                 "stride": 30, "batch_size": 4, "washout": 10, "diverging": True},
        "model": {"certificate": "regional", "nx": 2, "nz": 3},
        "init": {"method": "esn", "esn": {"restarts": 1}},
        "train": {"epochs": 1},
        "evaluation": {"padding": 20, "n_verification": 2, "factors": [1.0, 2.0]},
        "mlflow": {"tracking_uri": uri, "experiment": "scripts"},
        "output_dir": str(tmp_path / "runs"),
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    mlflow.set_tracking_uri(uri)
    return path, root, uri, tmp_path


def test_train_then_evaluate(setup):
    config, root, uri, tmp = setup
    out = _run("scripts/train.py", "--config", config, "--set", "model.nz=4",
               "--tag", "sweep_name=unit")
    run_id = re.search(r"run (\w+) saved", out).group(1)
    run = mlflow.get_run(run_id)
    assert run.data.params["model.nz"] == "4" and run.data.tags["sweep_name"] == "unit"
    assert "id/div/n_diverged" in run.data.metrics

    _run("scripts/evaluate.py", "--run-id", run_id, "--tracking-uri", uri,
         "--out-dir", tmp / "eval")
    assert (tmp / "eval" / "evaluation" / "id" / "evaluation.json").exists()
    history = mlflow.MlflowClient().get_metric_history(run_id, "id/div/n_diverged")
    assert len(history) == 2  # logged by training and again by evaluate.py


def test_evaluate_a_pre_merge_run(setup):
    """A run in the pre-merge artifact layout gets the new metrics logged into it."""
    if not mosek_available():
        pytest.skip("MOSEK solver not available/licensed")
    _, root, uri, tmp = setup
    mlflow.set_experiment("legacy")
    with mlflow.start_run() as run:
        mlflow.log_artifact(str(LEGACY / "config.yaml"), "outputs")
        mlflow.log_artifact(str(LEGACY / "best_model.pt"), "models")
        mlflow.log_artifact(str(LEGACY / "normalizer.json"), "models")
    _run("scripts/evaluate.py", "--run-id", run.info.run_id, "--tracking-uri", uri,
         "--data", root, "--out-dir", tmp / "eval")
    metrics = mlflow.get_run(run.info.run_id).data.metrics
    assert {"id/div/n_diverged", "id/conv/n_diverged", "id/stability_agreement",
            "rv/cert_state/stable_up_to"} <= set(metrics)
    assert abs(metrics["certificate/s"] - 1.6822130483109112) < 1e-5  # post-training MaxS
    assert abs(metrics["fit/s_trained"] - 0.0007659361983875278) < 1e-12
    assert metrics["fit/s_gain"] == pytest.approx(metrics["certificate/s"]
                                                  / metrics["fit/s_trained"])


def test_sweep(setup):
    config, _, uri, tmp = setup
    sweep = tmp / "sweep.yaml"
    sweep.write_text(yaml.safe_dump({
        "sweep_name": "unit", "base_config": config.name, "n_seeds": 2,
        "search_space": [{"model.certificate": ["regional", "global"]},
                         {"model.certificate": ["none"], "init.method": ["random"]}]},
        sort_keys=False))
    assert _run("scripts/sweep.py", "--sweep-config", sweep, "--count").strip() == "6"
    _run("scripts/sweep.py", "--sweep-config", sweep, "--task-id", "5")
    runs = mlflow.search_runs(experiment_names=["scripts"])
    assert len(runs) == 1
    row = runs.iloc[0]
    assert row["tags.sweep_name"] == "unit" and row["tags.sweep_seed"] == "1"
    assert row["tags.model.certificate"] == "none" and row["params.seed"] == "1"
    assert row["tags.mlflow.runName"] == "unit-certificatenone-methodrandom-s1"
