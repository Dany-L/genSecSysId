"""Evaluation report: metrics, figures and MLflow logging on a test folder."""

import json

import numpy as np
import torch

from sysid.config import config_from_dict
from sysid.data import Normalizer, load_dataset
from sysid.evaluation.report import category_of, evaluate_all, evaluate_model, ood_sibling
from sysid.models import LSTM, DirectDRN

from tests.helpers import make_dataset, make_lure_dataset


class _Recorder:
    def __init__(self):
        self.logged, self.folders = {}, []

    def metrics(self, d, step=None):
        self.logged.update(d)

    def artifacts(self, folder, path=None):
        self.folders.append(path)


def _setup(root):
    cfg = config_from_dict({"data": {"path": str(root), "inputs": ["u"], "outputs": ["q"],
                                     "washout": 10},
                            "evaluation": {"padding": 50, "n_verification": 3,
                                           "factors": [1.0, 3.0]}})
    norm = Normalizer().fit(load_dataset(str(root), ["u"], ["q"], False)["train"].conv)
    torch.manual_seed(0)
    model = DirectDRN(1, 1, 2, 4, "regional", alpha=0.95, s=3.0)
    return cfg, norm, model


def test_category_and_ood_sibling(tmp_path):
    assert category_of("/data/Duffing/ood") == "ood" and category_of("/data/good/id") == "id"
    (tmp_path / "Sys" / "id").mkdir(parents=True)
    assert ood_sibling(tmp_path / "Sys" / "id") is None
    (tmp_path / "Sys" / "ood").mkdir()
    assert ood_sibling(tmp_path / "Sys" / "id") == (tmp_path / "Sys" / "ood").resolve()


def test_evaluate_model_logs_accuracy_counts_sweeps_and_figures(tmp_path):
    root = make_lure_dataset(tmp_path / "Lure" / "id")
    cfg, norm, model = _setup(root)
    rec = _Recorder()
    m = evaluate_model(model, norm, cfg, root, tmp_path / "out", rec)
    for k in ("id/conv/rmse", "id/conv/nrmse", "id/div/rmse", "id/overall/rmse",
              "id/conv/n_traj", "id/conv/n_diverged", "id/div/n_diverged", "id/div/n_converged",
              "id/div/n_inadmissible", "id/conv/input_coverage", "id/conv/output_coverage",
              "id/stability_agreement", "certificate/s", "certificate/y_bar",
              "certificate/ybar_over_ymax", "rv/input/stable_up_to", "rv/cert_state/stable_up_to"):
        assert k in m and np.isfinite(m[k]), k
    assert not any(k.endswith(("mae", "r2", "max_error")) or "diverged_frac" in k for k in m)
    assert "id/div/input_coverage" not in m
    assert rec.logged == m and rec.folders == ["evaluation/id"]
    folder = tmp_path / "out" / "evaluation" / "id"
    for fig in ("test_trajectories/predictions_conv", "test_trajectories/predictions_div",
                "test_trajectories/phase_plane_conv", "test_trajectories/phase_plane_div",
                "test_trajectories/outputs_zero_input_tail", "initial_states/phase_plane",
                "violation/sweeps"):
        assert (folder / f"{fig}.png").exists(), fig
    summary = json.loads((folder / "evaluation.json").read_text())
    assert set(summary["sweeps"]) == {"input", "cert_input", "cert_state"}


def test_ood_sibling_is_evaluated_without_sweeps(tmp_path):
    root = make_dataset(tmp_path / "Sys" / "id")
    make_dataset(tmp_path / "Sys" / "ood", seed=1)
    cfg, norm, _ = _setup(root)
    model = LSTM(1, 1, hidden_size=3)
    m = evaluate_all(model, norm, cfg, tmp_path / "out")
    assert "ood/conv/rmse" in m and "ood/div/n_diverged" in m
    assert not any(k.startswith("rv/") and "ood" in k for k in m)
    assert "certificate/s" not in m  # the LSTM has no certificate
    ev = tmp_path / "out" / "evaluation"
    assert (ev / "id" / "test_trajectories" / "predictions_conv.png").exists()
    assert (ev / "ood" / "test_trajectories" / "predictions_div.png").exists()
    assert not list(ev.rglob("phase_plane*.png"))  # the LSTM has no state to draw
    assert not (ev / "ood" / "violation").exists()


def test_nrmse_uses_the_training_output_std_for_every_normalization(tmp_path):
    from sysid.data import load_split
    from sysid.evaluation import accuracy

    root = make_lure_dataset(tmp_path / "ds")
    train = load_dataset(str(root), ["u"], ["q"], False)["train"].conv
    raw = load_split(root, "test", ["u"], ["q"])
    model = LSTM(1, 1, hidden_size=3)
    out = {m: accuracy(model, raw, Normalizer(m).fit(train), 10) for m in ("none", "scale_only")}
    std = np.concatenate(train.y).std()
    for m in out:
        assert np.isclose(out[m]["conv/nrmse"] * std, out[m]["conv/rmse"])


def test_standard_normalization_skips_the_rest_based_metrics(tmp_path):
    root = make_lure_dataset(tmp_path / "Lure" / "id")
    cfg, _, model = _setup(root)
    norm = Normalizer("standard").fit(load_dataset(str(root), ["u"], ["q"], False)["train"].conv)
    m = evaluate_model(model, norm, cfg, root, tmp_path / "out")
    assert "id/conv/rmse" in m
    assert not any("n_diverged" in k or k.startswith(("rv/", "certificate/")) for k in m)


def test_prediction_plots_always_include_the_first_trajectory():
    from sysid.evaluation.report import plotted_indices

    for seed in range(20):
        idx = plotted_indices(15, np.random.default_rng(seed))
        assert idx[0] == 0 and len(idx) == len(set(idx)) == 5 and idx == sorted(idx)
        assert all(0 <= i < 15 for i in idx)
    assert plotted_indices(3, np.random.default_rng(0)) == [0, 1, 2]
    assert plotted_indices(1, np.random.default_rng(0)) == [0]
    assert plotted_indices(0, np.random.default_rng(0)) == []
