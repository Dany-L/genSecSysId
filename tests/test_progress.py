"""Per-output metrics, zoomed figures and the training progress figures (4 Dec 2026)."""

import matplotlib
import numpy as np
import pandas as pd
import pytest
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sysid.config import config_from_dict  # noqa: E402
from sysid.data import Normalizer, Split, Trajectories, load_split  # noqa: E402
from sysid.evaluation import accuracy  # noqa: E402
from sysid.evaluation import plots  # noqa: E402
from sysid.evaluation.plots import predictions_figure, windows_figure, zoom_windows  # noqa: E402
from sysid.models import LSTM  # noqa: E402
from sysid.training.progress import Progress  # noqa: E402
from sysid.training.trainer import fit, validate  # noqa: E402


class _Zero(torch.nn.Module):
    """Predicts 0 in normalized units (= 0 in physical units with scale_only)."""

    def __init__(self, ny):
        super().__init__()
        self.ny = ny

    def forward(self, u):
        return torch.zeros(u.shape[0], u.shape[1], self.ny, dtype=torch.float64)


class _FigureRecorder:
    enabled = True

    def __init__(self):
        self.figures, self.logged = [], {}

    def metrics(self, d, step=None):
        self.logged.update(d)

    def figure(self, fig, name):
        assert fig.axes
        self.figures.append(name)
        plt.close(fig)


def _two_output_dataset(root, T=150):
    rng = np.random.default_rng(0)
    for split, n in (("train", 3), ("validation", 2)):
        (root / split).mkdir(parents=True)
        for i in range(n):
            u = rng.normal(size=T)
            pd.DataFrame({"u": u, "y1": np.convolve(u, [0.5, 0.3], "same"),
                          "y2": 4.0 * np.convolve(u, [0.2, -0.4], "same")}
                         ).to_csv(root / split / f"t{i}.csv", index=False)
    return root


def test_zoom_windows():
    assert zoom_windows(100, 400) == [(0, 100)]
    assert zoom_windows(500, 400) == [(0, 400), (100, 500)]
    assert zoom_windows(2000, 400) == [(0, 400), (800, 1200), (1600, 2000)]
    # after the washout (not scored); all of the trajectory if nothing is left
    assert zoom_windows(2000, 400, 500) == [(500, 900), (1050, 1450), (1600, 2000)]
    assert zoom_windows(1000, 400, 500) == [(500, 900), (600, 1000)]
    assert zoom_windows(300, 400, 500) == [(0, 300)]


def test_accuracy_per_output_divides_by_each_outputs_training_std():
    rng = np.random.default_rng(1)
    y = [np.stack([rng.normal(size=300), 5.0 * rng.normal(size=300)], 1)]
    raw = Split(Trajectories([rng.normal(size=(300, 1))], y), Trajectories())
    norm = Normalizer().fit(raw.conv)
    m = accuracy(_Zero(2), raw, norm, 20, ["a", "b"])
    for j, name in enumerate("ab"):
        rms = float(np.sqrt(np.mean(y[0][20:, j] ** 2)))
        assert np.isclose(m[f"conv/rmse_{name}"], rms)
        assert np.isclose(m[f"conv/nrmse_{name}"], rms / norm.y_train_std[j], rtol=1e-6)
    pooled = float(np.sqrt(np.mean(y[0][20:] ** 2)))
    assert np.isclose(m["conv/rmse"], pooled)
    # one output: no per-output keys (they would repeat the pooled ones)
    m1 = accuracy(_Zero(1), Split(Trajectories(raw.conv.u, [y[0][:, :1]]), Trajectories()),
                  Normalizer().fit(Trajectories(raw.conv.u, [y[0][:, :1]])), 20)
    assert not any(k.endswith("_y1") for k in m1)


def test_predictions_figure_has_one_axis_per_output():
    T = 50
    u = [np.zeros((T, 1))] * 2
    y = [np.random.randn(T, 3)] * 2
    fig = predictions_figure(u, y, y, [0, 1], washout=5, output_names=["y1", "y2", "y3"])
    assert len(fig.axes) == 2 * 4
    plt.close(fig)


@pytest.mark.parametrize("several", [False, True])
def test_windows_figure(several):
    T = 1500
    y = [np.random.randn(T, 2), np.random.randn(700, 2)]
    full = [a + 0.1 for a in y]
    wins = [{w: a[w[0]:w[1]] for w in zoom_windows(len(a), 400, 50)} for a in full]
    preds = [("epoch 1", wins), ("best", full)] if several else [("predicted", full)]
    fig = windows_figure(y, preds, [0, 1], horizon=400, washout=50, output_names=["p", "q"])
    assert len(fig.axes) == 4 * 3  # 2 trajectories x 2 outputs, 3 windows (the short one: 2)
    assert "rmse 0.1" in fig.axes[0].get_title()
    plt.close(fig)


@pytest.mark.parametrize("epochs", [1, 5, 13, 21, 29, 100, 1000])
def test_progress_keeps_about_n_evenly_spaced_epochs(epochs, monkeypatch):
    """The run's length is unknown in advance: the kept grid is thinned, and the logged epochs
    are about n_snapshots, spread over the whole run."""
    monkeypatch.setattr(plots, "windows_figure", lambda *a, **k: plt.subplots()[0])  # fast
    n = 10
    p = Progress(Trajectories([np.zeros((30, 1))], [np.zeros((30, 1))]), 1, 10, 0, n_snapshots=n)
    for e in range(1, epochs + 1):
        p.offer(e, torch.full((1, 30, 1), float(e)))
        assert len(p.kept) <= 2 * n
    rec = _FigureRecorder()
    p.finish(torch.nn.Identity(), 1, rec)
    assert rec.figures[-2:] == ["progress/best.png", "progress/evolution.png"]
    logged = [int(f[15:20]) for f in rec.figures[:-2]]
    assert len(logged) == min(n, epochs) and logged == sorted(logged)
    if epochs <= n:
        assert logged == list(range(1, epochs + 1))
    gaps = np.diff([0] + logged + [epochs])
    assert gaps.max() <= 3 * max(epochs // n, 1)  # evenly spread, no long blind stretch
    for (label, pred), e in zip(p.snapshots, logged):  # each figure shows that epoch
        assert label == f"epoch {e}" and np.all(pred[0][(0, 10)] == e)


def _fit_progress(tmp_path, outputs, train):
    root = _two_output_dataset(tmp_path / "ds")
    cfg = config_from_dict({
        "data": {"path": str(root), "inputs": ["u"], "outputs": outputs,
                 "sequence_length": 60, "stride": 30, "batch_size": 4, "washout": 10},
        "model": {"type": "lstm", "hidden_size": 4}, "init": {"method": "random"},
        "train": {"early_stopping_patience": 100, **train},
        "evaluation": {"plot_horizon": 40}, "mlflow": {"enabled": False}})
    raw = {s: load_split(root, s, ["u"], outputs, False) for s in ("train", "validation")}
    norm = Normalizer().fit(raw["train"].conv)
    data = {k: Split(norm.apply(v.conv), norm.apply(v.div)) for k, v in raw.items()}
    torch.manual_seed(0)
    model = LSTM(1, len(outputs), hidden_size=4)
    rec = _FigureRecorder()
    fit(model, cfg, data["train"], data["validation"], rec)
    return model, data, rec


@pytest.mark.parametrize("outputs", [["y1"], ["y1", "y2"]])
def test_fit_logs_progress_figures(tmp_path, outputs):
    model, data, rec = _fit_progress(tmp_path, outputs, {"epochs": 5})
    # the initialization, every epoch (5 <= progress_snapshots), the best model, the evolution
    assert rec.figures == [f"progress/epoch_{e:05d}.png" for e in range(6)] + [
        "progress/best.png", "progress/evolution.png"]
    v = validate(model, data["validation"], 10, "cpu", outputs)
    if len(outputs) > 1:
        assert {"val/loss_y1", "val/loss_y2"} <= set(rec.logged)
        assert np.isclose(v["loss"], (v["loss_y1"] + v["loss_y2"]) / 2)
    else:  # one output: no per-output losses (they would repeat val/loss)
        assert not any(k.startswith("val/loss_y") for k in rec.logged)
        assert set(v) == {"loss"}


def test_fit_progress_snapshots(tmp_path):
    _, _, rec = _fit_progress(tmp_path, ["y1", "y2"], {"epochs": 12, "progress_snapshots": 3})
    # kept grid 1..6, thinned at epoch 7 to 2, 4, 6, ..., 12; three of them, evenly spaced
    assert rec.figures == ["progress/epoch_00000.png", "progress/epoch_00002.png",
                           "progress/epoch_00006.png", "progress/epoch_00012.png",
                           "progress/best.png", "progress/evolution.png"]
    _, _, rec = _fit_progress(tmp_path / "b", ["y1"], {"epochs": 3, "progress_snapshots": 0})
    assert rec.figures == ["progress/epoch_00000.png", "progress/best.png",
                           "progress/evolution.png"]


def test_progress_can_be_switched_off(tmp_path):
    _, _, rec = _fit_progress(tmp_path, ["y1", "y2"], {"epochs": 2, "progress_figures": False})
    assert rec.figures == []


def test_progress_survives_a_failing_model():
    class Broken(torch.nn.Module):
        def forward(self, u):
            raise RuntimeError("boom")

    conv = Trajectories([np.zeros((30, 1))], [np.zeros((30, 1))])
    p = Progress(conv, 2, 10, 0)
    rec = _FigureRecorder()
    p.snapshot(Broken(), "epoch 1", rec, "progress/epoch_00001")
    assert rec.figures == [] and p.snapshots == []
