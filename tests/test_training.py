"""End to end: config -> data -> init -> training -> evaluation -> saved model, every arm."""

import json
import math

import numpy as np
import pytest
import torch

from sysid.config import config_from_dict
from sysid.data import load_dataset, max_input_norm
from sysid.models import DirectDRN, FreeDRN, LmiDRN, LSTM, certificate_margins, load_model
from sysid.training import run

from tests.helpers import make_dataset, make_lure_dataset
from tests.solver_utils import mosek_available

ARMS = {
    "regional-direct": ({"certificate": "regional"}, {}, {}, DirectDRN),
    "regional-direct-identity": ({"certificate": "regional", "alpha": {"init": 0.9999},
                                  "s": {"init": 1.0}}, {}, {"method": "identity"}, DirectDRN),
    "global-direct": ({"certificate": "global"}, {}, {}, DirectDRN),
    "none": ({"certificate": "none"}, {}, {"method": "identity"}, FreeDRN),
    "lstm": ({"type": "lstm", "hidden_size": 4}, {}, {"method": "random"}, LSTM),
    "regional-interior-point": ({"certificate": "regional", "s": {"init": 1.0}},
                                {"method": "interior_point", "monitor": "conv"},
                                {"method": "identity"}, LmiDRN),
    "global-interior-point": ({"certificate": "global", "s": {"init": 1.0}},
                              {"method": "interior_point", "monitor": "conv"},
                              {"method": "identity",
                               "identity": {"b2_std": 0.01, "c2_std": 0.01}}, LmiDRN),
}


def _cfg(root, out, model=None, train=None, init=None, div_loss="relative", steps="joint",
         evaluate=False):
    return config_from_dict({
        "data": {"path": str(root), "inputs": ["u"], "outputs": ["q"], "sequence_length": 60,
                 "stride": 30, "batch_size": 4, "washout": 10, "diverging": True,
                 "diverging_batch_size": 2, "diverging_loss": div_loss,
                 "diverging_steps": steps},
        "model": {"nx": 2, "nz": 5, **(model or {})},
        "init": {"esn": {"restarts": 2}, **(init or {})},
        "regularization": {"input": {"measure": "sigma", "weight": 1e-3},
                           "output": {"measure": "trace", "weight": 1e-3}},
        "train": {"epochs": 2, **(train or {})},
        "evaluation": {"enabled": evaluate, "padding": 20, "n_verification": 2,
                       "factors": [1.0, 2.0]},
        "mlflow": {"enabled": False},
        "output_dir": str(out),
    })


@pytest.mark.parametrize("arm", list(ARMS))
def test_run_end_to_end(tmp_path, arm):
    model_cfg, train_cfg, init_cfg, cls = ARMS[arm]
    needs_sdp = "interior_point" in str(train_cfg) or init_cfg.get("method") == "identity"
    if needs_sdp and cls is not FreeDRN and not mosek_available():
        pytest.skip("MOSEK solver not available/licensed")
    root = make_lure_dataset(tmp_path / "ds")
    result = run(_cfg(root, tmp_path / "out", model_cfg, train_cfg, init_cfg, evaluate=True))
    trained = result["model"]
    assert isinstance(trained, cls)
    m = result["metrics"]
    for k in ("id/conv/rmse", "id/div/rmse", "id/div/n_diverged",
              "id/conv/n_converged", "id/stability_agreement"):
        assert math.isfinite(m[k]), k
    out = result["out_dir"]
    saved = json.load(open(f"{out}/results.json"))
    assert len(saved["history"]) == 2
    assert not any(k.startswith("cert/") for k in result["history"][-1])
    figs = {p.relative_to(next((tmp_path / "out").iterdir()) / "evaluation" / "id").as_posix()
            for p in (tmp_path / "out").rglob("evaluation/id/**/*.png")}
    expected = {"test_trajectories/predictions_conv.png", "test_trajectories/predictions_div.png",
                "test_trajectories/zoom_conv.png", "test_trajectories/zoom_div.png",
                "test_trajectories/outputs_zero_input_tail.png", "violation/sweeps.png"}
    if cls is not LSTM:
        expected |= {"test_trajectories/phase_plane_conv.png",
                     "test_trajectories/phase_plane_div.png", "initial_states/phase_plane.png"}
    assert figs == expected

    # the saved model reproduces the trained one
    reloaded, norm, _ = load_model(f"{out}/model.pt")
    u = torch.randn(2, 30, 1, dtype=torch.float64)
    with torch.no_grad():
        assert torch.allclose(reloaded(u), trained(u))

    cert = trained.certificate() if cls is not LSTM and cls is not FreeDRN else None
    if cert is not None and cert.regional:  # post-processing: MaxS on the trained matrices
        assert m["certificate/s"] >= result["final"]["fit/s_trained"] * (1 - 1e-9)
        assert result["final"]["fit/s_gain"] == pytest.approx(
            m["certificate/s"] / result["final"]["fit/s_trained"])
        np.testing.assert_allclose(reloaded.certificate().X, cert.X)
        assert reloaded.certificate().s == cert.s
    else:
        assert not {"fit/s_trained", "fit/s_gain"} & set(result["final"])

    if isinstance(trained, DirectDRN):  # the certificate holds after training, by construction
        mats = {k: v.detach().numpy() for k, v in trained.matrices().items()}
        mg = certificate_margins(*(mats[k] for k in ("A", "B", "B2", "C2", "D21", "Lam", "H")),
                                 alpha=float(trained.alpha), s=float(trained.s))
        assert mg["max_eig_F"] < 1e-9 and mg["max_h_norm"] <= 1.0
        assert "train/size_penalty" in result["history"][-1]
    if isinstance(trained, LmiDRN):  # ... and by the repair / rollback of the interior point
        assert trained.check_constraints()
        h = result["history"][-1]
        assert {"ip/barrier", "ip/barrier_weight", "ip/rollbacks"} <= set(h)
        assert ("ip/input_margin" in h) == trained.regional
        assert "fit/rollbacks" in result["final"]
    assert {"fit/best_epoch", "fit/epochs", "fit/train_time", "fit/epoch_time",
            "fit/skipped_steps"} <= set(result["final"])


def test_s_init_from_data_and_fixed_scalars(tmp_path):
    root = make_dataset(tmp_path / "ds")
    cfg = _cfg(root, tmp_path / "out", {"alpha": {"init": 0.97, "trainable": False},
                                        "s": {"init": "max_input", "trainable": False}})
    result = run(cfg, evaluate=False)
    model, norm = result["model"], result["normalizer"]
    train = norm.apply(load_dataset(str(root), ["u"], ["q"], False)["train"].conv)
    assert np.isclose(float(model.s), max_input_norm(train))
    assert np.isclose(float(model.alpha), 0.97)


def test_run_with_mlflow_file_store(tmp_path):
    root = make_dataset(tmp_path / "ds")
    cfg = _cfg(root, tmp_path / "out", evaluate=True)
    cfg.mlflow.enabled = True
    cfg.mlflow.tracking_uri = (tmp_path / "mlruns").as_uri()
    cfg.mlflow.experiment = "test"
    result = run(cfg, tags={"sweep_name": "unit"})
    import mlflow

    runs = mlflow.search_runs(experiment_names=["test"])
    assert len(runs) == 1 and runs["run_id"][0] == result["run_id"]
    for col in ("metrics.id/conv/rmse", "metrics.id/div/n_diverged", "metrics.val/loss",
                "metrics.train/loss", "metrics.fit/train_time", "tags.sweep_name",
                "tags.arm", "tags.model.certificate", "params.train.method",
                "params.model.trainable_parameters"):
        assert col in runs.columns, col
    assert runs["tags.arm"][0] == "regional-direct"
    params = {c[len("params."):] for c in runs.columns if c.startswith("params.")}
    dropped = ("mlflow.", "init.identity", "output_dir", "train.interior_point",
               "model.hidden_size")
    assert not {p for p in params if p.startswith(dropped)}
    assert {"init.esn.restarts", "regularization.input.weight"} <= params
    val = mlflow.MlflowClient().get_metric_history(result["run_id"], "val/loss")
    assert [m.step for m in val] == [0, 1, 2]  # step 0: before training
    assert runs["status"][0] == "FINISHED"
    assert "model.pt" in {a.path for a in mlflow.MlflowClient().list_artifacts(result["run_id"])}


@pytest.mark.parametrize("div_loss", ["relative", "mse"])
def test_monitor_total_is_the_scalarized_objective(tmp_path, div_loss):
    root = make_dataset(tmp_path / "ds")
    cfg = _cfg(root, tmp_path / "out", div_loss=div_loss)
    cfg.regularization.input.weight = cfg.regularization.output.weight = 0.0
    hist = run(cfg, evaluate=False)["history"]
    key = "val/loss_div_rel" if div_loss == "relative" else "val/loss_div"
    # monitor = conv mse + weight (1) · selected div loss (+ size penalties, here 0)
    for h in hist:
        assert math.isclose(h["val/monitor"], h["val/loss"] + h[key], rel_tol=1e-12)
        assert "train/size_penalty" not in h


def test_size_penalty_enters_the_monitor(tmp_path):
    from sysid.training import size_penalty

    root = make_dataset(tmp_path / "ds")
    cfg = _cfg(root, tmp_path / "out", train={"epochs": 1, "lr": 1e-12})
    result = run(cfg, evaluate=False)
    h = result["history"][0]
    with torch.no_grad():
        reg = float(size_penalty(result["model"], cfg))  # lr ~ 0: the model barely moved
    assert math.isclose(h["val/monitor"], h["val/loss"] + h["val/loss_div_rel"] + reg,
                        rel_tol=1e-6)


def test_monitor_conv_ignores_the_diverging_loss(tmp_path):
    root = make_dataset(tmp_path / "ds")
    hist = run(_cfg(root, tmp_path / "out", train={"monitor": "conv"}), evaluate=False)["history"]
    assert all(h["val/monitor"] == h["val/loss"] for h in hist)


@pytest.mark.parametrize("steps", ["joint", "separate"])
def test_diverging_steps(tmp_path, steps):
    root = make_dataset(tmp_path / "ds")
    hist = run(_cfg(root, tmp_path / "out", steps=steps), evaluate=False)["history"]
    assert all(math.isfinite(h["train/loss_div"]) for h in hist)


def test_evaluation_can_be_switched_off(tmp_path):
    root = make_dataset(tmp_path / "ds")
    cfg = _cfg(root, tmp_path / "out", evaluate=False)
    assert run(cfg)["metrics"] == {}


def test_identity_init_puts_every_input_in_physical_units():
    from sysid.config import IdentityInit
    from sysid.data import Normalizer
    from sysid.training import identity_init

    norm = Normalizer()
    norm.u_mean, norm.u_std = np.zeros(2), np.array([1.0, 9.0])
    norm.y_mean, norm.y_std = np.zeros(1), np.array([0.5])
    model = FreeDRN(2, 1, 2, 3)
    torch.manual_seed(0)
    identity_init(model, IdentityInit(), norm, ts=0.05)
    np.testing.assert_allclose(model.B[-1].detach().numpy(), [0.05, 0.45])
    np.testing.assert_allclose(model.C.detach().numpy(), [[2.0, 0.0]])


def test_params_and_arm_per_model():
    from sysid.training.pipeline import arm, run_params

    ip = config_from_dict({"model": {"certificate": "regional"}, "init": {"method": "identity"},
                           "train": {"method": "interior_point"}})
    p = run_params(ip)
    assert arm(ip) == "regional-ip"
    assert "train.interior_point.barrier_weight" in p and "init.identity.b2_std" in p
    assert not any(k.startswith(("regularization", "init.esn", "mlflow", "model.hidden_size",
                                 "model.eps", "data.diverging_")) for k in p)
    lstm = config_from_dict({"model": {"type": "lstm"}, "init": {"method": "random"},
                             "data": {"diverging": True}})
    p = run_params(lstm)
    assert arm(lstm) == "lstm" and p["model.hidden_size"] == 32 and "model.nx" not in p
    assert "data.diverging_loss" in p
    none = config_from_dict({"model": {"certificate": "none"}})
    assert arm(none) == "none" and "model.alpha.init" not in run_params(none)
