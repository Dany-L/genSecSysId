"""Runs trained before the merge load into the current classes and evaluate as they did.

``resources/legacy_run_3915a97b`` holds ``best_model.pt``, ``config.yaml`` and
``normalizer.json`` of run 3915a97b4fcd4c91a8101da09ccba3ce (duffing-soft-12, the reference
regional model) as logged by the pre-merge pipeline.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from sysid.data import Split, load_split
from sysid.evaluation import accuracy, divergence_counts
from sysid.legacy import config_from_legacy, load_legacy_run, read_legacy_yaml
from sysid.models import FreeDRN, LmiDRN, LSTM

from tests.solver_utils import requires_mosek

RUN = Path(__file__).parent / "resources" / "legacy_run_3915a97b"
DUFFING = Path("~/genSecSysId-Data/data/Duffing/id").expanduser()


def test_reference_config_converts():
    cfg = config_from_legacy(read_legacy_yaml(RUN / "config.yaml"))
    assert (cfg.model.type, cfg.model.certificate, cfg.train.method) == (
        "drn", "regional", "interior_point")
    assert (cfg.model.nx, cfg.model.nz, cfg.data.washout) == (2, 24, 500)
    assert cfg.data.inputs == ["u"] and cfg.data.outputs == ["q"]
    assert cfg.data.diverging and cfg.data.diverging_steps == "separate"
    assert cfg.seed == 4 and cfg.mlflow.experiment == "duffing-soft-12"


def test_reference_checkpoint_loads():
    model, norm, _ = load_legacy_run(RUN)
    assert isinstance(model, LmiDRN) and model.regional
    assert np.isclose(float(model.alpha), 0.9929373751739091)
    assert np.isclose(float(model.s), 0.0007659361983875278)  # trained, before MaxS
    assert np.isclose(norm.u_std[0], 0.19058718764118723)
    assert model.check_constraints()


@requires_mosek
def test_post_processing_maxs_matches_the_logged_certificate():
    model, norm, _ = load_legacy_run(RUN)
    model.maximize_s()
    # post_process/max_s/s and post_process/max_s/y_bar logged by the pre-merge pipeline
    assert np.isclose(float(model.s), 1.6822130483109112, rtol=1e-6)
    C = model.C.detach().numpy()
    assert np.isclose(model.certificate().output_half_width(C, norm.y_std),
                      0.3582880927951666, rtol=1e-6)


@pytest.mark.skipif(not DUFFING.exists(), reason="Duffing dataset not available")
def test_evaluation_reproduces_the_logged_metrics_and_the_notebook_count():
    model, norm, cfg = load_legacy_run(RUN)
    raw = load_split(DUFFING, "test", ["u"], ["q"])
    acc = accuracy(model, raw, norm, cfg.data.washout)
    # id/{conv,div}/eval_rmse logged by the pre-merge evaluate.py
    assert np.isclose(acc["conv/rmse"], 0.010324382396411445, rtol=1e-9)
    assert np.isclose(acc["div/rmse"], 0.09733658140377047, rtol=1e-9)
    # notebooks/compare_run_ids.ipynb, results/tables/divergence-admissibility.tex: 7 of 15
    # escape. Each trajectory gets its own zero tail; after 500 steps all 15 diverging ones are
    # still on their way back (slow returns), from 2000 steps on the verdict no longer changes.
    counts = divergence_counts(model, Split(norm.apply(raw.conv), norm.apply(raw.div)),
                               padding=2000)
    assert (counts["div/n_diverged"], counts["div/n_traj"]) == (7, 15)
    assert (counts["conv/n_diverged"], counts["conv/n_traj"]) == (0, 30)


def _variant(tmp_path, edit_cfg=None, edit_sd=None):
    folder = tmp_path / "run"
    shutil.copytree(RUN, folder)
    d = read_legacy_yaml(folder / "config.yaml")
    if edit_cfg:
        edit_cfg(d)
    (folder / "config.yaml").write_text(yaml.safe_dump(d))
    ck = torch.load(folder / "best_model.pt", map_location="cpu", weights_only=False)
    if edit_sd:
        ck["model_state_dict"] = edit_sd(ck["model_state_dict"])
    torch.save(ck, folder / "best_model.pt")
    return folder


def test_global_and_unconstrained_variants(tmp_path):
    def global_(d):
        d["model"]["custom_params"]["learn_L"] = False

    model, _, _ = load_legacy_run(_variant(tmp_path / "g", global_))
    assert isinstance(model, LmiDRN) and not model.regional

    def none(d):
        d["training"]["use_custom_regularization"] = False

    model, _, cfg = load_legacy_run(_variant(tmp_path / "n", none))
    assert isinstance(model, FreeDRN) and not isinstance(model, LmiDRN)
    assert cfg.model.certificate == "none"


def test_lstm_variant(tmp_path):
    lstm = LSTM(1, 1, hidden_size=32, num_layers=2)

    def to_lstm(d):
        d["model"].update(model_type="lstm", type="lstm", nw=32, num_layers=2)

    model, _, _ = load_legacy_run(_variant(tmp_path, to_lstm, lambda sd: lstm.state_dict()))
    assert isinstance(model, LSTM)
    u = torch.randn(2, 10, 1, dtype=torch.float64)
    assert torch.equal(model(u), lstm(u))


def test_nonzero_feedthrough_is_refused(tmp_path):
    def with_d(sd):
        sd["D"] = torch.ones_like(sd["D"])
        return sd

    with pytest.raises(ValueError, match="nonzero D"):
        load_legacy_run(_variant(tmp_path, edit_sd=with_d))


def test_unsupported_activation_is_refused(tmp_path):
    def tanh(d):
        d["model"]["activation"] = "tanh"

    with pytest.raises(ValueError, match="activation"):
        load_legacy_run(_variant(tmp_path, tanh))
