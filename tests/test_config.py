"""Strict config schema and the shipped configs."""

from pathlib import Path

import pytest

from sysid.config import Config, apply_overrides, config_from_dict, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_unknown_config_keys_are_errors():
    with pytest.raises(ValueError, match="unknown key"):
        config_from_dict({"trian": {}})
    with pytest.raises(ValueError, match="config.model.alpha"):
        config_from_dict({"model": {"alpha": {"init": 0.9, "learnable": True}}})
    with pytest.raises(ValueError, match="config.train.interior_point"):
        config_from_dict({"train": {"interior_point": {"weight": 1.0}}})


def test_overrides():
    d = apply_overrides({"model": {"nx": 2}}, [
        "model.nx=8", "train.lr=1e-4", "init.esn.scale=[0.1, 1.0]", "init.identity={b2_std: 0.01}"])
    cfg = config_from_dict(d)
    assert cfg.model.nx == 8 and cfg.train.lr == 1e-4 and cfg.init.esn.scale == [0.1, 1.0]
    assert cfg.init.identity.b2_std == 0.01 and cfg.init.identity.bootstrap
    with pytest.raises(ValueError):
        apply_overrides({}, ["model.nx"])


def test_partial_nested_sections_keep_their_defaults():
    cfg = config_from_dict({"model": {"s": {"trainable": False}, "alpha": {"trainable": False}},
                            "regularization": {"input": {"weight": 1e-3}},
                            "train": {"interior_point": {"barrier_weight": 1e-2}}})
    assert cfg.model.s.init == "max_input" and not cfg.model.s.trainable
    assert cfg.model.alpha.init == 0.99 and not cfg.model.alpha.trainable
    assert cfg.regularization.input.measure == "s" and cfg.regularization.input.weight == 1e-3
    assert cfg.train.interior_point.barrier_decay == 0.1
    # an override of one field keeps the file's other fields, whatever they are
    base = load_config(CONFIGS / "duffing_direct.yaml")
    over = load_config(CONFIGS / "duffing_direct.yaml", ["model.s.trainable=false"])
    assert over.model.s.init == base.model.s.init and not over.model.s.trainable


@pytest.mark.parametrize("init", [2.5, "2.5", "max_input"])
def test_s_init_is_a_number_or_max_input(init):
    cfg = config_from_dict({"model": {"s": {"init": init}}})
    assert cfg.model.s.init == (init if init == "max_input" else 2.5)


def test_numeric_strings_are_coerced():
    cfg = config_from_dict({"train": {"lr": "1e-3", "epochs": "5"},
                            "model": {"s": {"init": "2e1"}, "alpha": {"init": "0.9"}}})
    assert cfg.train.lr == 1e-3 and cfg.train.epochs == 5
    assert cfg.model.s.init == 20.0 and cfg.model.alpha.init == 0.9
    assert config_from_dict({"model": {"s": {"init": "max_input"}}}).model.s.init == "max_input"
    with pytest.raises(TypeError):
        config_from_dict({"train": {"lr": "fast"}})


@pytest.mark.parametrize("bad, match", [
    ({"model": {"certificate": "local"}}, "model.certificate"),
    ({"train": {"method": "barrier"}}, "train.method"),
    ({"data": {"diverging_loss": "huber"}}, "diverging_loss"),
    ({"data": {"diverging_steps": "both"}}, "diverging_steps"),
    ({"train": {"monitor": "val"}}, "train.monitor"),
    ({"train": {"method": "interior_point"}, "model": {"certificate": "none"},
      "init": {"method": "identity"}}, "needs a certificate"),
    ({"train": {"method": "interior_point"}, "init": {"method": "random"}}, "feasible start"),
    ({"init": {"method": "identity", "identity": {"direct_s_fraction": 1.5}}},
     "direct_s_fraction"),
    ({"model": {"type": "lstm"}}, "init.method 'random'"),
    ({"data": {"sequence_length": 50, "washout": 50}}, "washout"),
])
def test_invalid_combinations(bad, match):
    with pytest.raises(ValueError, match=match):
        config_from_dict(bad)


def test_defaults():
    cfg = Config()
    assert cfg.model.s.init == "max_input" and cfg.train.method == "direct"
    assert cfg.train.interior_point.barrier_decay == 0.1


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*_*.yaml")), ids=lambda p: p.stem)
def test_shipped_configs_parse(path):
    if path.stem.startswith("sweep_"):
        pytest.skip("sweep definition, see test_scripts")
    load_config(path)


def test_reference_config_matches_run_3915a97b():
    """The interior-point config is the training setup of the best regional model."""
    cfg = load_config(CONFIGS / "duffing_interior_point.yaml")
    d, m, t, ip = cfg.data, cfg.model, cfg.train, cfg.train.interior_point
    assert (d.sequence_length, d.stride, d.batch_size, d.washout) == (700, 500, 32, 500)
    assert d.diverging and d.diverging_batch_size == 1 and d.diverging_loss == "mse"
    assert d.diverging_steps == "separate" and d.sampling_time == 0.05
    assert (m.certificate, m.nx, m.nz, m.alpha.init, m.alpha.trainable) == (
        "regional", 2, 24, 0.9999, True)
    assert cfg.init.method == "identity" and cfg.init.identity.bootstrap
    assert (cfg.init.identity.b2_std, cfg.init.identity.c2_std) == (0.1, 1.0)
    assert (t.method, t.lr, t.weight_decay, t.grad_clip) == ("interior_point", 5e-3, 1e-5, 1.0)
    assert (t.lr_patience, t.lr_factor, t.min_lr, t.monitor) == (100, 0.25, 0.0, "conv")
    assert (ip.barrier_weight, ip.barrier_decay, ip.min_barrier_weight) == (1e-3, 0.1, 1e-7)
    assert cfg.seed == 4 and t.epochs == 1000


def test_every_task_of_the_shipped_sweep_is_a_valid_config():
    import importlib.util
    import json

    import yaml

    spec = importlib.util.spec_from_file_location("sweep", CONFIGS.parent / "scripts" / "sweep.py")
    sweep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep)
    path = CONFIGS / "sweep_duffing.yaml"
    sweep_cfg = yaml.safe_load(path.read_text())
    # a dict-valued override ends up in the run name, which must survive --set parsing
    odd = dict(sweep_cfg, search_space=[{"model.alpha": [{"init": 0.9, "trainable": False}]}])
    cmd = sweep.train_command(odd, path, 0, "cpu", "python")
    sets = cmd[cmd.index("--set") + 1: cmd.index("--tag")]
    cfg = load_config(cmd[cmd.index("--config") + 1], sets)
    assert cfg.model.alpha.init == 0.9 and "trainable" in cfg.mlflow.run_name
    tasks = sweep.enumerate_tasks(sweep_cfg)
    assert len(tasks) == 5 * sweep_cfg["n_seeds"]
    arms = set()
    for task_id in range(len(tasks)):
        cmd = sweep.train_command(sweep_cfg, path, task_id, "cpu", "python")
        base = cmd[cmd.index("--config") + 1]
        sets = cmd[cmd.index("--set") + 1: cmd.index("--tag")]
        cfg = load_config(base, sets)
        arms.add((cfg.model.type, cfg.model.certificate if cfg.model.type == "drn" else "-",
                  cfg.train.method))
        assert json.loads(sets[0].split("=", 1)[1]) is not None
    assert arms == {("drn", "regional", "interior_point"), ("drn", "global", "interior_point"),
                    ("drn", "none", "direct"), ("drn", "regional", "direct"),
                    ("lstm", "-", "direct")}


def test_removed_keys_of_saved_runs_are_dropped(caplog):
    """Configs saved with older runs still load; a typo is still an error."""
    cfg = config_from_dict({"evaluation": {"true_dynamics": None, "eps": 0.2}})
    assert cfg.evaluation.eps == 0.2
    with caplog.at_level("WARNING", logger="sysid.config"):
        config_from_dict({"evaluation": {"true_dynamics": "duffing"}})
    assert "true_dynamics was removed" in caplog.text
    with pytest.raises(ValueError, match="unknown key"):
        config_from_dict({"evaluation": {"true_dynamic": None}})


def test_the_escape_test_window_must_be_positive():
    assert config_from_dict({}).evaluation.tail_window == 100
    with pytest.raises(ValueError, match="tail_window"):
        config_from_dict({"evaluation": {"tail_window": 0}})


def test_identity_init_is_allowed_for_the_direct_parametrization():
    cfg = config_from_dict({"init": {"method": "identity"}, "train": {"method": "direct"}})
    assert cfg.init.method == "identity" and cfg.init.identity.direct_s_fraction == 0.9
