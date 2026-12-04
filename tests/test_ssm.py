"""S4D baseline (model.type ssm): kernel = recurrence, causality, stability, config, end to
end."""

import json
import math

import numpy as np
import pytest
import torch

from sysid.config import config_from_dict
from sysid.models import S4D, build_model, load_model
from sysid.models.ssm import S4DKernel, S4DLayer
from sysid.training import run
from sysid.training.pipeline import arm, run_params

from tests.helpers import make_lure_dataset


def _recurrence(layer: S4DLayer, u: torch.Tensor) -> torch.Tensor:
    """x_k = A_bar x_{k-1} + B_bar u_k, y_k = 2 Re(C x_k) + D u_k, from x = 0."""
    dtA, B_bar, C = layer.kernel.discrete()
    A_bar = torch.exp(dtA)
    b, h, length = u.shape
    x = torch.zeros(b, h, A_bar.shape[1], dtype=A_bar.dtype)
    ys = []
    for k in range(length):
        x = A_bar * x + B_bar * u[:, :, k : k + 1]
        ys.append(2.0 * (C * x).sum(-1).real + layer.D * u[:, :, k])
    return torch.stack(ys, dim=-1)


@pytest.mark.parametrize("a_real", ["exp", "free"])
def test_fft_convolution_equals_recurrence(a_real):
    torch.manual_seed(0)
    layer = S4DLayer(h=3, n=8, a_real=a_real)
    if a_real == "free":  # include a growing mode
        with torch.no_grad():
            layer.kernel.A_re[0, 0] = 0.3
    layer.kernel.chunk = 7  # exercise the chunked kernel
    u = torch.randn(2, 3, 50, dtype=torch.float64)
    torch.testing.assert_close(layer(u), _recurrence(layer, u), rtol=1e-9, atol=1e-9)


def test_kernel_equals_direct_sum_on_a_long_record():
    """Regression: the batched complex matmul (einsum / bmm) on the CPU with several threads
    (torch 2.7, MKL 2025) returned wrong, call-dependent values."""
    torch.manual_seed(3)
    kernel = S4DKernel(8, 8)
    with torch.no_grad():
        dtA, B_bar, C = (t.numpy() for t in kernel.discrete())
        ref = 2.0 * ((C * B_bar)[..., None] * np.exp(dtA[..., None] * np.arange(5000))).real.sum(1)
        torch.testing.assert_close(kernel(5000), torch.from_numpy(ref), rtol=1e-9, atol=1e-12)


def test_causal_float64_and_no_certificate():
    torch.manual_seed(1)
    model = S4D(nu=1, ny=2, width=8, state_size=8, num_layers=2)
    u = torch.randn(1, 40, 1, dtype=torch.float64)
    y = model(u)
    assert y.shape == (1, 40, 2) and y.dtype == torch.float64
    u2 = u.clone()
    u2[:, 25:] += 1.0
    y2 = model(u2)
    torch.testing.assert_close(y[:, :25], y2[:, :25])
    assert not torch.allclose(y[:, 25:], y2[:, 25:])
    assert model.certificate() is None and not model.certified
    assert not hasattr(model, "simulate") and not hasattr(model, "nx")  # evaluation: output only


def test_default_parametrization_is_stable():
    torch.manual_seed(2)
    model = S4D(nu=1, ny=1, width=4, state_size=8, num_layers=2)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 3.0)
    assert bool((model.spectral_radii() < 1.0).all())


def test_bad_options_raise():
    for bad in ({"state_size": 7}, {"a_real": "nope"}, {"norm": "batch"},
                {"dt_min": 0.2, "dt_max": 0.1}):
        with pytest.raises(ValueError):
            config_from_dict({"model": {"type": "ssm", "ssm": bad}, "init": {"method": "random"}})
    with pytest.raises(ValueError):  # S4D-Lin start only
        config_from_dict({"model": {"type": "ssm"}, "init": {"method": "esn"}})
    with pytest.raises(ValueError):  # strict keys
        config_from_dict({"model": {"type": "ssm", "ssm": {"widht": 8}},
                          "init": {"method": "random"}})


def test_config_factory_params_and_arm():
    cfg = config_from_dict({"model": {"type": "ssm", "ssm": {
        "width": 16, "state_size": 32, "num_layers": 3, "a_real": "free", "norm": "prenorm",
        "dt_max": 0.2}}, "init": {"method": "random"}})
    model = build_model(cfg, nu=1, ny=3, max_input=1.0)
    assert isinstance(model, S4D)
    assert len(model.layers) == 3 and model.norm == "prenorm"
    assert model.layers[0].kernel.A_re.shape == (16, 16)  # width x state_size / 2
    assert model.layers[0].kernel.a_real == "free"
    assert arm(cfg) == "ssm"
    p = run_params(cfg)
    assert p["model.type"] == "ssm" and p["model.ssm.width"] == 16 and "model.nx" not in p


def test_run_end_to_end(tmp_path):
    root = make_lure_dataset(tmp_path / "ds")
    cfg = config_from_dict({
        "data": {"path": str(root), "inputs": ["u"], "outputs": ["q"], "sequence_length": 60,
                 "stride": 30, "batch_size": 4, "washout": 10, "diverging": True,
                 "diverging_batch_size": 2},
        "model": {"type": "ssm", "ssm": {"width": 4, "state_size": 4, "num_layers": 2}},
        "init": {"method": "random"},
        "train": {"epochs": 2, "monitor": "conv"},
        "evaluation": {"enabled": True, "padding": 20, "n_verification": 2, "factors": [1.0, 2.0]},
        "mlflow": {"enabled": False},
        "output_dir": str(tmp_path / "out"),
    })
    result = run(cfg)
    trained = result["model"]
    assert isinstance(trained, S4D)
    m = result["metrics"]
    for k in ("id/conv/rmse", "id/div/rmse", "id/div/n_diverged", "id/conv/n_converged",
              "id/stability_agreement"):
        assert math.isfinite(m[k]), k
    assert not {"fit/s_trained", "fit/s_gain"} & set(result["final"])
    out = result["out_dir"]
    assert len(json.load(open(f"{out}/results.json"))["history"]) == 2
    figs = {p.relative_to(next((tmp_path / "out").iterdir()) / "evaluation" / "id").as_posix()
            for p in (tmp_path / "out").rglob("evaluation/id/**/*.png")}
    assert figs == {"test_trajectories/predictions_conv.png",
                    "test_trajectories/predictions_div.png",
                    "test_trajectories/zoom_conv.png", "test_trajectories/zoom_div.png",
                    "test_trajectories/outputs_zero_input_tail.png", "violation/sweeps.png"}
    reloaded, _, _ = load_model(f"{out}/model.pt")
    u = torch.randn(2, 30, 1, dtype=torch.float64)
    with torch.no_grad():
        assert torch.allclose(reloaded(u), trained(u))
