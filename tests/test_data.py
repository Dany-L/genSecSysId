"""Data loading, batching, normalization."""

import json

import numpy as np
import pytest
import torch

from sysid.data import (Normalizer, Trajectories, load_dataset, load_split, masked_mse,
                        max_input_norm, pad, relative_mse, windows)

from tests.helpers import make_dataset


def test_load_dataset_with_and_without_div(tmp_path):
    root = make_dataset(tmp_path / "ds")
    data = load_dataset(str(root), ["u"], ["q"], diverging=True)
    assert len(data["train"].conv) == 4 and len(data["train"].div) == 3
    assert data["train"].conv.u[0].shape == (120, 1)
    assert [len(a) for a in data["train"].div.u] == [15, 40, 27]
    no_div = load_dataset(str(root), ["u"], ["q", "q_dot"], diverging=False)
    assert len(no_div["test"].div) == 0 and no_div["test"].conv.y[0].shape == (120, 2)


def test_missing_div_folder_raises_unless_optional(tmp_path):
    root = make_dataset(tmp_path / "ds", with_div=False)
    with pytest.raises(FileNotFoundError):
        load_dataset(str(root), ["u"], ["q"], diverging=True)
    assert len(load_split(root, "test", ["u"], ["q"], diverging=None).div) == 0
    with_div = make_dataset(tmp_path / "ds2")
    assert len(load_split(with_div, "test", ["u"], ["q"], diverging=None).div) == 3


def test_windows_and_pad():
    traj = Trajectories([np.arange(10.0)[:, None], np.arange(4.0)[:, None]],
                        [np.arange(10.0)[:, None], np.arange(4.0)[:, None]])
    w = windows(traj, length=4, stride=3)
    assert [a[0, 0] for a in w.u] == [0, 3, 6, 0]
    assert windows(traj, None, None) is traj
    u, y = pad(traj)
    assert u.shape == (2, 10, 1) and u.dtype == torch.float64
    assert torch.isnan(y[1, 4:]).all() and (u[1, 4:] == 0).all()
    assert pad(traj, length=15)[0].shape == (2, 15, 1)


def test_masked_mse_ignores_nan_targets():
    pred = torch.tensor([[1.0, 2.0, 100.0]])
    target = torch.tensor([[0.0, 2.0, float("nan")]])
    assert float(masked_mse(pred, target)) == 0.5


@pytest.mark.parametrize("method", ["scale_only", "standard", "none"])
def test_normalizer_roundtrip(method):
    rng = np.random.default_rng(0)
    traj = Trajectories([rng.normal(2, 3, (50, 2))], [rng.normal(-1, 5, (50, 1))])
    n = Normalizer(method).fit(traj)
    y = traj.y[0]
    assert np.allclose(n.y_inverse(n.y(y)), y)
    assert np.allclose(n.u_inverse(n.u(traj.u[0])), traj.u[0])
    n2 = Normalizer.from_state_dict(n.state_dict())
    assert np.allclose(n2.u(traj.u[0]), n.u(traj.u[0]))
    if method == "scale_only":
        assert np.allclose(n.apply(traj).u[0].std(0), 1.0) and n.u(np.zeros(2)).sum() == 0


def test_legacy_normalizer_json(tmp_path):
    path = tmp_path / "normalizer.json"
    path.write_text(json.dumps({"method": "scale_only", "feature_range": [-1, 1],
                                "is_fitted": True, "input_std": [[[0.19]]],
                                "output_std": [[[0.14]]]}))
    n = Normalizer.from_legacy_json(path)
    assert np.allclose(n.u(np.array([[0.38]])), 2.0) and np.allclose(n.y_inverse(1.0), 0.14)
    path.write_text(json.dumps({"method": "minmax"}))
    with pytest.raises(ValueError, match="minmax"):
        Normalizer.from_legacy_json(path)


def test_max_input_norm():
    traj = Trajectories([np.array([[3.0, 4.0], [0.0, 1.0]])], [np.zeros((2, 1))])
    assert max_input_norm(traj) == 5.0


def test_relative_mse_is_scale_free_and_per_trajectory():
    target = torch.tensor([[[1.0], [2.0], [float("nan")]], [[10.0], [20.0], [40.0]]])
    pred = torch.tensor([[[1.0], [1.0], [123.0]], [[10.0], [20.0], [0.0]]])
    # traj 0: 1/5, traj 1: 1600/2100; padded step of traj 0 ignored
    expected = 0.5 * (1 / 5 + 1600 / 2100)
    assert torch.isclose(relative_mse(pred, target), torch.tensor(expected))
    assert torch.isclose(relative_mse(1e3 * pred, 1e3 * target), torch.tensor(expected))
    assert float(relative_mse(target.nan_to_num(), target)) == 0.0


def test_relative_mse_gradient_ignores_nonfinite_padding():
    pred = torch.tensor([[[1.0], [float("inf")]]], requires_grad=True)
    target = torch.tensor([[[2.0], [float("nan")]]])
    relative_mse(pred, target).backward()
    assert torch.isfinite(pred.grad).all() and pred.grad[0, 1, 0] == 0
