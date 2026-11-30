"""Plotting must never abort a training run on non-finite predictions.

A diverged model can hand predictions_figure Inf/NaN trajectories. Older
matplotlib then crashes in the tick locator on non-finite axis limits
(MaxNLocator._raw_ticks). These tests pin the guard: non-finite inputs are
masked and every axis ends up with finite limits.
"""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sysid.evaluation.plots import (  # noqa: E402
    _ensure_finite_axis_limits,
    _mask_nonfinite,
    predictions_figure,
)


def test_mask_nonfinite_replaces_inf_and_nan():
    arr = np.array([1.0, np.inf, -np.inf, np.nan, 2.0])
    out = _mask_nonfinite(arr)
    assert np.array_equal(np.isnan(out), [False, True, True, True, False])
    assert out[0] == 1.0 and out[4] == 2.0


def test_ensure_finite_axis_limits_fixes_empty_axis():
    fig, ax = plt.subplots()
    # An axis with only non-finite data has no finite dataLim.
    ax.plot([np.inf, np.nan, np.inf])
    _ensure_finite_axis_limits([ax], default=(-1.0, 1.0))
    assert np.isfinite(ax.get_xlim()).all()
    assert np.isfinite(ax.get_ylim()).all()
    plt.close(fig)


def test_ensure_finite_axis_limits_leaves_good_axis():
    fig, ax = plt.subplots()
    ax.plot([0.0, 1.0, 4.0])
    _ensure_finite_axis_limits([ax])
    # A populated axis keeps its autoscaled (finite) limits, not the default.
    assert np.isfinite(ax.get_ylim()).all()
    assert ax.get_ylim() != (-1.0, 1.0)
    plt.close(fig)


def _lists(arr):
    return [a for a in arr]


@pytest.mark.parametrize("bad", [np.inf, np.nan])
def test_predictions_figure_survives_nonfinite(bad):
    """Mixed finite / all-Inf / all-NaN samples must not raise, and every
    axis must end up with finite limits."""
    n, T = 3, 40
    y_hat = np.random.randn(n, T, 1)
    y_hat[0] = bad          # one fully non-finite predicted trajectory
    y = np.random.randn(n, T, 1)
    u = np.random.randn(n, T, 1)
    u[1] = bad              # one fully non-finite input
    fig = predictions_figure(_lists(u), _lists(y), _lists(y_hat), [0, 1, 2], washout=5,
                             y_bar=1.0)
    for ax in fig.axes:
        assert np.isfinite(ax.get_xlim()).all(), "non-finite xlim survived"
        assert np.isfinite(ax.get_ylim()).all(), "non-finite ylim survived"
    plt.close(fig)


def test_predictions_figure_layout_and_ragged_trajectories(tmp_path):
    """One row per selected trajectory (output, input); trajectories may differ in length."""
    u = [np.zeros((30, 1)), np.ones((12, 1))]
    y = [np.sin(np.arange(30.0))[:, None], np.cos(np.arange(12.0))[:, None]]
    y_hat = [np.full((30, 1), np.inf), 0.5 * y[1]]
    fig = predictions_figure(u, y, y_hat, [0, 1])
    assert len(fig.axes) == 4
    out = tmp_path / "pred.png"
    fig.savefig(out)
    assert out.exists()
    plt.close(fig)
