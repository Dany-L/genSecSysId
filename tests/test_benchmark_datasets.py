"""Tests for the Cascaded Tanks and F-16 benchmark preparation.

Three things are pinned here:

1. ``sysid.data.benchmark_prep`` writes a layout ``load_split_data`` can read
   back — in particular the uniform-row-count rule that ``np.stack`` imposes on
   every split, which is easy to break and fails far from its cause.
2. The F-16 keeps ALL THREE accelerometers in the CSV, so switching between one
   and three outputs is a config edit rather than a re-preparation, and the
   metadata records that the split is not an official one.
3. The shipped configs in ``genSecSysId-Data/configs`` load without dropping
   keys and carry the settings their datasets actually need. Unknown YAML keys
   are dropped with only a warning, so a renamed field silently turns a setting
   into a no-op.

The downloads are confined to the scripts' ``load_*`` functions, so everything
here drives ``prepare_dataset`` with synthetic records instead of fetching
7 MB (tanks) or 148 MB (F-16).
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sysid.data import benchmark_prep as bp

REPO_PY = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_PY / "scripts"
SHIPPED_CONFIG_DIR = Path("~/genSecSysId-Data/configs").expanduser()


def _load_script_module(name: str, path: Path):
    """Import a scripts/ module by file path without mutating sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── shared helpers ────────────────────────────────────────────────────────────
class TestBenchmarkPrepHelpers:
    def test_as_2d_promotes_and_checks_width(self):
        assert bp.as_2d(np.arange(10.0), "u").shape == (10, 1)
        assert bp.as_2d(np.zeros((10, 3)), "y", n_cols=3).shape == (10, 3)
        with pytest.raises(ValueError, match="expected 1 column"):
            bp.as_2d(np.zeros((10, 3)), "y", n_cols=1)

    def test_split_is_contiguous_and_lossless(self):
        u = np.arange(1000, dtype=float).reshape(-1, 1)
        u_tr, y_tr, u_va, y_va = bp.split_train_val(u, u * 2.0, val_fraction=0.2)
        assert len(u_tr) == 800 and len(u_va) == 200
        # Validation is the TAIL, never shuffled: overlapping windows of one
        # record would otherwise leak validation dynamics into training.
        np.testing.assert_array_equal(np.concatenate([u_tr, u_va]), u)
        np.testing.assert_array_equal(u_va[0], [800.0])
        np.testing.assert_array_equal(y_tr, u_tr * 2.0)

    @pytest.mark.parametrize("frac", [0.0, 1.0, -0.1, 1.5])
    def test_split_rejects_degenerate_fractions(self, frac):
        with pytest.raises(ValueError):
            bp.split_train_val(np.zeros(100), np.zeros(100), frac)

    def test_write_split_multi_output_columns(self, tmp_path):
        u = np.arange(20.0).reshape(-1, 1)
        y = np.stack([u[:, 0], u[:, 0] * 2, u[:, 0] * 3], axis=1)
        bp.write_split(tmp_path, u, y, ["u"], ["y1", "y2", "y3"], stem="rec")
        df = pd.read_csv(tmp_path / "rec.csv")
        assert list(df.columns) == ["u", "y1", "y2", "y3"]
        np.testing.assert_array_equal(df["y3"].to_numpy(), u[:, 0] * 3)

    def test_write_split_chunks_are_uniform_and_drop_the_remainder(self, tmp_path):
        u = np.arange(250.0).reshape(-1, 1)
        paths = bp.write_split(tmp_path, u, u, ["u"], ["y"], subsequence_length=100)
        # 250 // 100 == 2; the 50-sample tail is dropped rather than written
        # short, because load_split_data np.stacks a folder.
        assert len(paths) == 2
        assert {len(pd.read_csv(p)) for p in paths} == {100}

    def test_write_split_rejects_oversized_subsequence(self, tmp_path):
        with pytest.raises(ValueError, match="exceeds the 50-sample record"):
            bp.write_split(tmp_path, np.zeros((50, 1)), np.zeros((50, 1)),
                           ["u"], ["y"], subsequence_length=100)

    def test_record_stats_is_per_channel(self):
        y = np.stack([np.full(10, 1.0), np.full(10, -5.0)], axis=1)
        stats = bp.record_stats(np.zeros((10, 1)), y)
        assert stats["n_samples"] == 10
        assert stats["y_abs_max"] == [1.0, 5.0]


# ── Cascaded Tanks ────────────────────────────────────────────────────────────


# ── F-16 ──────────────────────────────────────────────────────────────────────
