"""Tests for the Silverbox benchmark dataset (scripts/prepare_benchmark.py).

The layout the prep script writes is one ``sysid.data.load_dataset`` can read back.
The tests are hermetic: the download is confined to ``load_official_silverbox``, so they
drive ``prepare_dataset`` with synthetic records instead of fetching 6 MB from Google Drive.
Training the arms on such data is covered by ``tests/test_training.py``.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


REPO_PY = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_PY / "scripts"

def _load_script_module(name: str, path: Path):
    """Import a scripts/ module by file path without mutating sys.path.

    Same rationale as tests/test_sweep_smoke.py: scripts/ modules have generic
    names, so a persistent sys.path entry would shadow real imports.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare_benchmark = _load_script_module(
    "prepare_benchmark", SCRIPTS / "prepare_benchmark.py"
)


# --------------------------------------------------------------------------
# synthetic stand-in for the real records
# --------------------------------------------------------------------------
def _lure_record(n_steps: int, seed: int, amplitude: float = 0.02):
    """A stable 2nd-order Lur'e record shaped like the Silverbox.

    The Silverbox is a 2nd-order LTI system with a static nonlinearity in
    feedback; this is the same structure with a dead zone instead of a cubic,
    so the CRNN's model class actually contains the data-generating system and
    a 2-epoch run is well behaved.
    """
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(n_steps) * amplitude
    x1 = np.zeros(n_steps)
    x2 = np.zeros(n_steps)
    for k in range(n_steps - 1):
        w = np.sign(x1[k]) * max(abs(x1[k]) - 0.05, 0.0)  # dead zone
        x1[k + 1] = 0.95 * x1[k] + 0.05 * x2[k]
        x2[k + 1] = -0.05 * x1[k] + 0.92 * x2[k] + 0.5 * u[k] - 0.1 * w
    return u.reshape(-1, 1), x1.reshape(-1, 1)


def _synthetic_records(n_train_val=4000, n_test=1200):
    """(train_records, test_records) in the shape `prepare` expects."""
    from sysid.data.benchmark_registry import Record

    train = [Record("multisine_train", *_lure_record(n_train_val, seed=0))]
    tests = [
        Record("multisine", *_lure_record(n_test, seed=1)),
        # The real arrow record extrapolates past the training amplitude; mirror
        # that here, including its different length, so the ragged-test rule is
        # exercised.
        Record("arrow", *_lure_record(n_test + 300, seed=2, amplitude=0.05)),
        Record("arrow_no_extrapolation", *_lure_record(n_test, seed=3, amplitude=0.015)),
    ]
    return train, tests


@pytest.fixture(scope="module")
def prepared_dir(tmp_path_factory):
    """A full prepared Silverbox layout built from synthetic records.

    Goes through the generic adapter (`scripts/prepare_benchmark.py`), which
    replaced the per-benchmark prep scripts. The arms below are what this file
    is really for: they check that a CRNN trains end to end on this layout.
    """
    from sysid.data.benchmark_registry import get

    out = tmp_path_factory.mktemp("silverbox") / "id"
    train, tests = _synthetic_records()
    prepare_benchmark.prepare(
        get("Silverbox"), out, train, tests, 1 / 610.35,
        val_fraction=0.2, test_record="multisine",
    )
    return out


# --------------------------------------------------------------------------
# CSV writing
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# the prepared layout
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# the three model arms, end to end
# --------------------------------------------------------------------------
def _silverbox_is_cached() -> bool:
    """True iff nonlinear_benchmarks already holds the Silverbox .mat locally.

    Gating on the cache rather than on a marker keeps this test honest in both
    directions: it runs (offline, in ~1 s) on any machine that has prepared the
    dataset, and skips instead of pulling 6 MB from Google Drive on a fresh
    checkout or a CI runner.
    """
    if importlib.util.find_spec("nonlinear_benchmarks") is None:
        return False
    from nonlinear_benchmarks.utilities import get_tmp_benchmark_directory

    cache = Path(get_tmp_benchmark_directory()) / "Silverbox" / "SilverboxFiles"
    return (cache / "SNLS80mV.mat").exists()


@pytest.mark.skipif(
    not _silverbox_is_cached(),
    reason="Silverbox not in the nonlinear_benchmarks cache; "
           "run scripts/prepare_benchmark.py once to fetch it",
)
@pytest.mark.benchmark_data
def test_official_split_shapes_are_the_documented_ones():
    """Pins the package's split against what the configs and docstring assume.

    The only test that would notice nonlinear_benchmarks changing the split out
    from under the prepared dataset — every published Silverbox number depends
    on these exact index ranges.
    """
    from sysid.data.benchmark_registry import REGISTRY

    try:
        train, test, ts = REGISTRY["Silverbox"].fetch()
    except Exception as exc:  # not cached / no network
        pytest.skip(f"Silverbox unavailable: {exc}")

    by_name = {r.name: r for r in test}
    u_tv = train[0].u
    assert len(u_tv) == 65062, "train_val block changed"
    assert len(by_name["multisine"].u) == 21688
    assert len(by_name["arrow"].u) == 40475
    assert len(by_name["arrow_no_extrapolation"].u) == 32000
    assert ts == pytest.approx(1 / 610.35)
    # The naming assumption the package's own .name attributes get wrong:
    # test[1] is the arrow record, and it extrapolates past the training range.
    assert np.abs(by_name["arrow"].u).max() > np.abs(u_tv).max()
    assert np.abs(by_name["arrow_no_extrapolation"].u).max() <= np.abs(u_tv).max()
