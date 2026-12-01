"""Identity initialization of the direct parametrization: the interior-point start, via Γ⁻¹."""

import numpy as np
import pytest
import torch

from sysid.models import DirectDRN, LmiDRN, build_model, certificate_margins
from sysid.training import initialize
from sysid.training.pipeline import seed_everything

from tests.helpers import make_lure_dataset
from tests.solver_utils import mosek_available
from tests.test_interior_point import _cfg, _setup

pytestmark = pytest.mark.skipif(not mosek_available(), reason="MOSEK not available/licensed")


def test_same_seed_gives_the_interior_point_initial_model(tmp_path):
    root = make_lure_dataset(tmp_path / "ds")
    cfg_ip, data, norm, lmi = _setup(root)
    initialize(lmi, cfg_ip, data, norm)
    cfg = _cfg(root, method="direct")
    seed_everything(cfg.seed)
    model = build_model(cfg, 1, 1, 1.0)
    assert isinstance(lmi, LmiDRN) and isinstance(model, DirectDRN)
    info = initialize(model, cfg, data, norm)

    # the same input-output map as the interior-point model after its initialization
    u = torch.randn(3, 200, 1, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    with torch.no_grad():
        torch.testing.assert_close(model(u), lmi(u), rtol=1e-9, atol=1e-10)
    assert info["gamma_inverse_error"] < 1e-10

    # an interior certificate of the same matrices: s below the largest one, X = I
    assert info["s"] == pytest.approx(0.9 * info["s_max"])
    assert float(model.s) == pytest.approx(info["s"])
    assert float(model.alpha) == pytest.approx(float(lmi.alpha))
    cert = model.certificate()
    np.testing.assert_allclose(cert.X, np.eye(2))
    mats = {k: v.detach().numpy() for k, v in model.matrices().items()}
    mg = certificate_margins(*(mats[k] for k in ("A", "B", "B2", "C2", "D21", "Lam", "H")),
                             alpha=float(model.alpha), s=float(model.s))
    assert mg["max_eig_F"] < 0 and mg["max_h_norm"] < 1


def test_identity_init_leaves_the_global_rng_alone(tmp_path):
    root = make_lure_dataset(tmp_path / "ds")
    cfg_ip, data, norm, _ = _setup(root)
    cfg = _cfg(root, method="direct")
    seed_everything(cfg.seed)
    model = build_model(cfg, 1, 1, 1.0)
    state = torch.get_rng_state()
    initialize(model, cfg, data, norm)
    assert torch.equal(torch.get_rng_state(), state)
