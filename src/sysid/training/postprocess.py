"""Post-processing: the largest regional certificate of the trained matrices.

Training ends with *a* certificate, not necessarily the largest one for the trained matrices
θ = (A, B, B2, C2, D21): the barrier of the interior-point method only ever pushes s down,
and the direct parametrization ties the certificate to the trained s. MaxS keeps θ and α
fixed and maximizes s over the certificate variables: for the direct parametrization
(:meth:`sysid.optimization.LurePlant.max_s_unit_ball`, the LMIs of the regional ISS theorem)
Λ and N = ΛH with the invariant set fixed to the unit ball (X = I), so a gain in s enlarges
the input map at every state; for the interior-point model
(:meth:`sysid.optimization.LurePlant.max_s`) also its P. The model and its predictions do not
change; the evaluation
reports the post-processed certificate (``certificate/*``). Logged here:

* ``fit/s_trained`` -- the s that training ended with;
* ``fit/s_gain`` -- s after MaxS / ``fit/s_trained``: 1 if the trained certificate was
  already the largest one MaxS finds, e.g. 4.8 if MaxS certifies 4.8 times larger inputs.
"""

from __future__ import annotations

import logging
import math
from typing import Dict

from ..optimization.sdp import EPS

logger = logging.getLogger(__name__)


def maximize_certificate(model) -> Dict[str, float]:
    """Run MaxS on a model with a regional certificate (interior point or direct
    parametrization) and return ``fit/s_trained`` and ``fit/s_gain``; ``{}`` for other
    models."""
    cert = model.certificate() if hasattr(model, "certificate") else None
    if cert is None or not cert.regional or not hasattr(model, "maximize_s"):
        return {}
    s_trained = cert.s
    if model.maximize_s() is None:
        logger.info("post-training MaxS found no larger certificate; keeping s = %.4g",
                    s_trained)
    else:
        if hasattr(model, "check_constraints") and not model.check_constraints():
            raise RuntimeError("post-training MaxS certificate fails the LMI check")
        s_max = model.certificate().s
        logger.info("post-training MaxS: s %.4g -> %.4g (x %.3g)", s_trained, s_max,
                    s_max / s_trained)
        if s_max > 0.5 / math.sqrt(EPS):  # the LMI margins cap s at 1/√EPS (ŝ ≥ EPS)
            logger.warning("MaxS reached the solver bound s ≈ 1/√%g: the trained matrices "
                           "satisfy the global sector condition (s is unbounded)", EPS)
    return {"fit/s_trained": s_trained, "fit/s_gain": model.certificate().s / s_trained}
