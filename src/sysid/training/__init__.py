"""Training: shared loop, interior-point method, initialization, run pipeline."""

from .init import bootstrap, esn_init, identity_init
from .interior_point import InteriorPoint
from .pipeline import initialize, run
from .postprocess import maximize_certificate
from .trainer import Tracker, fit, size_penalty, validate

__all__ = [
    "run", "fit", "validate", "initialize", "Tracker", "InteriorPoint",
    "identity_init", "bootstrap", "esn_init", "size_penalty", "maximize_certificate",
]
