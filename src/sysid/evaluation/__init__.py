"""Evaluation: accuracy, divergence counts, violation sweeps and the comparison figures."""

from .metrics import compute_metrics
from .report import accuracy, evaluate_all, evaluate_model
from .stability import Sweep, divergence_counts, rollout, violation_sweeps, with_zero_tail
from .true_dynamics import TrueDynamicsSpec, get_true_dynamics, list_true_dynamics

__all__ = [
    "compute_metrics", "accuracy", "evaluate_model", "evaluate_all",
    "divergence_counts", "violation_sweeps", "Sweep", "rollout", "with_zero_tail",
    "TrueDynamicsSpec", "get_true_dynamics", "list_true_dynamics",
]
