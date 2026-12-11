"""Evaluation metrics for system identification."""

from typing import Dict

import numpy as np


def compute_metrics(
    e_hat: np.ndarray,
    e: np.ndarray,
    output_scale: float = None,
) -> Dict[str, float]:
    """
    Compute various evaluation metrics on the samples with a finite target.

    Args:
        e_hat: Predicted output values (NaN where the target is NaN, e.g. padding)
        e: Output (target) values (may contain NaN for invalid regions)
        output_scale: Denominator for NRMSE. When provided (e.g. training-data
            std or range), NRMSE is scale-invariant across train/test splits.
            When None, falls back to the test-data range (max - min).

    Returns:
        Dictionary of metrics. A prediction that is not finite where the target is (the
        rollout left the floats) makes every error ∞ (r2 -∞) instead of being skipped.
    """
    valid = np.isfinite(e)

    if not valid.any():
        # No valid values to compute metrics on
        return {
            "mse": float('nan'),
            "rmse": float('nan'),
            "mae": float('nan'),
            "r2": float('nan'),
            "nrmse": float('nan'),
            "max_error": float('nan'),
        }

    e_hat_valid = e_hat[valid]
    e_valid = e[valid]
    if not np.isfinite(e_hat_valid).all():
        inf = float("inf")
        return {"mse": inf, "rmse": inf, "mae": inf, "r2": -inf, "nrmse": inf,
                "max_error": inf}

    # Mean Squared Error
    mse = np.mean((e_hat_valid - e_valid) ** 2)

    # Root Mean Squared Error
    rmse = np.sqrt(mse)

    # Mean Absolute Error
    mae = np.mean(np.abs(e_hat_valid - e_valid))

    # R-squared score
    ss_res = np.sum((e_valid - e_hat_valid) ** 2)
    ss_tot = np.sum((e_valid - np.mean(e_valid)) ** 2)
    r2 = 1 - (ss_res / (ss_tot + 1e-10))

    # Normalized RMSE (NRMSE) — Ljung, "System Identification: Theory for the User", 2nd ed., 1999
    if output_scale is not None:
        nrmse = rmse / (float(output_scale) + 1e-10)
    else:
        nrmse = rmse / (np.max(e_valid) - np.min(e_valid) + 1e-10)

    # Max error
    max_error = np.max(np.abs(e_hat_valid - e_valid))

    return {
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
        "nrmse": float(nrmse),
        "max_error": float(max_error),
    }


def compute_simulation_metrics(
    e_hat: np.ndarray,  # predicted output
    e: np.ndarray,  # output (target)
    horizon: int = None,
) -> Dict[str, float]:
    """
    Compute metrics for multi-step simulation.

    Args:
        e_hat: Predicted output sequences (n_samples, seq_len, features)
        e: Output (target) sequences
        horizon: Prediction horizon to evaluate (if None, use full sequence)

    Returns:
        Dictionary of metrics per time step
    """
    if horizon is None:
        horizon = e_hat.shape[1]

    metrics_per_step = {}

    for t in range(horizon):
        step_metrics = compute_metrics(
            e_hat[:, t, :],
            e[:, t, :],
        )
        for key, value in step_metrics.items():
            if key not in metrics_per_step:
                metrics_per_step[key] = []
            metrics_per_step[key].append(value)

    # Average metrics
    avg_metrics = {f"{key}_avg": np.mean(values) for key, values in metrics_per_step.items()}

    # Final step metrics
    final_metrics = {f"{key}_final": values[-1] for key, values in metrics_per_step.items()}

    return {**avg_metrics, **final_metrics, "per_step": metrics_per_step}
