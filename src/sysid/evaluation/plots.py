"""Figures: safe sets, state trajectories, predictions, and the evaluation figures.

:func:`phase_plane_figure` / :func:`time_series_figure` are the comparison figures of the
evaluation: a few converging (green) and diverging (red) test inputs, cut to ``N`` steps and
followed by a zero-input tail, with the certified sets of a regional model.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

_LINESTYLE_TOKENS = ("--", "-.", ":", "-")


def _fmt_to_line_kwargs(fmt: str) -> dict:
    """Split a matplotlib format string such as ``"r--"`` into line keywords.

    ``axvline``/``axhline`` take no format string, so the ``nx == 1`` branch of
    :func:`plot_polytope` has to hand them ``color=`` / ``linestyle=`` instead.
    Markers in the format string are ignored (a band has no data points).
    """
    kwargs = {}
    rest = fmt or ""
    for ls in _LINESTYLE_TOKENS:
        if ls in rest:
            kwargs["linestyle"] = ls
            rest = rest.replace(ls, "", 1)
            break
    for ch in rest:
        if ch in "bgrcmykw":
            kwargs["color"] = ch
            break
    return kwargs


def _check_orientation(orientation: str) -> None:
    if orientation not in ("vertical", "horizontal"):
        raise ValueError(
            f"orientation must be 'vertical' or 'horizontal', got {orientation!r}."
        )


def _plot_band(
    ax,
    r: float,
    fill: bool,
    linetype: str,
    name: str,
    orientation: str,
    facecolor,
    edgecolor: str,
) -> None:
    """Draw the scalar region ``|x| <= r`` as a band or its two boundaries.

    This is what both safe sets degenerate to when ``nx == 1``: the polytope
    ``||H x||_inf <= 1`` and the ellipse ``(1/s^2) x^T X x <= 1`` are then both
    intervals around the origin.
    """
    span = ax.axhspan if orientation == "horizontal" else ax.axvspan
    line = ax.axhline if orientation == "horizontal" else ax.axvline

    if fill:
        span(
            -r,
            r,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=1.5,
            label=name,
            alpha=0.7,
        )
    else:
        line_kwargs = _fmt_to_line_kwargs(linetype)
        line(-r, label=name, linewidth=1.5, **line_kwargs)
        line(r, linewidth=1.5, **line_kwargs)


def plot_polytope(
    ax,
    H: np.array,
    fill: bool = True,
    linetype: str = "r--",
    name: str = r"$\|Hx\|_\infty \leq 1$",
    orientation: str = "horizontal",
):
    """Draw the region ``{x : ||H x||_inf <= 1}`` onto ``ax``.

    Args:
        ax: Matplotlib axis to draw on.
        H: Coupling matrix ``(m, nx)``. Only ``nx in (1, 2)`` can be drawn:
            ``nx == 2`` gives a polygon, ``nx == 1`` degenerates to the interval
            ``|x| <= 1 / max_i |h_i|``, drawn as a band / pair of lines.
        fill: Fill the region (``True``) or only draw its boundary (``False``).
        linetype: Matplotlib format string used for the boundary when
            ``fill=False``.
        name: Legend label.
        orientation: ``nx == 1`` only. A scalar state is plotted against time
            (see :func:`plot_state_trajectory`), so it sits on the y-axis and
            the band is ``"horizontal"`` by default. Pass ``"vertical"`` when
            the state is on the x-axis instead.
    """
    _check_orientation(orientation)

    if H.shape[1] == 1:
        # nx == 1: every row constraint |h_i x| <= 1 collapses into the single
        # interval |x| <= 1 / max_i |h_i| -- a band, not a polygon.
        h_max = float(np.max(np.abs(H))) if np.size(H) else 0.0
        if h_max <= 1e-12:
            logging.getLogger(__name__).warning(
                "H is (numerically) zero, the region ||Hx||_infty <= 1 is unbounded."
            )
            return
        _plot_band(
            ax, 1.0 / h_max, fill, linetype, name, orientation,
            facecolor=[0.8, 0.9, 1.0], edgecolor="r",
        )

    elif H.shape[1] == 2:
        try:
            # Each row of H defines constraints: -1 <= H_i @ x <= 1
            # This gives us 2*m linear inequalities defining a polytope
            # We'll compute the vertices of this polytope

            m = H.shape[0]
            # Create inequality matrix: A @ x <= b
            # For each row h_i of H: h_i @ x <= 1 and -h_i @ x <= 1
            A = np.vstack([H, -H])  # Shape: (2m, 2)
            b = np.ones(2 * m)

            # Find vertices by solving for intersections of constraint boundaries
            # A vertex occurs where 2 constraints are active (since we're in 2D)
            vertices = []

            for i in range(2 * m):
                for j in range(i + 1, 2 * m):
                    # Solve system where constraints i and j are active (equality)
                    M = np.array([A[i], A[j]])
                    b_eq = np.array([b[i], b[j]])

                    # Check if system is solvable (constraints not parallel)
                    if np.abs(np.linalg.det(M)) > 1e-10:
                        vertex = np.linalg.solve(M, b_eq)

                        # Check if vertex satisfies ALL constraints
                        if np.all(A @ vertex <= b + 1e-9):  # Small tolerance for numerical errors
                            vertices.append(vertex)

            if len(vertices) > 0:
                # Remove duplicates
                vertices = np.array(vertices)
                vertices = np.unique(vertices, axis=0)

                # Sort vertices by angle to get proper polygon order
                center = np.mean(vertices, axis=0)
                angles = np.arctan2(vertices[:, 1] - center[1], vertices[:, 0] - center[0])
                sorted_indices = np.argsort(angles)
                V = vertices[sorted_indices]

                # Plot filled polytope or just edges
                if fill:
                    ax.fill(
                        V[:, 0],
                        V[:, 1],
                        color=[0.8, 0.9, 1.0],
                        edgecolor="r",
                        linewidth=1.5,
                        label=name,
                        alpha=0.7,
                    )
                else:
                    # Close the polygon by adding first vertex at the end
                    V_closed = np.vstack([V, V[0]])
                    ax.plot(V_closed[:, 0], V_closed[:, 1], linetype, label=name, linewidth=1.5)
            else:
                logging.getLogger(__name__).warning(
                    "No vertices found for ||Hx||_infty <= 1 polytope."
                )

        except Exception as e:
            logging.getLogger(__name__).warning(f"Failed to plot ||Hx||_infty polytope: {e}")
    else:
        logging.getLogger(__name__).warning(
            f"H has {H.shape[1]} columns, cannot plot (need 1 or 2 columns)."
        )


def plot_ellipse(
    ax,
    X: np.array,
    s: float,
    linetype: str = "b--",
    name: str = r"$\frac{1}{s^2} x^T X x \leq 1$",
    fill: bool = False,
    orientation: str = "horizontal",
):
    """Draw the ellipse ``{x : (1/s^2) x^T X x <= 1}`` onto ``ax``.

    Args:
        ax: Matplotlib axis to draw on.
        X: Inverse Lyapunov matrix ``(nx, nx)``. Only ``nx in (1, 2)`` can be
            drawn: ``nx == 2`` gives the ellipse, ``nx == 1`` degenerates to the
            interval ``|x| <= s / sqrt(X)``, drawn as a band / pair of lines.
        s: Sector bound.
        linetype: Matplotlib format string used when ``fill=False``.
        name: Legend label.
        fill: Fill the region (``True``) or only draw its boundary (``False``).
        orientation: ``nx == 1`` only, see :func:`plot_polytope`.
    """
    _check_orientation(orientation)

    X = np.asarray(X)
    s_val = float(np.ravel(s)[0])

    if X.shape[0] == 1:
        # nx == 1: (1/s^2) x X x <= 1 is the interval |x| <= s / sqrt(X).
        x_val = float(np.ravel(X)[0])
        if x_val <= 0.0:
            logging.getLogger(__name__).warning(
                f"X = {x_val} is not positive definite, cannot plot the ellipse."
            )
            return
        _plot_band(
            ax, s_val / np.sqrt(x_val), fill, linetype, name, orientation,
            facecolor=[1.0, 0.8, 0.8], edgecolor="b",
        )
        return

    if X.shape[0] != 2:
        logging.getLogger(__name__).warning(
            f"X is {X.shape[0]}x{X.shape[0]}, cannot plot (need 1 or 2 states)."
        )
        return

    theta = np.linspace(0, 2 * np.pi, 100)
    circle = np.array([np.cos(theta), np.sin(theta)])
    # map unit circle through ellipse transform
    L = np.linalg.cholesky(1 / s_val**2 * X)
    X_half_inv = np.linalg.inv(L.T)
    ellipse = X_half_inv @ circle

    if fill:
        ax.fill(
            ellipse[0, :],
            ellipse[1, :],
            color=[1.0, 0.8, 0.8],
            edgecolor="b",
            linewidth=1.5,
            label=name,
            alpha=0.7,
        )
    else:
        ax.plot(ellipse[0, :], ellipse[1, :], linetype, linewidth=2, label=name)


def plot_state_trajectory(
    ax,
    x: np.ndarray,
    color: str = "C0",
    marker: Optional[str] = None,
    linewidth: float = 2.0,
    alpha: float = 0.5,
    markersize: float = 4.0,
    label: Optional[str] = None,
) -> None:
    """Draw one state trajectory ``x`` of shape ``(T, nx)``.

    ``nx == 2`` gives the usual phase plane (``x1`` on the x-axis, ``x2`` on the
    y-axis). ``nx == 1`` has no phase plane, so the scalar state is drawn over
    the time step ``k`` — which puts it on the y-axis, matching the default
    ``orientation="horizontal"`` of :func:`plot_polytope` / :func:`plot_ellipse`
    so the safe set overlays correctly in both cases.

    Args:
        ax: Matplotlib axis to draw on.
        x: State trajectory ``(T, nx)`` (a single trajectory, no batch axis).
        color: Line and marker color.
        marker: Optional marker for the initial state (e.g. ``"o"`` / ``"x"``).
        linewidth: Trajectory line width.
        alpha: Trajectory line alpha (the start marker stays opaque).
        markersize: Size of the initial-state marker.
        label: Optional legend label for the trajectory.
    """
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError(f"x must be (T, nx), got shape {x.shape}.")

    # A diverged state trajectory would otherwise poison the axis limits of
    # whatever figure this is drawn onto. See _PLOT_ABS_MAX.
    x = _mask_nonfinite(x)
    nx = x.shape[1]
    if nx == 2:
        x_plot, y_plot = x[:, 0], x[:, 1]
    elif nx == 1:
        x_plot, y_plot = np.arange(x.shape[0]), x[:, 0]
    else:
        logging.getLogger(__name__).warning(
            f"State has {nx} components, cannot plot (need 1 or 2)."
        )
        return

    if marker is not None:
        ax.plot(x_plot[0], y_plot[0], marker, color=color, markersize=markersize)
    ax.plot(x_plot, y_plot, color=color, linewidth=linewidth, alpha=alpha, label=label)


# Magnitude past which a plotted value is treated as diverged and masked away.
#
# Testing ``np.isfinite`` alone is not enough, which is what the earlier version
# of this guard did. A diverged rollout passes through ~1e308 on its way to Inf,
# and those values are *finite*, so they survived the mask. matplotlib then
# autoscaled over them (``_AxesBase._autoscale_view``: ``delta = (x1t - x0t) *
# margin``), that subtraction alone overflowed to Inf, the tick step derived
# from it became Inf, and ``MaxNLocator._raw_ticks`` indexed the resulting empty
# array::
#
#     istep = np.nonzero(steps >= raw_step)[0][0]
#     IndexError: index 0 is out of bounds for axis 0 with size 0
#
# matplotlib 3.8.0 added an ``if any(large_steps)`` fallback, so this only
# crashes on older matplotlib. Pinning the version is NOT a portable fix: 3.8.0
# requires Python >= 3.9, so a Python 3.8 environment can never install it (the
# newest it can hold is 3.7.5, which is unguarded). The masking therefore has to
# happen on our side.
#
# 1e100 sits far above any physical signal in this package and far below the
# ~9e307 where the subtraction overflows, so it clears the failure band with
# room to spare without ever touching real data.
_PLOT_ABS_MAX = 1e100


def _mask_nonfinite(arr: np.ndarray, abs_max: float = _PLOT_ABS_MAX) -> np.ndarray:
    """Return a float copy with non-finite or diverged entries set to NaN.

    matplotlib skips NaN points when drawing and autoscaling, so masking a
    diverged trajectory keeps its finite portion visible instead of letting Inf
    — or a finite-but-astronomical value, see ``_PLOT_ABS_MAX`` — leak into the
    axis limits.
    """
    arr = np.asarray(arr, dtype=float)
    keep = np.isfinite(arr) & (np.abs(arr) <= abs_max)
    return np.where(keep, arr, np.nan)


def _ensure_finite_axis_limits(axes, default: Tuple[float, float] = (-1.0, 1.0)) -> None:
    """Force usable limits on any axis left without plottable data.

    Two failure modes end in the same tick-locator crash: an axis with no finite
    data at all, whose limits come back non-finite; and an axis whose limits are
    each finite but so far apart that matplotlib's own ``x1 - x0`` overflows to
    Inf. The span is therefore computed here — under ``errstate`` so the probe
    itself cannot raise — and checked, rather than trusting the endpoints.

    Plotting must never abort a training run, so such axes are clamped to a
    finite default. Axes that already hold sane data are untouched.
    """
    def _usable(lo, hi) -> bool:
        if not np.isfinite([lo, hi]).all():
            return False
        with np.errstate(over="ignore", invalid="ignore"):
            return bool(np.isfinite(np.float64(hi) - np.float64(lo)))

    for ax in axes:
        x0, y0, x1, y1 = ax.dataLim.extents  # [xmin, ymin, xmax, ymax]
        if not _usable(x0, x1):
            ax.set_xlim(*default)
        if not _usable(y0, y1):
            ax.set_ylim(*default)


def _output_names(ny: int, output_names=None) -> list:
    if output_names is not None and len(output_names) == ny:
        return [str(n) for n in output_names]
    return ["y"] if ny == 1 else [f"y{j + 1}" for j in range(ny)]


def predictions_figure(u, y, y_hat, idx, washout: int = 0, y_bar: Optional[float] = None,
                       y_rest=0.0, title: str = "", output_names=None):
    """Measured (dashed) and predicted (solid) outputs, and the input, of the test
    trajectories ``idx``; one row each, one column per output (each on its own axis), the
    input in the last column; physical units.

    ``u``, ``y``, ``y_hat`` are lists of (T_i, ·) arrays. Each output axis is limited to twice
    the measured range of that output (and ±ȳ of a regional certificate, drawn about
    ``y_rest``, a scalar or one value per output), so a prediction that runs away leaves the
    axis instead of flattening the measurement.
    """
    ny = y[idx[0]].shape[1] if len(idx) else 1
    names = _output_names(ny, output_names)
    rest = np.broadcast_to(np.asarray(y_rest, dtype=float).reshape(-1)[:ny], (ny,))
    width = 14 if ny == 1 else 4.6 * (ny + 1)
    fig, axes = plt.subplots(len(idx), ny + 1, figsize=(width, 2.6 * len(idx)), squeeze=False)
    for row, i in enumerate(idx):
        ax_u = axes[row, ny]
        T = len(y[i])
        k = np.arange(T)
        for ch in range(ny):
            ax_y = axes[row, ch]
            ax_y.plot(k, y[i][:, ch], "k--", linewidth=1.2, label="measured" if row == 0 else None)
            ax_y.plot(k, _mask_nonfinite(y_hat[i][:T, ch]), color=f"C{ch}", linewidth=1.2,
                      label="predicted" if row == 0 else None)
            if washout:
                ax_y.axvline(washout, color="grey", linestyle=":", linewidth=1,
                             label="washout" if row == 0 else None)
            yc = y[i][:, ch]
            top = float(np.nanmax(np.abs(yc - rest[ch]))) if np.isfinite(yc).any() else 1.0
            if y_bar is not None:
                for sign in (1, -1):
                    ax_y.axhline(rest[ch] + sign * y_bar, color="k", linewidth=0.8,
                                 label=r"$\pm\bar{y}$" if row == 0 and sign == 1 else None)
                top = max(top, y_bar)
            ax_y.set_ylim(rest[ch] - 2 * top, rest[ch] + 2 * top)
            ax_y.set_ylabel(f"{names[ch]}  (test #{i})")
            if row == 0 and ny > 1:
                ax_y.set_title(names[ch])
        for ch in range(u[i].shape[1]):
            ax_u.plot(k, u[i][:T, ch], color=f"C{ch}", linewidth=1.0)
        ax_u.set_ylabel("u")
        for ax in axes[row]:
            ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="upper right", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("k")
    fig.suptitle(title)
    _ensure_finite_axis_limits(axes.ravel())
    fig.tight_layout()
    return fig


def zoom_windows(T: int, horizon: int) -> list:
    """Short windows ``(start, stop)`` of a trajectory of length ``T``: its start (the
    transient from the zero initial state), its middle and its end; fewer if ``T`` is short."""
    h = int(max(1, min(horizon, T)))
    if T <= h:
        return [(0, T)]
    if T < 3 * h:
        return [(0, h), (T - h, T)]
    mid = (T - h) // 2
    return [(0, h), (mid, mid + h), (T - h, T)]


def _cut(pred, a: int, b: int):
    """``pred[a:b]`` of a full-length prediction, or the stored window of a dict of windows."""
    return pred[(a, b)] if isinstance(pred, dict) else pred[a:b]


def windows_figure(y, predictions, idx, horizon: int = 400, washout: int = 0,
                   output_names=None, title: str = "", units: str = ""):
    """Short horizons: measured and predicted output on windows at the start, middle and end
    (columns, :func:`zoom_windows`) of the trajectories ``idx``; one row per trajectory and
    output, each output on its own axis.

    ``predictions`` is a list of ``(label, y_hat)`` with ``y_hat[i]`` the (T_i, ny) prediction of
    trajectory ``i`` (or a dict ``{(start, stop): window}``). One entry: the prediction and its
    error (grey), the window RMSE in the title. Several (e.g. the same model during training):
    all predictions, light to dark in list order, the last in red; the title gives the RMSE of
    the first and the last.
    """
    ny = y[idx[0]].shape[1] if len(idx) else 1
    names = _output_names(ny, output_names)
    rows = [(i, ch) for i in idx for ch in range(ny)]
    ncols = max((len(zoom_windows(len(y[i]), horizon)) for i in idx), default=1)
    nrows = max(len(rows), 1)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 2.1 * nrows), squeeze=False)
    several = len(predictions) > 1
    colors = plt.cm.viridis(np.linspace(0.85, 0.15, len(predictions))) if several else None
    for r, (i, ch) in enumerate(rows):
        wins = zoom_windows(len(y[i]), horizon)
        for c in range(ncols):
            ax = axes[r, c]
            if c >= len(wins):
                ax.axis("off")
                continue
            a, b = wins[c]
            k = np.arange(a, b)
            yt = np.asarray(y[i][a:b, ch], dtype=float)
            ax.plot(k, yt, "k--", linewidth=1.1, label="measured")
            errs, pred_range = [], []
            for p, (label, y_hat) in enumerate(predictions):
                yh = np.asarray(_cut(y_hat[i], a, b), dtype=float)[:, ch]
                ok = np.isfinite(yh) & np.isfinite(yt)
                fin = _mask_nonfinite(yh)
                if np.isfinite(fin).any():
                    pred_range += [float(np.nanmin(fin)), float(np.nanmax(fin))]
                errs.append(float(np.sqrt(np.mean((yh[ok] - yt[ok]) ** 2))) if ok.any()
                            else float("nan"))
                if several:
                    last = p == len(predictions) - 1
                    ax.plot(k, _mask_nonfinite(yh), color="C3" if last else colors[p],
                            linewidth=1.3 if last else 0.9, label=label)
                else:
                    ax.plot(k, _mask_nonfinite(yh), color=f"C{ch}", linewidth=1.1, label=label)
                    ax.plot(k, _mask_nonfinite(yh - yt), color="0.55", linewidth=0.8,
                            label="error")
            if a < washout < b:
                ax.axvline(washout, color="grey", linestyle=":", linewidth=1, label="washout")
            if np.isfinite(yt).any():
                # the measured range (a run-away prediction leaves the axis), unless the
                # measurement is flat here (e.g. a record that ends at rest): then the prediction's
                lo, hi = float(np.nanmin(yt)), float(np.nanmax(yt))
                if pred_range and hi - lo < 1e-3 * max(abs(v) for v in pred_range):
                    lo, hi = min(lo, *pred_range), max(hi, *pred_range)
                margin = max(hi - lo, 1e-12) * 0.6
                ax.set_ylim(lo - margin, hi + margin)
            rmse = (f"rmse {errs[0]:.3g}" if not several
                    else f"rmse {errs[0]:.3g} -> {errs[-1]:.3g}")
            ax.set_title(f"k {a}-{b}   {rmse}", fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{names[ch]} (#{i}){' ' + units if units else ''}", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="upper right", fontsize=6)
    fig.suptitle(title)
    _ensure_finite_axis_limits(axes.ravel())
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- evaluation figures


def _rollouts(model, inputs, N: int, padding: int):
    """Drive with the first N steps of each input, then ``padding`` zero steps."""
    from .stability import rollout, with_zero_tail

    u = with_zero_tail([a[:N] for a in inputs], padding)
    y, x = rollout(model, u)
    return y.cpu().numpy(), (None if x is None else x.cpu().numpy())


def phase_plane_figure(model, conv_inputs, div_inputs, N: int = 200, padding: int = 500,
                       n_each: int = 5, title: str = ""):
    """State trajectories of converging (green, o) and diverging (red, x) test inputs.

    A regional certificate adds its invariant ellipse {xᵀXx ≤ 1} and locality polytope
    {|Hx|_∞ ≤ 1}. ``nx == 1`` plots the state over time. Returns ``None`` for models without
    a one- or two-dimensional state (e.g. the LSTM).
    """
    nx = getattr(model, "nx", None)
    if nx not in (1, 2):
        return None
    cert = model.certificate()
    fig, ax = plt.subplots(figsize=(8, 8) if nx == 2 else (10, 4))
    if cert is not None and cert.regional:
        plot_polytope(ax, cert.H, fill=True)
        plot_ellipse(ax, cert.X, 1.0, fill=True, name=r"$x^\top X x \leq 1$")
    extent = []
    for inputs, color, marker in ((conv_inputs, "green", "o"), (div_inputs, "red", "x")):
        if not len(inputs):
            continue
        _, xs = _rollouts(model, inputs[:n_each], N, padding)
        for x in xs:
            plot_state_trajectory(ax, x, color=color, marker=marker)
        if color == "green":
            extent.append(np.nanmax(np.abs(_mask_nonfinite(xs)), axis=(0, 1)))
    if cert is not None and cert.regional:
        extent.append(np.sqrt(np.diag(np.linalg.inv(cert.X))))
    if extent:
        lim = 1.5 * np.max(np.stack(extent), axis=0)
        lim = np.where(np.isfinite(lim) & (lim > 0), lim, 1.0)
        if nx == 2:
            ax.set_xlim(-lim[0], lim[0])
            ax.set_ylim(-lim[1], lim[1])
            ax.set_xlabel(r"$x_1$")
            ax.set_ylabel(r"$x_2$")
        else:
            ax.set_ylim(-lim[0], lim[0])
            ax.set_xlabel("k")
            ax.set_ylabel("x")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    _ensure_finite_axis_limits([ax])
    return fig


def state_trajectories_figure(model, u, x0=None, eps: float = 0.1, lim=None, title: str = ""):
    """State trajectories for inputs ``u`` (batch, T, nu) from ``x0`` (zero if None), in the
    phase plane (``nx == 2``) or over time (``nx == 1``), with the certified sets.

    Colour: the model's verdict at the end (green: ‖x_N‖ ≤ eps, red: diverged). ``lim`` fixes
    the half-width of the axes per state; by default it covers the converged trajectories and
    the certified set. ``None`` for models without a
    one- or two-dimensional state.
    """
    from matplotlib.lines import Line2D

    from .stability import rollout

    nx = getattr(model, "nx", None)
    if nx not in (1, 2):
        return None
    _, x = rollout(model, u, x0)
    xs = x.cpu().numpy()
    norms = np.linalg.norm(xs[:, -1], axis=-1)
    diverged = ~(norms <= eps)
    cert = model.certificate()
    fig, ax = plt.subplots(figsize=(8, 8) if nx == 2 else (10, 4))
    if cert is not None and cert.regional:
        plot_polytope(ax, cert.H, fill=True)
        plot_ellipse(ax, cert.X, 1.0, fill=True, name=r"$x^\top X x \leq 1$")
    for xi, div in zip(xs, diverged):
        plot_state_trajectory(ax, xi, color="red" if div else "green", marker="o")
    if cert is not None and cert.regional:  # outlines again on top of the trajectories
        plot_polytope(ax, cert.H, fill=False, linetype="r-", name="_nolegend_")
        plot_ellipse(ax, cert.X, 1.0, linetype="b-", name="_nolegend_")
    if lim is None:
        extent = [np.nanmax(np.abs(_mask_nonfinite(xs[~diverged])), axis=(0, 1))] \
            if (~diverged).any() else []
        if cert is not None and cert.regional:
            extent.append(np.sqrt(np.diag(np.linalg.inv(cert.X))))
        lim = 1.5 * np.max(np.stack(extent), axis=0) if extent else np.ones(nx)
    lim = np.where(np.isfinite(lim) & (np.asarray(lim) > 0), lim, 1.0)
    if nx == 2:
        ax.set_xlim(-lim[0], lim[0])
        ax.set_ylim(-lim[1], lim[1])
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(r"$x_2$")
    else:
        ax.set_ylim(-lim[0], lim[0])
        ax.set_xlabel("k")
        ax.set_ylabel("x")
    handles = [Line2D([], [], color="green", label="model converges"),
               Line2D([], [], color="red", label="model diverges")]
    ax.legend(handles=handles + ax.get_legend_handles_labels()[0], loc="upper right", fontsize=8)
    ax.set_title(f"{title}: {int(diverged.sum())}/{len(xs)} diverge")
    ax.grid(alpha=0.3)
    _ensure_finite_axis_limits([ax])
    return fig


def time_series_figure(model, normalizer, conv, div, N: int = 200, padding: int = 500,
                       n_each: int = 5, y_bar: Optional[float] = None, title: str = ""):
    """Predicted (solid) and measured (dashed) output of converging (green) and diverging
    (red) test trajectories, physical units; ±ȳ of a regional certificate as dashed lines.

    ``conv`` / ``div`` are normalized :class:`~sysid.data.Trajectories`.
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    ymax = []
    for traj, color in ((conv, "green"), (div, "red")):
        if not len(traj):
            continue
        y_hat, _ = _rollouts(model, traj.u[:n_each], N, padding)
        for i, y in enumerate(traj.y[:n_each]):
            y_phys = normalizer.y_inverse(y[:N])
            ax.plot(_mask_nonfinite(normalizer.y_inverse(y_hat[i])[:, 0]), color=color,
                    alpha=0.6, linewidth=1.5)
            ax.plot(y_phys[:, 0], color=color, alpha=0.6, linewidth=1.5, linestyle="--")
            ymax.append(np.nanmax(np.abs(y_phys)))
    if y_bar is not None:  # about the output at rest, y_mean
        y0 = float(np.asarray(normalizer.y_mean).reshape(-1)[0])
        ax.axhline(y0 + y_bar, color="k", linestyle="--", linewidth=1, label=r"$\bar{y}$")
        ax.axhline(y0 - y_bar, color="k", linestyle="--", linewidth=1)
        ax.legend(loc="upper right")
        ymax.append(y_bar)
    if ymax:
        ax.set_ylim(-2.0 * max(ymax), 2.0 * max(ymax))
    ax.set_xlim(0, N + padding)
    ax.set_xlabel("k")
    ax.set_ylabel("y")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    _ensure_finite_axis_limits([ax])
    return fig


def sweep_figure(sweeps: dict):
    """Diverged fraction over the violation factor, one panel per sweep; dotted line:
    critical factor."""
    titles = {"input": "test inputs amplified",
              "cert_input": r"inputs at factor $\cdot\,\sigma_U$",
              "cert_state": r"$x_0$ at factor $\cdot\,\partial\mathcal{E}$"}
    fig, axes = plt.subplots(1, len(sweeps), figsize=(5 * len(sweeps), 3.5), squeeze=False)
    for ax, (name, sw) in zip(axes[0], sweeps.items()):
        ax.semilogx(sw.factors, sw.model, "o-", label="model")
        crit = sw.critical(sw.model, sw.factors)
        if crit is not None:
            ax.axvline(crit, color="k", linestyle=":", linewidth=1)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("factor")
        ax.set_ylabel("diverged fraction")
        ax.set_title(titles.get(name, name))
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def save_figure(fig, stem: Path, tex: bool = True) -> list:
    """Save ``<stem>.png`` and, if tikzplotlib works, ``<stem>.tex``; closes the figure."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".png")]
    fig.savefig(paths[0], dpi=150, bbox_inches="tight")
    if tex:
        try:
            import tikzplotlib

            tikzplotlib.save(str(stem.with_suffix(".tex")), figure=fig)
            paths.append(stem.with_suffix(".tex"))
        except Exception as e:  # tikzplotlib lags behind matplotlib releases
            logging.getLogger(__name__).info("no TikZ export for %s: %s", stem.name, e)
    plt.close(fig)
    return paths
