"""Synthetic datasets in the folder layout of :func:`sysid.data.load_dataset`."""

from pathlib import Path

import numpy as np
import pandas as pd


def _write_csv(path: Path, u, q):
    pd.DataFrame({"u": u, "q": q, "q_dot": np.zeros_like(q)}).to_csv(path, index=False)


def make_dataset(root: Path, with_div=True, seed=0, test_folder="test"):
    """Random signals: enough to exercise loading, batching and every pipeline step."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    for split, n in (("train", 4), ("validation", 2), (test_folder, 2)):
        lengths = {"conv": [120] * n, "div": [15, 40, 27][: n + 1]}
        for kind, folder in (("conv", root / split), ("div", root / f"{split}_div")):
            if kind == "div" and not with_div:
                continue
            folder.mkdir(parents=True)
            scale = 5.0 if kind == "div" else 1.0
            for i, T in enumerate(lengths[kind]):
                _write_csv(folder / f"traj_{i:03d}.csv", rng.normal(size=T) * scale,
                           rng.normal(size=T))
    return root


def lure_step(x, u):
    """A regionally stable 2-state Lur'e plant: stable at the origin, the deadzone makes
    the first state run away once |x1| exceeds about 1.1."""
    w = np.sign(x[0]) * max(abs(x[0]) - 1.0, 0.0)
    return np.array([0.9 * x[0] + 0.1 * x[1] + u + 1.1 * w, 0.2 * x[0] + 0.5 * x[1]])


def _lowpass(rng, T, amp):
    e = rng.normal(size=T)
    u = np.convolve(e, np.ones(8) / 8, mode="same")
    return amp * u / np.abs(u).max()


def make_lure_dataset(root: Path, seed=0, T=200, n=(6, 3, 4)):
    """Converging trajectories (small inputs) and diverging ones (large inputs, cut before
    |x1| > 5) of :func:`lure_step`; output q = x1."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    for split, count in zip(("train", "validation", "test"), n):
        for kind in ("conv", "div"):
            folder = root / (split if kind == "conv" else f"{split}_div")
            folder.mkdir(parents=True)
            made = 0
            while made < count:
                u = _lowpass(rng, T, 0.08 if kind == "conv" else rng.uniform(0.3, 0.6))
                x, xs = np.zeros(2), []
                for k in range(T):
                    xs.append(x)
                    x = lure_step(x, u[k])
                    if abs(x[0]) > 5.0:
                        break
                diverged = len(xs) < T
                if diverged != (kind == "div") or len(xs) < 10:
                    continue
                q = np.array(xs)[:, 0]
                _write_csv(folder / f"traj_{made:03d}.csv", u[: len(q)], q)
                made += 1
    return root
