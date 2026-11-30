"""Run one (parameter combination, seed) task of a hyperparameter sweep.

Called by ``slurm/sweep.sbatch`` as a SLURM array job; task i maps to the i-th
(combination, seed) pair. Each task is one ``scripts/train.py`` call (training and the test
evaluation, ID and OOD) with the combination applied as ``--set`` overrides and the sweep
metadata as MLflow tags.

    python scripts/sweep.py --sweep-config configs/sweep_duffing.yaml --task-id 0
    python scripts/sweep.py --sweep-config configs/sweep_duffing.yaml          # all tasks
    bash slurm/submit_sweep.sh configs/sweep_duffing.yaml

Sweep file::

    sweep_name: duffing
    base_config: configs/duffing_interior_point.yaml   # relative to the sweep file
    n_seeds: 3
    search_space:            # a dict (cartesian product) or a list of such groups
      - model.certificate: [regional, global]           # groups are concatenated
        train.lr: [0.005]
      - base_config: configs/duffing_lstm.yaml          # per-group base config
        train.lr: [0.005]
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml


def _groups(sweep_cfg: dict) -> list:
    ss = sweep_cfg["search_space"]
    if isinstance(ss, dict):
        return [ss]
    if isinstance(ss, list) and all(isinstance(g, dict) for g in ss):
        return ss
    raise ValueError("search_space must be a dict or a list of dicts of param -> [values]")


def enumerate_tasks(sweep_cfg: dict) -> list:
    """Ordered (overrides, seed, base_config) for every array task.

    A group may name its own ``base_config`` (a plain string, not a list of values).
    """
    tasks = []
    for group in _groups(sweep_cfg):
        group = dict(group)
        base = group.pop("base_config", sweep_cfg.get("base_config"))
        keys = list(group)
        for combo in itertools.product(*(group[k] for k in keys)):
            for seed in range(sweep_cfg.get("n_seeds", 1)):
                tasks.append((dict(zip(keys, combo)), seed, base))
    return tasks


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    return json.dumps(v) if isinstance(v, (dict, list)) else str(v)


def run_name(sweep_name: str, overrides: dict, seed: int) -> str:
    parts = [sweep_name] + [f"{k.split('.')[-1]}{_fmt(v)}" for k, v in overrides.items()]
    return "-".join(parts + [f"s{seed}"])


def train_command(sweep_cfg: dict, sweep_path: Path, task_id: int, device: str, py: str) -> list:
    overrides, seed, base = enumerate_tasks(sweep_cfg)[task_id]
    base = Path(os.path.expanduser(base))
    if not base.is_absolute():
        base = (sweep_path.parent / base).resolve()
    name = sweep_cfg.get("sweep_name", "sweep")
    sets = [f"{k}={json.dumps(v)}" for k, v in overrides.items()]
    sets += [f"seed={seed}", f"device={device}",
             f"mlflow.run_name={json.dumps(run_name(name, overrides, seed))}"]
    tags = [f"sweep_name={name}", f"sweep_task_id={task_id}", f"sweep_seed={seed}"]
    tags += [f"{k}={_fmt(v)}" for k, v in overrides.items()]
    script = Path(__file__).resolve().parent / "train.py"
    return [py, str(script), "--config", str(base), "--set", *sets, "--tag", *tags]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep-config", required=True)
    parser.add_argument("--task-id", type=int, default=None,
                        help="0-based task ($SLURM_ARRAY_TASK_ID); omit to run all tasks")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])  # float64: no mps
    parser.add_argument("--count", action="store_true", help="print the number of tasks")
    args = parser.parse_args(argv)

    path = Path(args.sweep_config).expanduser().resolve()
    sweep_cfg = yaml.safe_load(path.read_text())
    total = len(enumerate_tasks(sweep_cfg))
    if args.count:
        print(total)
        return
    ids = range(total) if args.task_id is None else [args.task_id]
    for task_id in ids:
        if not 0 <= task_id < total:
            sys.exit(f"--task-id {task_id} out of range (total tasks: {total})")
        cmd = train_command(sweep_cfg, path, task_id, args.device, sys.executable)
        print(f"task {task_id}/{total - 1}: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
