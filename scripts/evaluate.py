"""Evaluate a trained model from its MLflow run id and log the results into that run.

    python scripts/evaluate.py --run-id <id>
    python scripts/evaluate.py --run-id <id> \\
        --tracking-uri http://mlflowui.informatik.uni-stuttgart.de/ \\
        --data ~/genSecSysId-Data/data/Duffing/id --true-dynamics duffing

Logs accuracy, the divergence counts of the test trajectories, the violation-factor sweeps
and the phase-plane / time-series figures (see :mod:`sysid.evaluation.report`). Works for
runs of the current pipeline and for runs trained before the merge with ``regstab``
(converted by :mod:`sysid.legacy`); a pre-merge interior-point run gets the post-training
MaxS certificate first, as its post-processing step did.

``--data`` replaces the dataset folder stored in the run (e.g. a cluster path); its ``ood``
sibling is evaluated as well when it exists.
"""

import argparse
import logging
import os
from pathlib import Path

from sysid.evaluation import evaluate_all, list_true_dynamics
from sysid.models import LmiDRN
from sysid.runs import load_run
from sysid.training import Tracker


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--data", default=None, help="dataset folder (default: the run's)")
    parser.add_argument("--true-dynamics", default=None, choices=list_true_dynamics())
    parser.add_argument("--out-dir", default=None,
                        help="local folder for figures (default: <output_dir>/<run id>)")
    parser.add_argument("--no-log", action="store_true", help="do not write to MLflow")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("matplotlib", "PIL", "mlflow", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.tracking_uri:
        os.environ["MLFLOW_TRACKING_URI"] = args.tracking_uri
    model, norm, cfg, legacy = load_run(args.run_id, args.tracking_uri)
    import mlflow

    cfg.mlflow.tracking_uri = mlflow.get_tracking_uri()  # log where the run was read from
    cfg.mlflow.enabled = not args.no_log
    extra = {}
    if legacy and isinstance(model, LmiDRN) and model.regional:
        s_trained = abs(float(model.s))
        if model.maximize_s() is None:
            logging.warning("MaxS failed; evaluating with the trained certificate")
        extra = {"fit/s_trained": s_trained}
    out_dir = Path(args.out_dir or Path(cfg.output_dir).expanduser() / args.run_id)
    tracker = Tracker(cfg, run_id=args.run_id) if not args.no_log else None
    try:
        if tracker is not None:
            tracker.metrics(extra)
        evaluate_all(model, norm, cfg, out_dir, tracker, true_dynamics=args.true_dynamics,
                     data_path=args.data)
    finally:
        if tracker is not None:
            tracker.end()
    print(f"evaluation of {args.run_id} written to {out_dir}")


if __name__ == "__main__":
    main()
