"""Evaluate a trained model from its MLflow run id and log the results into that run.

    python scripts/evaluate.py --run-id <id>
    python scripts/evaluate.py --run-id <id> \\
        --tracking-uri http://mlflowui.informatik.uni-stuttgart.de/ \\
        --data ~/genSecSysId-Data/data/Duffing/id

Logs accuracy, the divergence counts of the test trajectories, the violation-factor sweeps
and the phase-plane / time-series figures (see :mod:`sysid.evaluation.report`). Works for
runs of the current pipeline and for runs trained before the merge with ``regstab``
(converted by :mod:`sysid.legacy`). A run whose certificate was not post-processed (a
pre-merge interior-point run, or a direct-parametrization run from before the
post-processing) gets the post-training MaxS certificate first
(:func:`sysid.training.maximize_certificate`).

``--data`` replaces the dataset folder stored in the run (e.g. a cluster path); its ``ood``
sibling is evaluated as well when it exists.
"""

import argparse
import logging
import os
from pathlib import Path

from sysid.evaluation import evaluate_all
from sysid.models import DirectDRN, LmiDRN
from sysid.runs import load_run
from sysid.training import Tracker, maximize_certificate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--data", default=None, help="dataset folder (default: the run's)")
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
    if ((legacy and isinstance(model, LmiDRN))
            or (isinstance(model, DirectDRN) and not model.post_processed)):
        extra = maximize_certificate(model)
    out_dir = Path(args.out_dir or Path(cfg.output_dir).expanduser() / args.run_id)
    tracker = Tracker(cfg, run_id=args.run_id) if not args.no_log else None
    try:
        if tracker is not None:
            tracker.metrics(extra)
        evaluate_all(model, norm, cfg, out_dir, tracker, data_path=args.data)
    finally:
        if tracker is not None:
            tracker.end()
    print(f"evaluation of {args.run_id} written to {out_dir}")


if __name__ == "__main__":
    main()
