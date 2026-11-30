"""Train one model from a YAML config, then evaluate it on the test set(s).

    python scripts/train.py --config configs/duffing_interior_point.yaml
    python scripts/train.py --config configs/duffing_direct.yaml --set model.nx=4 train.lr=1e-3
    python scripts/train.py --config configs/duffing_direct.yaml --tag sweep_name=duffing

Everything goes into one MLflow run: config, training curves, the model (``model.pt``),
test metrics and figures. ``--set`` overrides config entries (value parsed as YAML).
"""

import argparse
import logging

from sysid.config import load_config
from sysid.training import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config entries, e.g. train.lr=1e-3")
    parser.add_argument("--tag", nargs="*", default=[], metavar="KEY=VALUE",
                        help="MLflow tags, e.g. sweep_name=duffing")
    parser.add_argument("--no-eval", action="store_true", help="skip the test evaluation")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("matplotlib", "PIL", "mlflow", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = load_config(args.config, args.set)
    tags = dict(t.split("=", 1) for t in args.tag)
    result = run(cfg, tags=tags, evaluate=not args.no_eval)
    print(f"run {result['run_id']} saved to {result['out_dir']}")


if __name__ == "__main__":
    main()
