#!/bin/bash
#SBATCH --job-name=genSecSysId-train
#SBATCH --partition=gpu
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=16GB
#SBATCH --gres=gpu:1
#SBATCH --gpus=1
#SBATCH --output=/home/ac137967/Report/genSecSysId/train_%j.out

# One training run (training + test evaluation, logged to MLflow).
#
#   sbatch slurm/train.sbatch configs/duffing_interior_point.yaml [KEY=VALUE ...]
#
# Extra arguments are config overrides, e.g. data.path=/data/work/$USER/Duffing/data/id
# mlflow.tracking_uri=http://mlflowui.informatik.uni-stuttgart.de/

set -euo pipefail

REPO_DIR="${HOME}/01_git/genSecSysId"
VENV_DIR="${HOME}/venv/genSecSysId"
CONFIG_FILE="$(realpath "${1:-${REPO_DIR}/configs/duffing_interior_point.yaml}")"
shift || true

export TMPDIR="/data/work/${USER}/tmp/${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"
trap 'rm -rf "${TMPDIR}"' EXIT

source "${VENV_DIR}/bin/activate"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
cd "${REPO_DIR}"

echo "Job ${SLURM_JOB_ID} on $(hostname), $(date); config ${CONFIG_FILE}"
nvidia-smi || true

python scripts/train.py --config "${CONFIG_FILE}" --set device=cuda "$@"
