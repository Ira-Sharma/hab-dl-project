#!/bin/bash
# Usage: sbatch --job-name=<name> --time=HH:MM:SS c5job.sbatch <settings.json> <out-dir>
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
echo "Job $SLURM_JOB_ID on $(hostname), started $(date -u)"
module load python
source ${BLOOMWATCH_VENV:-$HOME/envs/bloomwatch}/bin/activate
export OMP_NUM_THREADS=1
export BLOOMWATCH_DATA=${BLOOMWATCH_DATA:?set to the unzipped Kaggle dataset folder}
export BLOOMWATCH_OUT="$2"
export BLOOMWATCH_WORKERS=${BLOOMWATCH_WORKERS:-2}
nvidia-smi -L
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from full_progress/scripts/hpc
python3 hpc_run.py "$1"
echo "Finished $(date -u)"
