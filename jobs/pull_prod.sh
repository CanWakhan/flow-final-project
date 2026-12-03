#!/bin/bash
#SBATCH --job-name=villin_prod
#SBATCH --partition=MD2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --time=14:00:00
#SBATCH --array=1-15
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --chdir=/path/to/flow_project

# Production pulls (report §2.3–2.4), one array task per seed. Arguments:
# system, dx_max (nm), speed (nm/ns), frames written during the pull.
# Paths starting /path/to/ are a placeholder for the cluster's own
# for security reasons.

set -euo pipefail
mkdir -p logs

export FLOW_PROJECT_ROOT=/path/to/flow_project
export OMP_NUM_THREADS=1

SCRIPT=pulling_linear_position.py
SYSTEM=${1:-villin}
DXMAX=${2:-12}
RATE=${3:-1.5}
FRAMES=${4:?frames must be given explicitly}

# The pull lasts dx_max / speed ns, kept whole so that the step count is a
# multiple of the 1000 anchor stages.
PULLNS=$(python -c "
v = $DXMAX / $RATE
assert abs(v - round(v)) < 1e-9, f'{$DXMAX}/{$RATE} = {v}, not a whole number'
print(round(v))
")

echo "system    : $SYSTEM"
echo "host      : $(hostname)"
echo "job       : ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "started   : $(date -Is)"
echo "dx-max    : $DXMAX nm"
echo "rate      : $RATE nm/ns"
echo "pull-ns   : $PULLNS"
echo "frames    : $FRAMES"

# Which version of the simulation script ran, and on which GPU.
md5sum "$SCRIPT"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate /path/to/envs/fold_star_env

python "$SCRIPT" "$SYSTEM" \
    --seed "$SLURM_ARRAY_TASK_ID" \
    --pull-ns "$PULLNS" \
    --dx-max "$DXMAX" \
    --frames "$FRAMES" \
    --platform CUDA

echo "finished  : $(date -Is)"
