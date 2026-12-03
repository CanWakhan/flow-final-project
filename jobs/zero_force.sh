#!/bin/bash
#SBATCH --job-name=zero_force
#SBATCH --partition=MD2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --time=14:00:00
#SBATCH --array=101
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --chdir=/path/to/flow_project

# Zero-force controls (report §2.4): the springs stay off (k = 0) for EQUILNS
# ns, one array task per seed. The 0.1 ns tail with fixed anchors (--dx-max 0)
# only sets one frame per 100 ps and is not analysed.
# Paths starting /path/to/ are a placeholder for the cluster's own
# for security reasons.

set -euo pipefail
mkdir -p logs

export FLOW_PROJECT_ROOT=/path/to/flow_project
export OMP_NUM_THREADS=1

SCRIPT=pulling_linear_position.py
SYSTEM=${1:?system must be given}
EQUILNS=${2:?zero-force length in ns must be given}

echo "system    : $SYSTEM"
echo "host      : $(hostname)"
echo "job       : ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "started   : $(date -Is)"
echo "zero-force: $EQUILNS ns, one frame every 100 ps"

md5sum "$SCRIPT"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate /path/to/envs/fold_star_env

python "$SCRIPT" "$SYSTEM" \
    --seed "$SLURM_ARRAY_TASK_ID" \
    --dx-max 0 \
    --equil-ns "$EQUILNS" \
    --pull-ns 0.1 \
    --frames 1 \
    --outroot zero_force \
    --platform CUDA

echo "finished  : $(date -Is)"

