#!/bin/bash
#SBATCH --job-name=er_sd15
#SBATCH --account=<your-slurm-account>
#SBATCH --mail-type=ALL
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --array=0-2
#SBATCH --signal=B:TERM@120
#SBATCH --no-requeue
#SBATCH --output=logs/%x_%A_%a.out
# Stable Diffusion v1.5 sweep, one array task per batch size (1, 4, 16).
source "$ER_CODE/scripts/hpc/job_common.sh"
exec python -m eroof.run_diffusion --model sd15 --name "sd15_${SLURM_ARRAY_JOB_ID}_b${SLURM_ARRAY_TASK_ID}" \
  --batch-index "${SLURM_ARRAY_TASK_ID}"
