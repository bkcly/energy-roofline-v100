#!/bin/bash
#SBATCH --job-name=er_pixart
#SBATCH --account=<your-slurm-account>
#SBATCH --mail-type=ALL
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --array=0-2
#SBATCH --signal=B:TERM@120
#SBATCH --no-requeue
#SBATCH --output=logs/%x_%A_%a.out
# PixArt-alpha, the HELD-OUT model. submit.sh refuses this job until
# lock/predictions_pixart.json exists; the check below repeats it on the node.
source "$ER_CODE/scripts/hpc/job_common.sh"
[ -f "$ER_CODE/lock/predictions_pixart.json" ] || { echo "predictions not locked"; exit 1; }
exec python -m eroof.run_diffusion --model pixart --name "pixart_${SLURM_ARRAY_JOB_ID}_b${SLURM_ARRAY_TASK_ID}" \
  --batch-index "${SLURM_ARRAY_TASK_ID}"
