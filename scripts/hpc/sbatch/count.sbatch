#!/bin/bash
#SBATCH --job-name=er_count
#SBATCH --account=<your-slurm-account>
#SBATCH --mail-type=ALL
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=logs/%x_%j.out
# FLOP / byte / op counts per phase for all three models. No power, no timing,
# so it may run before the lock (PixArt-alpha included).
source "$ER_CODE/scripts/hpc/job_common.sh"
# PixArt first: its counts gate the predictions lock. One failure does not stop the others,
# and the job id in each name means a rerun never overwrites counts that were locked.
fail=0
for m in pixart qwen sd15; do
  python -m eroof.run_count --model "$m" --name "counts_${m}_${SLURM_JOB_ID}" || { echo "COUNT FAILED: $m"; fail=1; }
done
# Kernel names of the calibration GEMM shapes: own process, never fails the job.
python -m eroof.kernel_check --name "kernels_${SLURM_JOB_ID}" || echo "KERNEL CHECK FAILED (job not failed)"
exit $fail
