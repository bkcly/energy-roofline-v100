#!/bin/bash
#SBATCH --job-name=er_profile
#SBATCH --account=<your-slurm-account>
#SBATCH --mail-type=ALL
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/%x_%j.out
# Profiling traces: the GPU kernel timeline of one request per setting, for all
# three models. No power is read. One failure does not stop the others, and the job id
# in each name means a rerun never overwrites a trace.
source "$ER_CODE/scripts/hpc/job_common.sh"
fail=0
for m in qwen sd15 pixart; do
  python -m eroof.run_profile --model "$m" --name "prof_${m}_${SLURM_JOB_ID}" || { echo "PROFILE FAILED: $m"; fail=1; }
done
exit $fail
