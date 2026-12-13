#!/bin/bash
#SBATCH --job-name=er_llm_marks
#SBATCH --account=<your-slurm-account>
#SBATCH --mail-type=ALL
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --signal=B:TERM@120
#SBATCH --no-requeue
#SBATCH --output=logs/%x_%j.out
# Rerun for the marks check (marked and unmarked runs differ by at most 3%): Qwen at batch 1 and 16, 128 and 512
# tokens, 5 marked and 5 unmarked runs per setting in one shuffled order, no loops.
source "$ER_CODE/scripts/hpc/job_common.sh"
exec python -m eroof.run_llm --name "llm_marks_${SLURM_JOB_ID}" --batches 1 16 --nomark-repeats 5 --no-loops
