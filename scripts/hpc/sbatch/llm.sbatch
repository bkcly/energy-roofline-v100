#!/bin/bash
#SBATCH --job-name=er_llm
#SBATCH --account=<your-slurm-account>
#SBATCH --mail-type=ALL
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --no-requeue
#SBATCH --output=logs/%x_%j.out
# Qwen2.5-1.5B sweep (8 settings x 6 runs + prefill loops) and the perplexity check.
source "$ER_CODE/scripts/hpc/job_common.sh"
exec python -m eroof.run_llm --name "llm_${SLURM_JOB_ID}" --ppl
