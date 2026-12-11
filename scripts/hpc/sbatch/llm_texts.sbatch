#!/bin/bash
#SBATCH --job-name=er_llm_texts
#SBATCH --account=<your-slurm-account>
#SBATCH --mail-type=ALL
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --signal=B:TERM@120
#SBATCH --no-requeue
#SBATCH --output=logs/%x_%j.out
# Qwen's answers for every setting of the LLM sweep (same prompts, greedy, exactly out_len
# tokens), for reading and for the paper. Measures nothing; a few minutes on a V100.
source "$ER_CODE/scripts/hpc/job_common.sh"
exec python -m eroof.run_llm --name "llm_texts_${SLURM_JOB_ID}" --texts-only
