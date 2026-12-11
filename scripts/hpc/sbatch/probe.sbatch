#!/bin/bash
#SBATCH --job-name=er_probe
#SBATCH --account=<your-slurm-account>
#SBATCH --mail-type=ALL
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:30:00
#SBATCH --signal=B:TERM@120
#SBATCH --no-requeue
#SBATCH --output=logs/%x_%j.out
# First job: environment, NVML fields, monitor timing, offline models, smoke runs.
# Read logs/er_probe_<jobid>.out and $ER_DATA/runs/probe_<jobid>/probe_summary.txt
source "$ER_CODE/scripts/hpc/job_common.sh"
exec python -m eroof.run_probe --name "probe_${SLURM_JOB_ID}" --smoke
