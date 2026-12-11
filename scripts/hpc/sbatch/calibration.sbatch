#!/bin/bash
#SBATCH --job-name=er_calib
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
# Calibration microbenchmarks, drift block and square waves (about 35 min).
source "$ER_CODE/scripts/hpc/job_common.sh"
exec python -m eroof.run_calibration --name "calib_${SLURM_JOB_ID}"
