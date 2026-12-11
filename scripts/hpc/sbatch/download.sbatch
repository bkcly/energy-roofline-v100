#!/bin/bash
#SBATCH --job-name=er_download
#SBATCH --account=<your-slurm-account>
#SBATCH --mail-type=ALL
#SBATCH --partition=prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# Downloads (about 18 GB) in a CPU job; the KU wiki forbids running programs on login
# nodes. Submit it with --dependency=afterok:<netcheck job id> --kill-on-invalid-dep=yes so it
# runs only if netcheck passed. Safe to resubmit: finished files are not downloaded again.
set -eo pipefail
module purge
module load miniconda/3
eval "$(conda shell.bash hook)"
source "$ER_CODE/scripts/hpc/config.sh"
source "$ER_CODE/scripts/hpc/check_account.sh"
conda activate "$ER_ENV"
source "$ER_CODE/scripts/hpc/config.sh"   # re-apply after activation
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE HF_DATASETS_CACHE PYTHONPATH ER_SWEEP
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE   # this job must be online
# Plain HTTPS downloads, the same path netcheck tested (not the Xet protocol).
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
cd "$ER_ROOT"
echo "start $(date -Iseconds) on $(hostname)"
python -m eroof.download --what data
python -m eroof.download --what models
du -sh "$HF_HOME" "$ER_DATA"
echo "done $(date -Iseconds)"
