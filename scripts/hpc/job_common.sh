# Sourced at the top of every GPU .sbatch file.
set -eo pipefail
module purge
module load miniconda/3
eval "$(conda shell.bash hook)"
source "$ER_CODE/scripts/hpc/config.sh"
source "$ER_CODE/scripts/hpc/check_account.sh"
conda activate "$ER_ENV"
# Re-apply our settings after activation (an activation script could change them), and drop
# login-shell variables that would point Hugging Face or Python somewhere else.
source "$ER_CODE/scripts/hpc/config.sh"
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE HF_DATASETS_CACHE PYTHONPATH ER_SWEEP
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1   # compute nodes never use the internet
export PYTHONUNBUFFERED=1
cd "$ER_CODE"
echo "job=${SLURM_JOB_ID} array=${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-} node=$(hostname) start=$(date -Iseconds)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,uuid,driver_version,power.limit,temperature.gpu --format=csv || echo "(nvidia-smi not available)"
# Stop at once rather than measure the wrong thing:
python -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' \
  || { echo "STOP: PyTorch cannot see the GPU on this node"; exit 1; }
[ -s "$ER_DATA/prompts/llm_prompts.jsonl" ] && [ -s "$ER_DATA/prompts/image_prompts.jsonl" ] \
  || { echo "STOP: prompt lists missing in $ER_DATA/prompts (run the download first)"; exit 1; }
