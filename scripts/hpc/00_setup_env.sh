#!/bin/bash
# Run ONCE on an Almesbar LOGIN node:  bash $ER_CODE/scripts/hpc/00_setup_env.sh
# Creating conda environments and pip installs on a login node is what the KU wiki's own
# Conda page shows; nothing else in this project runs on a login node.
# Clones an existing environment (ER_BASE_ENV: PyTorch 2.6 + CUDA 12.4, known to work on the V100s),
# adds Diffusers and friends, installs this repository, and records the versions.
set -eo pipefail
source "$(dirname "$0")/config.sh"
source "$(dirname "$0")/check_account.sh"
module load miniconda/3
eval "$(conda shell.bash hook)"

# A clone stopped with Ctrl-C leaves a half-copied folder. A finished clone gets a marker
# file; an older env without the marker is kept if PyTorch imports from it. Only the clone
# is judged here: package versions are fixed by the pip step below, never by re-cloning.
if [ -d "$ER_ENV" ] && [ ! -f "$ER_ENV/.clone_complete" ]; then
  if "$ER_ENV/bin/python" -c "import torch" >/dev/null 2>&1; then
    touch "$ER_ENV/.clone_complete"
  else
    case "$ER_ENV" in
      */cosc738/env) echo "Removing an unfinished environment at $ER_ENV"; rm -rf "$ER_ENV" ;;
      *) echo "Unfinished environment at $ER_ENV; remove it by hand"; exit 1 ;;
    esac
  fi
fi
if [ ! -d "$ER_ENV" ]; then
  if [ -n "$ER_BASE_ENV" ] && [ -d "$ER_BASE_ENV" ]; then
    echo "Cloning $ER_BASE_ENV -> $ER_ENV"
    echo "It copies tens of thousands of small files and can take 10 to 30 minutes. Do not interrupt it."
    conda create -y -p "$ER_ENV" --clone "$ER_BASE_ENV"
    touch "$ER_ENV/.clone_complete"
  else
    echo "Base env not found; creating a fresh one"
    conda create -y -p "$ER_ENV" python=3.11
    conda activate "$ER_ENV"
    pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
    pip install transformers==5.4.0 nvidia-ml-py pandas pyarrow scipy matplotlib
    touch "$ER_ENV/.clone_complete"
  fi
fi
conda activate "$ER_ENV"
pip install -r "$ER_CODE/env/requirements-hpc-extra.txt"
pip install -e "$ER_CODE" --no-deps
mkdir -p "$ER_DATA" "$HF_HOME" "$ER_ROOT/logs"
# versions only: no editable or local-folder lines (they contain account and user paths)
pip freeze --exclude-editable | grep -v '@ file://' > "$ER_DATA/env_hpc_freeze.txt"
# get_arch_list() is empty on a login node (no GPU); the compiled arch flags are not
python - <<'PY'
import torch, transformers, diffusers, huggingface_hub, sentencepiece, google.protobuf, eroof
print("torch", torch.__version__, "cuda build", torch.version.cuda)
print("transformers", transformers.__version__, "diffusers", diffusers.__version__,
      "huggingface_hub", huggingface_hub.__version__)
print("sentencepiece", sentencepiece.__version__, "protobuf", google.protobuf.__version__)
try:
    print("compiled archs", torch._C._cuda_getArchFlags())
except Exception as e:
    print("compiled archs: unknown here, the probe job checks on a GPU node", e)
PY
echo "Environment ready: $ER_ENV  (versions saved to $ER_DATA/env_hpc_freeze.txt)"
