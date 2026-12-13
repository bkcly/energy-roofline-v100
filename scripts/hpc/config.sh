# Settings shared by every HPC script. Edit once.
#
# ER_ACCOUNT: the course's HPC project; every job is charged to it.
export ER_ACCOUNT=<your-slurm-account>
export ER_USERDIR=<your-folder>                     # your folder inside the project space
export ER_ROOT=/dpc/$ER_ACCOUNT/$ER_USERDIR/cosc738   # course project space (2 TB quota, shared with the class)
export ER_CODE=$ER_ROOT/energy-roofline          # pushed from the Mac with scripts/mac/push_code.sh
export ER_DATA=$ER_ROOT/data                     # runs, prompts, downloads.json
export HF_HOME=$ER_ROOT/hf_cache                 # models and datasets (about 18 GB)
export ER_ENV=$ER_ROOT/env
# The environment was copied once (12 Nov) from an existing one; it now lives in ER_ENV.
# Left empty so nothing here points outside the course project. If ER_ENV is ever
# deleted, 00_setup_env.sh builds a fresh one from scratch instead.
export ER_BASE_ENV=
