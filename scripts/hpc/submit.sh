#!/bin/bash
# Submit one job by name, charging $ER_ACCOUNT, logs in $ER_ROOT/logs.
#   bash $ER_CODE/scripts/hpc/submit.sh netcheck|download|probe|calibration|count|llm|llm_texts|sd15|pixart|profile|llm_marks [--test-only]
# --test-only asks SLURM for the expected start time without submitting.
set -eo pipefail
source "$(dirname "$0")/config.sh"
source "$(dirname "$0")/check_account.sh"
job=$1; shift || true
f="$ER_CODE/scripts/hpc/sbatch/$job.sbatch"
[ -f "$f" ] || { echo "no such job: $job"; exit 1; }
grep -q "^#SBATCH --account=$ER_ACCOUNT\$" "$f" || { echo "REFUSED: $f does not set --account=$ER_ACCOUNT"; exit 1; }
if [ "$job" = "pixart" ] && [ ! -f "$ER_CODE/lock/predictions_pixart.json" ]; then
  echo "REFUSED: lock/predictions_pixart.json is missing."
  exit 1
fi
mkdir -p "$ER_ROOT/logs"
cd "$ER_ROOT"
# The email address lives only in a private file in your cluster home folder, never in the code.
mail=()
if [ -s "$HOME/.cosc738_mail" ]; then
  mail=(--mail-user="$(head -n 1 "$HOME/.cosc738_mail" | tr -d '[:space:]')")
else
  echo "note: $HOME/.cosc738_mail not found, so no email will be sent for this job" >&2
fi
sbatch --account="$ER_ACCOUNT" "${mail[@]}" "$@" "$f"
