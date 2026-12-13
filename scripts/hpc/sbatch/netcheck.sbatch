#!/bin/bash
#SBATCH --job-name=er_netcheck
#SBATCH --account=<your-slurm-account>
#SBATCH --mail-type=ALL
#SBATCH --partition=prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x_%j.out
# Can a CPU compute node download what the download job needs? Tests the exact addresses
# it uses: the Hugging Face API, one large-file transfer (1 KB of a weights file, through the
# redirect to Hugging Face's storage), and the COCO captions zip (plain http: that host has
# no valid https certificate). Exits with an error if any check fails, so a download job
# submitted with --dependency=afterok:<this job> only starts when all three pass.
ok=1
check() {
  if curl -sSfL --max-time 30 -o /dev/null "$@"; then echo "OK   $*"; else echo "FAIL $*"; ok=0; fi
}
check https://huggingface.co/api/models/Qwen/Qwen2.5-1.5B-Instruct
check -r 0-1023 https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/main/model.safetensors
check -I http://images.cocodataset.org/annotations/annotations_trainval2017.zip
[ "$ok" = 1 ] && echo "ALL OK: compute nodes can download" || { echo "NOT OK"; exit 1; }
