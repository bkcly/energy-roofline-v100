"""Downloads (about 18 GB). Never on a login node: either in the download job
(scripts/hpc/sbatch/download.sbatch, if compute nodes reach the internet) or on the Mac
followed by an upload (scripts/mac/download_and_upload.sh).

  python -m eroof.download            # models, datasets, prompt pools
  python -m eroof.download --what models
  python -m eroof.download --what data

Writes $ER_DATA/downloads.json with every repository's local path and revision
(the commit hash in the cache path), which goes into the paper's reproducibility
section.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import zipfile
from pathlib import Path

from .paths import data_root

MODELS = {
    # repo id: file patterns to fetch (only what the pipelines load)
    "Qwen/Qwen2.5-1.5B-Instruct": ["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json"],
    "stable-diffusion-v1-5/stable-diffusion-v1-5": ["*.json", "*.txt", "*fp16.safetensors"],
    # PixArt: the half-precision T5 text encoder only (the repo also has a full-precision copy)
    "PixArt-alpha/PixArt-XL-2-512x512": [
        "model_index.json", "scheduler/*.json", "tokenizer/*", "transformer/*",
        "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
        "text_encoder/config.json", "text_encoder/model.safetensors.index.fp16.json",
        "text_encoder/model.fp16-*.safetensors"],
}
DATASETS = {
    "tatsu-lab/alpaca": ["*.parquet"],
    "openai/gsm8k": ["main/test-*.parquet"],
    "Salesforce/wikitext": ["wikitext-103-raw-v1/test-*.parquet"],
}
COCO_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def fetch_models() -> dict:
    from huggingface_hub import snapshot_download

    out = {}
    for repo, pats in MODELS.items():
        print(f"[download] {repo}", flush=True)
        p = snapshot_download(repo, allow_patterns=pats)
        out[repo] = {"revision": Path(p).name}  # no local paths: they hold account and user names
    return out


def fetch_data() -> dict:
    from huggingface_hub import snapshot_download

    from .prompts import build_pools

    out, local = {}, {}
    for repo, pats in DATASETS.items():
        print(f"[download] dataset {repo}", flush=True)
        p = snapshot_download(repo, repo_type="dataset", allow_patterns=pats)
        local[repo] = Path(p)
        out[repo] = {"revision": Path(p).name}
    coco_dir = data_root() / "coco"
    coco_dir.mkdir(exist_ok=True)
    caps = coco_dir / "captions_val2017.json"
    if not caps.exists():
        z = coco_dir / "annotations_trainval2017.zip"
        print("[download] COCO 2017 annotations (about 240 MB)", flush=True)
        subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", str(z), COCO_URL], check=True)
        with zipfile.ZipFile(z) as zf:
            tmp = caps.with_suffix(".json.tmp")  # renamed only when complete
            tmp.write_bytes(zf.read("annotations/captions_val2017.json"))
            os.replace(tmp, caps)
        z.unlink()
    out["coco_captions_val2017"] = {"file": "annotations/captions_val2017.json", "url": COCO_URL}
    pools = build_pools(caps, local["tatsu-lab/alpaca"], local["openai/gsm8k"])
    out["prompt_pools"] = {k: v for k, v in pools.items() if k != "dir"}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["all", "models", "data"], default="all")
    a = ap.parse_args(argv)
    rec_path = data_root() / "downloads.json"
    rec = json.loads(rec_path.read_text()) if rec_path.exists() else {}
    if a.what in ("all", "data"):
        rec.update(fetch_data())
    if a.what in ("all", "models"):
        rec.update(fetch_models())
    rec_path.write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
