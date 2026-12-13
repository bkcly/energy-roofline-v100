"""Prompt pools.

Built once on the login node after the downloads (scripts/hpc/01_download.sh):
  $ER_DATA/prompts/llm_prompts.jsonl    Alpaca instructions + GSM8K questions
  $ER_DATA/prompts/image_prompts.jsonl  MS COCO val2017 captions
Each line: {"id": ..., "source": ..., "text": ...}. A fixed seed picks them, so
every job and every rerun uses the same prompts in the same order.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

from .paths import prompts_dir

FALLBACK_TEXT = [
    "Explain what a GPU does in one paragraph.",
    "Write a short poem about the ocean.",
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether?",
    "List three ways to save energy at home.",
]
FALLBACK_IMAGE = [
    "A red bicycle leaning against a brick wall.",
    "A plate of food with broccoli and rice on a wooden table.",
    "A cat sitting on top of a laptop keyboard.",
    "Two people walking on a beach at sunset.",
]


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def build_pools(coco_captions_json: Path, alpaca_dir: Path, gsm8k_dir: Path,
                n_each: int = 128, seed: int = 20261112) -> dict:
    import pandas as pd

    rng = random.Random(seed)
    caps = json.loads(Path(coco_captions_json).read_text())["annotations"]
    caps = [c for c in caps if 5 <= len(c["caption"].split()) <= 30]
    image_rows = [{"id": f"coco{c['id']}", "source": "coco_val2017", "text": c["caption"].strip()}
                  for c in rng.sample(caps, 2 * n_each)]

    alpaca = pd.concat([pd.read_parquet(p) for p in sorted(Path(alpaca_dir).rglob("*.parquet"))])
    alpaca = alpaca[alpaca["instruction"].str.len().between(20, 600)]
    a_rows = []
    for i, r in alpaca.sample(n_each, random_state=seed).iterrows():
        text = r["instruction"] + (("\n\n" + r["input"]) if r.get("input") else "")
        a_rows.append({"id": f"alpaca{i}", "source": "alpaca", "text": text})

    gsm = pd.concat([pd.read_parquet(p) for p in sorted(Path(gsm8k_dir).rglob("test-*.parquet"))])
    g_rows = [{"id": f"gsm8k{i}", "source": "gsm8k_test", "text": r["question"]}
              for i, r in gsm.sample(n_each, random_state=seed).iterrows()]

    llm_rows = [x for pair in zip(a_rows, g_rows) for x in pair]  # alternate sources
    out = prompts_dir()
    _write(out / "llm_prompts.jsonl", llm_rows)
    _write(out / "image_prompts.jsonl", image_rows)
    return {"llm": len(llm_rows), "image": len(image_rows), "dir": str(out)}


def _load(name: str, fallback: list[str]) -> list[str]:
    p = prompts_dir() / name
    if not p.exists():
        if os.environ.get("ER_ALLOW_FALLBACK_PROMPTS") != "1":  # tests only
            raise FileNotFoundError(f"{p} is missing; run the download first")
        return list(fallback)
    return [json.loads(line)["text"] for line in p.read_text().splitlines() if line.strip()]


def llm_prompts() -> list[str]:
    return _load("llm_prompts.jsonl", FALLBACK_TEXT)


def image_prompts() -> list[str]:
    return _load("image_prompts.jsonl", FALLBACK_IMAGE)


def take(pool: list[str], n: int, offset: int) -> list[str]:
    """n prompts starting at offset, wrapping around the pool."""
    return [pool[(offset + i) % len(pool)] for i in range(n)]
