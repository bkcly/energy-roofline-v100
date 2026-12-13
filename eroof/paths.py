"""Where things live. Everything is controlled by environment variables so the
same code runs on the Mac and on Almesbar.

ER_DATA     root for runs, prompts and analysis outputs
            Mac default: ~/cosc738-data
            HPC: set in scripts/hpc/config.sh to /dpc/.../cosc738/data
HF_HOME     Hugging Face cache (models and datasets); set on HPC to /dpc/.../hf_cache
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def data_root() -> Path:
    root = Path(os.environ.get("ER_DATA", Path.home() / "cosc738-data")).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return root


def runs_dir() -> Path:
    p = data_root() / "runs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def prompts_dir() -> Path:
    p = data_root() / "prompts"
    p.mkdir(parents=True, exist_ok=True)
    return p


def analysis_dir() -> Path:
    p = data_root() / "analysis"
    p.mkdir(parents=True, exist_ok=True)
    return p


def lock_dir() -> Path:
    """The lock files live in the repository so they are versioned with the code."""
    p = REPO / "lock"
    p.mkdir(parents=True, exist_ok=True)
    return p


def config_path(name: str) -> Path:
    # tests point ER_CHECKS at their own thresholds (a Mac CPU starves the sampler thread)
    if name == "checks.yaml" and os.environ.get("ER_CHECKS"):
        return Path(os.environ["ER_CHECKS"])
    return REPO / "configs" / name
