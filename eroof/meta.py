"""Metadata written next to every trace: hardware, software, SLURM, code version."""

from __future__ import annotations

import os
import platform
import socket
import subprocess
import time

from .paths import REPO


def _cmd(args: list[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ("torch", "transformers", "diffusers", "pynvml", "numpy", "pandas"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "unknown")
        except Exception:
            out[name] = "not installed"
    try:
        import torch

        out["torch_cuda"] = torch.version.cuda
        out["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            out["cuda_device"] = torch.cuda.get_device_name(0)
            out["cuda_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
            out["arch_list"] = torch.cuda.get_arch_list()
            out["sdpa_backends"] = {
                "flash": torch.backends.cuda.flash_sdp_enabled(),
                "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                "math": torch.backends.cuda.math_sdp_enabled(),
            }
    except Exception:
        pass
    return out


# Only job facts; no user names, account codes or home paths, because traces get published.
SLURM_KEEP = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_PARTITION",
              "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "SLURM_GPUS_ON_NODE",
              "SLURM_JOB_GPUS", "SLURM_JOB_NAME", "SLURMD_NODENAME")


def neighbors(node: str) -> dict:
    """How many other jobs share the node and what GPUs they hold. Deliberately no
    user names or job names: those belong to other people."""
    try:
        out = subprocess.run(["squeue", "-h", "-w", node, "-o", "%i|%b"], capture_output=True,
                             text=True, timeout=20, check=True).stdout
    except Exception:
        return {"other_jobs": None, "their_gres": None}  # unknown, not zero
    me = {os.environ.get("SLURM_JOB_ID", "")}
    if os.environ.get("SLURM_ARRAY_JOB_ID"):
        me.add(f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ.get('SLURM_ARRAY_TASK_ID', '')}")
    rows = [l.split("|", 1) for l in out.splitlines() if l and l.split("|", 1)[0] not in me]
    return {"other_jobs": len(rows), "their_gres": [r[1] for r in rows if len(r) > 1]}


def _revision() -> dict:
    """Commit of the code that ran: from git on the Mac, from REVISION.txt (written by
    push_code.sh) on Almesbar, where .git is not copied."""
    commit = _cmd(["git", "-C", str(REPO), "rev-parse", "HEAD"])
    if commit:
        return {"git_commit": commit, "git_dirty": bool(_cmd(["git", "-C", str(REPO), "status", "--porcelain"]))}
    rev = REPO / "REVISION.txt"
    if rev.exists():
        lines = rev.read_text().split()
        return {"git_commit": lines[0], "git_dirty": False}  # push_code.sh copies a commit exactly
    return {"git_commit": "unknown", "git_dirty": None}


def collect(backend, settings: dict) -> dict:
    slurm = {k: v for k, v in os.environ.items() if k in SLURM_KEEP}
    node = os.environ.get("SLURMD_NODENAME", socket.gethostname())
    return {
        "created_unix": time.time(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": socket.gethostname(),
        "node": node,
        "slurm": slurm,
        "neighbors_at_start": neighbors(node) if slurm else {},
        "gpu": backend.static_info(),
        "versions": _versions(),
        **_revision(),
        "settings": settings,
        "clock": "time.perf_counter (CLOCK_MONOTONIC on Linux), seconds; trace column t and events column t",
    }
