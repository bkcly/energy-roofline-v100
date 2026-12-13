"""First job on Almesbar: is everything we rely on actually there?

  python -m eroof.run_probe --name probe_<jobid> [--smoke]

Checks, written to probe.json and printed as PASS / WARN / FAIL lines:
  1. PyTorch sees the GPU, and sm_70 is in the compiled architectures (V100).
  2. NVML: how many GPUs it sees, whether the handle matches CUDA's UUID,
     whether field 186 (instantaneous power) and the energy counter work.
  3. Whether GPU hardware counters are admin only (RmProfilingAdminOnly).
  4. Monitor timing at 10 ms: sample gaps, and how often the power value changes
     (the sensor update interval), idle for 30 s then a GEMM for 30 s.
  5. Offline model access: each model's config loads with local_files_only.
  6. Triton works (needed only for the FMA ladder).
With --smoke: 16 tokens from Qwen and one 10-step image from each diffusion
model, with phase marks, saved as a small session for a first look.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .monitor import NvmlBackend, PowerMonitor, cuda_uuid
from .paths import runs_dir


def status(ok, warn=False):
    return "PASS" if ok else ("WARN" if warn else "FAIL")


def sensor_update_ms(df, col) -> float:
    x = df[col].to_numpy()
    t = df["t"].to_numpy()
    if np.isnan(x).all():
        return float("nan")
    changes = np.nonzero(np.diff(x) != 0)[0]
    return float(np.median(np.diff(t[changes + 1])) * 1000) if len(changes) > 2 else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    out = runs_dir() / a.name
    out.mkdir(parents=True, exist_ok=True)
    r, lines = {}, []

    import torch

    r["torch"] = torch.__version__
    r["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        r["device"] = torch.cuda.get_device_name(0)
        r["capability"] = torch.cuda.get_device_capability(0)
        r["arch_list"] = torch.cuda.get_arch_list()
    lines.append((status(r["cuda_available"]), f"PyTorch {r['torch']} sees a GPU: {r.get('device')}"))
    lines.append((status("sm_70" in r.get("arch_list", [])), f"sm_70 in arch list: {r.get('arch_list')}"))

    try:
        be = NvmlBackend(uuid=cuda_uuid())
        r["nvml"] = be.static_info()
        r["cuda_uuid"] = cuda_uuid()
        lines.append((status(r["nvml"]["nvml_visible_gpus"] == 1, warn=True),
                      f"NVML sees {r['nvml']['nvml_visible_gpus']} GPU(s); handle chosen by CUDA UUID {r['cuda_uuid']}"))
        lines.append((status(r["nvml"]["gpu_uuid"] == r["cuda_uuid"]), "NVML handle UUID matches CUDA device 0"))
        lines.append((status(r["nvml"]["inst_field_supported"], warn=True), "NVML field 186 (instantaneous power)"))
        lines.append((status(r["nvml"]["energy_counter_supported"]), "NVML energy counter"))
    except Exception as e:
        be = None
        lines.append(("FAIL", f"NVML: {e}"))

    try:
        txt = Path("/proc/driver/nvidia/params").read_text()
        val = [l for l in txt.splitlines() if "RmProfilingAdminOnly" in l]
        r["RmProfilingAdminOnly"] = val[0] if val else "not listed"
    except Exception as e:
        r["RmProfilingAdminOnly"] = f"unreadable: {e}"
    lines.append(("INFO", f"GPU hardware counters: {r['RmProfilingAdminOnly']} (1 = admin only; the plan does not need them)"))

    if be is not None and torch.cuda.is_available():
        from .microbench import busy_gemm

        mon = PowerMonitor(interval_ms=10, backend=be)
        mon.start()
        time.sleep(30)
        busy_gemm(30)
        mon.stop()
        df = mon.frame()
        mon.save(out / "probe_trace.parquet")
        r["monitor_gaps"] = mon.gap_stats()
        r["sensor_update_ms"] = {c: sensor_update_ms(df, c) for c in ("power_w", "power_inst_w", "energy_mj")}
        r["idle_w"] = float(df["power_w"].iloc[: len(df) // 2].median())
        r["gemm_w"] = float(df["power_w"].iloc[-len(df) // 4:].median())
        g = r["monitor_gaps"]
        lines.append((status(g["frac_over_2x"] < 0.01, warn=True),
                      f"monitor gaps: median {g['median_ms']:.1f} ms, p99 {g['p99_ms']:.1f} ms, max {g['max_ms']:.1f} ms"))
        lines.append(("INFO", f"sensor update interval (ms): {r['sensor_update_ms']}"))
        lines.append(("INFO", f"idle {r['idle_w']:.1f} W, GEMM {r['gemm_w']:.1f} W"))

    from .models import MODEL_IDS

    for key, mid in MODEL_IDS.items():
        try:
            from .models import local_snapshot

            path = local_snapshot(mid)
            r[f"model_{key}_revision"] = Path(path).name  # not the full path (account and user names)
            need = {"qwen": ["."], "sd15": ["unet", "vae", "text_encoder"],
                    "pixart": ["transformer", "vae", "text_encoder"]}[key]
            missing = [d for d in need if not list((Path(path) / d).glob("*.safetensors"))]
            if missing:
                raise FileNotFoundError(f"no weights in {missing}")
            lines.append(("PASS", f"{mid} weights are in the local cache"))
        except Exception as e:
            lines.append(("FAIL", f"{mid} not in the local cache: {type(e).__name__}"))

    try:
        from .microbench import _fma_kernel

        ok = bool(_fma_kernel()) and torch.cuda.is_available()
        if ok:
            from .marks import EventLog
            from .microbench import fma_block

            log = EventLog(clock=time.perf_counter)
            log.run_id = "probe"
            ok = fma_block(log, 4, 1 << 20, 0.2) is not None
        lines.append((status(ok, warn=True), "Triton FMA kernel compiles and runs (optional)"))
    except Exception as e:
        lines.append(("WARN", f"Triton FMA kernel failed (optional, the GEMM ladder still covers intensity): {e}"))

    def write_summary():
        (out / "probe.json").write_text(json.dumps(r, indent=2, default=str))
        text = "\n".join(f"[{s}] {m}" for s, m in lines) + "\n"
        (out / "probe_summary.txt").write_text(text)
        print(text, flush=True)

    write_summary()  # saved before the smoke runs, so a smoke failure cannot lose it

    if a.smoke:
        import traceback

        from . import run_count, run_diffusion, run_llm

        smokes = [
            ("LLM (Qwen) with power monitor", run_llm.main,
             ["--name", a.name + "_smoke_llm", "--quick", "--no-loops"]),
            ("Stable Diffusion with power monitor", run_diffusion.main,
             ["--model", "sd15", "--name", a.name + "_smoke_sd15", "--quick", "--no-loops"]),
            # PixArt-alpha is the held-out model: check that it loads and runs, but record
            # no power and no timing before the predictions are locked (blind protocol).
            ("PixArt-alpha loads and runs (counting only, no power)", run_count.main,
             ["--model", "pixart", "--name", a.name + "_smoke_pixart_counts", "--quick"]),
        ]
        for label, fn, args in smokes:
            try:
                fn(args)
                lines.append(("PASS", f"smoke: {label}"))
            except Exception as e:  # noqa: BLE001
                lines.append(("FAIL", f"smoke: {label}: {type(e).__name__}: {e}"))
                traceback.print_exc()
            write_summary()


if __name__ == "__main__":
    main()
