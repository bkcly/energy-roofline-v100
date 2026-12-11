"""Profiling traces: the GPU kernel timeline of one request per setting.

  python -m eroof.run_profile --model qwen   --name prof_qwen
  python -m eroof.run_profile --model sd15   --name prof_sd15
  python -m eroof.run_profile --model pixart --name prof_pixart

No power is read. Each setting runs once without the profiler (warm-up), then once
under torch.profiler with CPU and CUDA activity, input shapes and FLOP estimates.
Every phase call is a profiler range named "phase:<phase>:<n>", set by the same
hooks as the measuring jobs. Output per setting: <setting>.json.gz (Chrome trace
format, opens in Perfetto or chrome://tracing) and <setting>_top_ops.txt (the
operations that take the most GPU time). meta.json records the GPU and versions.
Diffusion runs 4 denoising steps; per-step work does not depend on the step count.
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from . import meta, models, prompts
from .marks import mark_diffusion_pipeline, mark_llm
from .paths import runs_dir
from .run_llm import chat_inputs

SETTINGS = {"qwen": [{"batch": b, "out_len": 128} for b in (1, 4, 16, 64)],
            "sd15": [{"batch": b, "res": 512} for b in (1, 4, 16)] + [{"batch": 1, "res": 768}],
            "pixart": [{"batch": b, "res": 512} for b in (1, 4, 16)]}
STEPS = 4


class PhaseRanges:
    """Event-log stand-in for the marks hooks: every phase call becomes one profiler
    range. No synchronize: kernels are tied to their phase through the CPU call
    that launched them."""

    def __init__(self):
        self.stack = []
        self.calls: dict[str, int] = {}

    def mark(self, phase: str, edge: str, step: int = 0, force: bool = False) -> None:
        if edge == "start":
            rf = record_function(f"phase:{phase}:{self.calls.get(phase, 0)}")
            rf.__enter__()
            self.stack.append((phase, rf))
        else:
            p, rf = self.stack.pop()
            rf.__exit__(None, None, None)
            self.calls[p] = self.calls.get(p, 0) + 1

    @contextmanager
    def span(self, phase: str, step: int = 0, force: bool = False):
        self.mark(phase, "start", step)
        try:
            yield
        finally:
            self.mark(phase, "end", step)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _profiled(fn, path_stem, ranges: PhaseRanges) -> dict:
    """Run fn under the profiler, write the trace and the top-operations table."""
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
    t0 = time.perf_counter()
    with profile(activities=acts, record_shapes=True, with_flops=True) as prof:
        fn()
        _sync()
    wall = time.perf_counter() - t0
    prof.export_chrome_trace(str(path_stem) + ".json.gz")
    key = "self_cuda_time_total" if torch.cuda.is_available() else "self_cpu_time_total"
    (path_stem.parent / (path_stem.name + "_top_ops.txt")).write_text(
        prof.key_averages().table(sort_by=key, row_limit=40))
    return {"wall_s_profiled": wall, "phase_calls": dict(ranges.calls)}


def profile_llm(tok, model, settings, max_in, out) -> list[dict]:
    pool = prompts.llm_prompts()
    rows = []
    for st in settings:
        enc = chat_inputs(tok, prompts.take(pool, st["batch"], 0), max_in, model.device)  # as run_llm
        gen = dict(max_new_tokens=st["out_len"], min_new_tokens=st["out_len"])  # greedy, exact length
        with torch.no_grad():
            model.generate(**enc, **gen)  # warm-up, not profiled
        _sync()
        ranges = PhaseRanges()
        hh = mark_llm(ranges, model)
        name = f"batch{st['batch']}_out_len{st['out_len']}"
        try:
            with torch.no_grad():
                info = _profiled(lambda: model.generate(**enc, **gen), out / name, ranges)
        finally:
            hh.remove()
        rows.append({"model": "qwen", **st, "setting": name, **info})
        print(f"[profile] qwen {name}: {info}", flush=True)
    return rows


def profile_diffusion(model_name, pipe, settings, steps, out) -> list[dict]:
    pool = prompts.image_prompts()
    rows = []
    for st in settings:
        kw = models.pipe_kwargs(pipe, prompts.take(pool, st["batch"], 0), steps=steps, res=st["res"],
                                seed=0, output_type="np")
        with torch.no_grad():
            pipe(**kw)  # warm-up, not profiled
        _sync()
        ranges = PhaseRanges()
        marks = mark_diffusion_pipeline(ranges, pipe)
        kw = models.pipe_kwargs(pipe, prompts.take(pool, st["batch"], 0), steps=steps, res=st["res"],
                                seed=0, output_type="np")  # a fresh generator: same images
        name = f"batch{st['batch']}_steps{steps}_res{st['res']}"
        try:
            with torch.no_grad():
                info = _profiled(lambda: pipe(**kw), out / name, ranges)
        finally:
            for m in marks:
                m.remove() if hasattr(m, "remove") else m()
        rows.append({"model": model_name, **st, "steps": steps, "setting": name, **info})
        print(f"[profile] {model_name} {name}: {info}", flush=True)
    return rows


def main(argv=None, loaded=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen", "sd15", "pixart"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--quick", action="store_true", help="first quick setting only, 2 steps (Mac tests)")
    a = ap.parse_args(argv)
    cfg = models.sweep_config()
    out = runs_dir() / a.name
    out.mkdir(parents=True, exist_ok=False)  # never overwrite a trace
    if a.quick:
        settings = models.settings_for(a.model, cfg, True)[:1]
        steps = 2
    else:
        settings, steps = SETTINGS[a.model], STEPS
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    info = {"model": a.model, "gpu": gpu, "versions": meta._versions(), **meta._revision(),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "settings": settings, "steps": steps, "profiler": "torch.profiler, CPU+CUDA, record_shapes, with_flops"}
    (out / "meta.json").write_text(json.dumps(info, indent=2, default=str))
    if a.model == "qwen":
        tok, model = loaded or models.load_llm()
        rows = profile_llm(tok, model, settings, cfg["llm_max_input_tokens"], out)
    else:
        pipe = loaded or models.load_diffusion(a.model)
        rows = profile_diffusion(a.model, pipe, settings, steps, out)
    (out / "summary.json").write_text(json.dumps(rows, indent=2, default=str))
    return rows


if __name__ == "__main__":
    main()
