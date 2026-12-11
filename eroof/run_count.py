"""Count FLOPs, bytes and ops per phase for every sweep setting. No timing, no
power: this is the input to the predictions, so it may run before the lock.

  python -m eroof.run_count --model qwen   --name counts_qwen
  python -m eroof.run_count --model sd15   --name counts_sd15
  python -m eroof.run_count --model pixart --name counts_pixart

Diffusion settings run with 2 denoising steps; per-step counts do not depend on
the step count, so per-call numbers are exact. The output, counts.csv, has one
row per (setting, phase) with totals and the number of calls.
"""

from __future__ import annotations

import argparse

import pandas as pd
import torch

from . import models, prompts
from .counting import CountMode, PhaseSetter
from .marks import mark_diffusion_pipeline, mark_llm
from .paths import runs_dir
from .run_llm import chat_inputs


def _is_oom(e: Exception) -> bool:
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


def _skip(model: str, st: dict, e: Exception) -> dict:
    print(f"[count] {model} {st}: out of GPU memory, setting skipped", flush=True)
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    nan = float("nan")
    return {"model": model, **st, "phase": "oom", "flops": nan, "flops_tc": nan, "flops_simt": nan,
            "bytes": nan, "bytes_out_mm": nan, "bytes_small": nan, "n_ops": 0, "calls": 0}


def count_llm(tok, model, settings, max_in) -> list[dict]:
    rows = []
    pool = prompts.llm_prompts()
    for st in settings:
        b, L = st["batch"], st["out_len"]
        enc = chat_inputs(tok, prompts.take(pool, b, 0), max_in, model.device)  # same prompts as run_llm
        mode = CountMode()
        ps = PhaseSetter(mode)
        hh = mark_llm(ps, model)
        try:
            with torch.no_grad(), mode:
                model.generate(**enc, max_new_tokens=L, min_new_tokens=L)  # greedy, exactly L tokens
        except Exception as e:  # noqa: BLE001
            if not _is_oom(e):
                raise
            rows.append(_skip("qwen", st, e))
            continue
        finally:
            hh.remove()
        for r in mode.table():
            rows.append({"model": "qwen", **st, **r, "calls": ps.calls.get(r["phase"], 0),
                         "in_tokens": int(enc.input_ids.shape[1]),
                         "flop_formula_errors": sum(mode.flop_errors.values())})
    return rows


def count_diffusion(name, pipe, settings) -> list[dict]:
    """Two requested steps; the denoiser's call count (scheduler-dependent: PNDM makes
    steps + 1 calls) is in the calls column, so per-call numbers are exact."""
    rows = []
    pool = prompts.image_prompts()
    for st in settings:
        b, res = st["batch"], st["res"]
        mode = CountMode()
        ps = PhaseSetter(mode)
        marks = mark_diffusion_pipeline(ps, pipe)
        kw = models.pipe_kwargs(pipe, prompts.take(pool, b, 0), steps=2, res=res, seed=0, output_type="np")
        try:
            with torch.no_grad(), mode:
                result = pipe(**kw)
        except Exception as e:  # noqa: BLE001
            if not _is_oom(e):
                raise
            rows.append(_skip(name, st, e))
            continue
        finally:
            for m in marks:
                m.remove() if hasattr(m, "remove") else m()
        # the probe's only half-precision run of PixArt-alpha before the lock: check its numbers
        models.check_finite_images(result, f"{name} batch {b} at {res}px")
        for r in mode.table():
            rows.append({"model": name, **st, **r, "calls": ps.calls.get(r["phase"], 0), "requested_steps": 2,
                         "flop_formula_errors": sum(mode.flop_errors.values())})
    return rows


def main(argv=None, loaded=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen", "sd15", "pixart"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    cfg = models.sweep_config()
    settings = models.settings_for(a.model, cfg, a.quick)
    if a.model == "qwen":
        tok, model = loaded or models.load_llm()
        rows = count_llm(tok, model, settings, cfg["llm_max_input_tokens"])
    else:
        pipe = loaded or models.load_diffusion(a.model)
        # one entry per (batch, res); the step count does not change per-call numbers
        uniq = {(s["batch"], s["res"]): s for s in settings}
        rows = count_diffusion(a.model, pipe, list(uniq.values()))
    out = runs_dir() / a.name
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "counts.csv", index=False)
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    main()
