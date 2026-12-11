"""One measurement session = one SLURM job (or array task).

Layout of a session folder (under $ER_DATA/runs/<name>/):
  trace.parquet   raw monitor samples, never edited (built at the end from
                  trace_part*.parquet checkpoints; if a job is killed, the parts remain
                  and label.load joins them)
  events.parquet  phase marks (t, phase, edge, step, run_id, energy_mj)
  runs.csv        one row per measured run: settings, start/end, counter energy
  blocks.csv      calibration blocks (calibration job only)
  meta.json       hardware, software, SLURM job facts (no user names), sensor and settings
  monitor_gaps.json
Every job follows the same order: idle, warm-up, anchor, the runs in random
order with idle gaps, then idle again. The anchor (one GEMM and one streaming
block) is what lets jobs on different V100s be compared.
"""

from __future__ import annotations

import json
import os
import random
import signal
import sys
import time
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from . import meta as meta_mod
from .marks import EventLog
from .monitor import PowerMonitor, _atomic_parquet, combine_parts


class Session:
    def __init__(self, out_dir: Path, interval_ms: float = 10.0, backend=None,
                 settings: Optional[dict] = None):
        self.out = Path(out_dir)
        if list(self.out.glob("trace*.parquet")):
            raise FileExistsError(f"{self.out} already holds a trace; refusing to mix two runs")
        self.out.mkdir(parents=True, exist_ok=True)
        self.mon = PowerMonitor(interval_ms=interval_ms, **({"backend": backend} if backend else {}))
        self.log = EventLog(clock=self.mon.clock, energy_fn=self.mon.read_energy_mj)
        self.settings = settings or {}
        self.runs: list[dict] = []
        self.blocks: list[dict] = []

    # ------------------------------------------------------------------ lifecycle
    def __enter__(self) -> "Session":
        self._closed = False
        # SLURM sends SIGTERM before the time limit (the job files use --signal=B:TERM@120
        # and exec python): stop the monitor, write everything, exit.
        def on_term(signum, frame):
            # do no work inside the handler (it may interrupt a library holding a lock);
            # raising unwinds the stack and __exit__ saves everything
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            print("[session] SIGTERM: stopping and saving", flush=True)
            raise SystemExit(143)

        try:
            signal.signal(signal.SIGTERM, on_term)
        except ValueError:  # not in the main thread (tests)
            pass
        # hand the Python lock to the monitor thread within 1 ms instead of 5 ms
        import pyarrow.parquet  # noqa: F401  (load it now, not during the first save)

        self._switch = sys.getswitchinterval()
        sys.setswitchinterval(0.001)
        self.meta = meta_mod.collect(self.mon.backend, self.settings)
        self.meta["sampling_interval_ms"] = self.mon.interval_ms
        self._write_json("meta.json", self.meta)
        self.mon.start()
        time.sleep(0.5)
        return self

    def __exit__(self, *exc) -> None:
        time.sleep(0.5)
        self.close()

    def close(self) -> None:
        """Final save, once (the SIGTERM handler and __exit__ may both call it)."""
        if self._closed:
            return
        try:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)  # a second SIGTERM must not cut the save
        except ValueError:
            pass
        self.mon.stop()
        sys.setswitchinterval(self._switch)
        self.checkpoint()
        combine_parts(self.out)
        ev = self.log.frame()
        cp = ev[ev["phase"] == "checkpoint"].sort_values("t")
        windows = list(zip(cp[cp["edge"] == "start"]["t"], cp[cp["edge"] == "end"]["t"]))
        self._write_json("monitor_gaps.json", self.mon.gap_stats(exclude=windows))
        self._closed = True  # only after everything was written

    def checkpoint(self) -> None:
        """Write new monitor rows as a part file, plus the (small) events, runs and blocks."""
        self.mon.save_part(self.out)
        _atomic_parquet(self.log.frame(), self.out / "events.parquet")
        for name, rows in (("runs", self.runs), ("blocks", self.blocks)):
            if rows:
                tmp = self.out / f"{name}.csv.tmp"
                pd.DataFrame(rows).to_csv(tmp, index=False)
                os.replace(tmp, self.out / f"{name}.csv")

    def marked_checkpoint(self) -> None:
        """Checkpoint during idle time, marked so the gap check can leave it out."""
        with self.log.span("checkpoint", force=True):
            self.checkpoint()

    def _write_json(self, name: str, obj: dict) -> None:
        (self.out / name).write_text(json.dumps(obj, indent=2, default=str))

    # ------------------------------------------------------------------ building blocks
    def idle(self, seconds: float, label: str = "idle") -> None:
        with self.log.span(label, force=True):
            time.sleep(seconds)

    def warmup(self, seconds: float) -> None:
        from .microbench import busy_gemm

        with self.log.span("warmup", force=True):
            busy_gemm(seconds)

    def anchor(self, gemm_s: float = 60.0, stream_s: float = 30.0) -> None:
        """Same two blocks in every job, so P_static can be compared across GPUs."""
        from .microbench import gemm_block, stream_block

        self.log.run_id = "anchor"
        self.blocks.append(gemm_block(self.log, 8192, 8192, 8192, gemm_s, block_id="anchor_gemm",
                                      phase="anchor_gemm"))
        self.blocks.append(stream_block(self.log, "copy", 1 << 30, stream_s, block_id="anchor_stream",
                                        phase="anchor_stream"))
        self.log.run_id = ""

    def standard_start(self, idle_s=60.0, warmup_s=120.0, anchor=True):
        self.idle(idle_s, "idle_start")
        self.warmup(warmup_s)
        if anchor:
            self.anchor()

    def standard_end(self, idle_s=60.0):
        self.idle(idle_s, "idle_end")

    def run(self, run_id: str, setting: dict, fn: Callable[[], dict], marks: bool = True,
            gap_s: float = 10.0) -> dict:
        """Measure one request. ``fn`` does the work and returns extra columns
        (tokens, images...). Phase marks inside fn follow ``marks``; the run
        boundaries are always marked so the no-marks overhead check works.
        If the GPU runs out of memory, the run is recorded with status "oom" and the
        job moves on to the next setting; any other error stops the job."""
        self.log.run_id = run_id
        self.log.enabled = marks
        e0 = self.mon.read_energy_mj()
        self.log.mark("run", "start", force=True)
        t0 = self.log.rows[-1]["t"]
        status, extra = "ok", {}
        try:
            extra = fn() or {}
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ != "OutOfMemoryError" and "out of memory" not in str(e).lower():
                raise
            status = "oom"
            print(f"[run] {run_id}: out of GPU memory, setting skipped", flush=True)
            _empty_cuda_cache()
        finally:
            self.log.enabled = True
            self.log.mark("run", "end", force=True)
            self.log.run_id = ""
        t1 = self.log.rows[-1]["t"]
        e1 = self.mon.read_energy_mj()
        energy = (e1 - e0) / 1000.0 if (e0 >= 0 and e1 >= 0) else float("nan")
        row = {"run_id": run_id, **setting, "marks": marks, "status": status, "t_start": t0,
               "t_end": t1, "duration_s": t1 - t0, "counter_energy_j": energy, **extra}
        self.runs.append(row)
        print(f"[run] {run_id} {setting} marks={marks} {status} {t1 - t0:.2f}s {energy:.1f}J", flush=True)
        if len(self.runs) % 10 == 0:
            self.marked_checkpoint()  # a crash or kill loses at most ten runs
        if gap_s:
            self.idle(gap_s, "gap")
        return row


def _empty_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def make_plan(settings: list[dict], repeats: int, seed: int, nomark_repeats: int = 1) -> list[dict]:
    """Every setting x repeat, plus ``nomark_repeats`` runs without phase marks,
    shuffled with a fixed seed. Saved with the session for reproducibility."""
    plan = []
    for s in settings:
        for r in range(repeats):
            plan.append({**s, "rep": r, "marks": True})
        for r in range(nomark_repeats):
            plan.append({**s, "rep": repeats + r, "marks": False})
    random.Random(seed).shuffle(plan)
    return plan


def run_id_of(p: dict, keys: list[str]) -> str:
    return "_".join(f"{k}{p[k]}" for k in keys) + f"_r{p['rep']}" + ("" if p["marks"] else "_nomark")
