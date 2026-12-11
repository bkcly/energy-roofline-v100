"""Calibration job: microbenchmarks for the energy roofline fit and the sensor test.

  python -m eroof.run_calibration --name calib_<jobid>
  python -m eroof.run_calibration --name test --quick

Order: idle, warm-up, anchor, then every block `repeats` times, each round in its
own random order (3 s idle between blocks), then the drift block (idle, then one
long block below the power cap: power against temperature at constant work, not
used in the fit), then the square waves, then idle.
"""

from __future__ import annotations

import argparse

from . import microbench as mb
from .models import sweep_config
from .paths import runs_dir
from .session import Session


def drift_block(s: Session, seconds: float, n_bytes: int) -> dict:
    """One long FMA block (CUDA cores, well below the cap); a copy block if Triton is missing."""
    s.log.run_id = "drift"
    row = mb.fma_block(s.log, 32, 1 << 26, seconds, phase="drift")
    if row is None:
        row = mb.stream_block(s.log, "copy", n_bytes, seconds, phase="drift")
    s.log.run_id = ""
    return dict(row, kind="drift", block_id="drift_" + row["block_id"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    cfg = sweep_config()
    q = cfg["quick"] if a.quick else cfg
    c = cfg["calibration"]
    periods = c["square_periods_quick"] if a.quick else c["square_periods_s"]
    repeats = 2 if a.quick else c["repeats"]
    gap = 0.2 if a.quick else c["gap_s"]
    drift_idle, drift_s = (0.2, 0.5) if a.quick else (c["drift_idle_s"], c["drift_seconds"])

    with Session(runs_dir() / a.name, cfg["interval_ms"], settings={"calibration": c, "quick": a.quick}) as s:
        s.standard_start(q["idle_start_s"], q["warmup_s"], anchor=not a.quick)
        blocks = mb.calibration_plan(quick=a.quick)
        for rep in range(repeats):
            for spec in mb.shuffled(blocks, cfg["seed"] + rep):
                s.log.run_id = f"{mb.block_name(spec)}_r{rep}"
                row = mb.run_block(s.log, spec)
                if row is not None:
                    row["rep"] = rep
                    s.blocks.append(row)
                    print(f"[block] {s.log.run_id} {row['elapsed_s']:.1f}s iters={row['iters']}", flush=True)
                s.log.run_id = ""
                s.idle(gap, "gap")
            s.marked_checkpoint()  # after each round of blocks
        s.idle(drift_idle, "drift_idle")
        row = drift_block(s, drift_s, (1 << 22) if a.quick else (1 << 30))
        s.blocks.append(row)
        print(f"[block] {row['block_id']} {row['elapsed_s']:.1f}s iters={row['iters']}", flush=True)
        s.idle(gap, "gap")
        s.marked_checkpoint()
        for period in periods:
            s.log.run_id = f"sq_{period}"
            row = mb.square_wave(s.log, period, c["square_seconds"])
            s.blocks.append(row)
            s.log.run_id = ""
            s.idle(gap, "gap")
        s.standard_end(q["idle_end_s"])


if __name__ == "__main__":
    main()
