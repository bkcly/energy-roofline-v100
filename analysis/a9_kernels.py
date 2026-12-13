"""Step A9 (laptop): GPU time per phase by kind of task, from the profiling traces.
AFTER-THE-FACT analysis: it uses the locked model's numbers but is not a locked test.

  python analysis/a9_kernels.py --traces $ER_DATA/runs/prof_*_<jobid>

For every phase call in every trace, the GPU time is split into matrix tasks (matrix
multiplies, attention, convolutions), other tasks (elementwise, normalization, copies)
and idle time. A "task-mix" power estimate then gives matrix tasks the cap, other tasks
the locked formula's power at the memory ceiling, and idle time P_static:

    P_mix = (t_matrix * P_cap + t_other * (P_static + e_byte * B_ceil) + t_idle * P_static) / T

It is compared with the measured phase power, for phases the locked roofline put at the
cap, to test whether capping the phase average is what makes those predictions high.
Writes kernel_phases.csv and kernel_mix_vs_measured.csv in the analysis folder.
"""

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from eroof import roofline  # noqa: E402
from eroof.paths import analysis_dir, lock_dir  # noqa: E402

MATRIX = re.compile(r"gemm|cutlass::Kernel|fmha|xmma|884", re.I)
NOT_MATRIX = re.compile(r"splitKreduce|nchwToNhwc|nhwcToNchw", re.I)
SETTING = re.compile(r"batch(\d+)_(?:out_len(\d+)|steps(\d+)_res(\d+))")


def kind(name: str) -> str:
    return "matrix" if MATRIX.search(name) and not NOT_MATRIX.search(name) else "other"


def phase_calls(trace_path: Path) -> pd.DataFrame:
    ev = json.load(gzip.open(trace_path))["traceEvents"]
    ranges = [e for e in ev if e.get("cat") == "gpu_user_annotation" and e.get("name", "").startswith("phase:")]
    ks = sorted((e for e in ev if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    starts = np.array([k["ts"] for k in ks])
    rows = []
    for r in ranges:
        _, phase, n = r["name"].split(":")
        a, b = r["ts"], r["ts"] + r["dur"]
        t = {"matrix": 0.0, "other": 0.0}
        for k in ks[np.searchsorted(starts, a, "left"):np.searchsorted(starts, b, "right")]:
            t[kind(k["name"])] += max(0.0, min(k["ts"] + k["dur"], b) - max(k["ts"], a))
        busy = t["matrix"] + t["other"]
        rows.append({"phase": phase, "call": int(n), "T_ms": r["dur"] / 1e3, "matrix_ms": t["matrix"] / 1e3,
                     "other_ms": t["other"] / 1e3, "idle_ms": max(0.0, r["dur"] - busy) / 1e3})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", nargs="+", required=True, help="prof_<model>_<jobid> folders")
    ap.add_argument("--lock", default=str(lock_dir() / "roofline_v100.json"))
    a = ap.parse_args(argv)
    m = roofline.read_lock(Path(a.lock))["content"]["fit"]
    p_mem = m["P_static"] + m["e_byte"] * m["B_ceil"]
    rows = []
    for d in map(Path, a.traces):
        model = d.name.split("_")[1]
        for f in sorted(d.glob("*.json.gz")):
            s = SETTING.match(f.name)
            df = phase_calls(f)
            df["model"], df["batch"] = model, int(s.group(1))
            df["out_len"] = float(s.group(2)) if s.group(2) else np.nan
            df["res"] = float(s.group(4)) if s.group(4) else np.nan
            rows.append(df)
    calls = pd.concat(rows, ignore_index=True)
    keys = ["model", "batch", "res", "phase"]
    g = calls.groupby(keys, dropna=False)[["T_ms", "matrix_ms", "other_ms", "idle_ms"]].median().reset_index()
    for c in ("matrix", "other", "idle"):
        g[f"share_{c}"] = g[f"{c}_ms"] / g["T_ms"]
    g["P_mix_w"] = (g["share_matrix"] * m["power_limit"] + g["share_other"] * p_mem + g["share_idle"] * m["P_static"])
    out = analysis_dir()
    g.to_csv(out / "kernel_phases.csv", index=False)

    meas = []
    for tag in ("seen", "pixart"):
        p = out / f"measured_{tag}.csv"
        if p.exists():
            meas.append(pd.read_csv(p))
    if meas:
        ms = pd.concat(meas, ignore_index=True)
        ms["P_meas_w"] = ms["E_meas_j"] / ms["T_meas_s"]
        ms = ms.groupby(keys, dropna=False)["P_meas_w"].median().reset_index()
        j = g.merge(ms, on=keys, how="inner")
        j["P_cap_w"] = m["power_limit"]
        j["err_cap"] = j["P_cap_w"] / j["P_meas_w"] - 1
        j["err_mix"] = j["P_mix_w"] / j["P_meas_w"] - 1
        j.to_csv(out / "kernel_mix_vs_measured.csv", index=False)
        print(j[keys + ["share_matrix", "share_other", "share_idle", "P_meas_w", "P_mix_w", "err_cap", "err_mix"]]
              .round(3).to_string(index=False))
    else:
        print(g.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
