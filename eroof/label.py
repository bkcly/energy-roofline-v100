"""From raw trace + events to labeled samples, phase energies and checks.

The raw trace is never modified. Energy over an interval is the integral of the
chosen power column, shifted by the sensor lag (the sensor reports a moment
late, so the power of an interval [t0, t1] shows up in [t0+lag, t1+lag]).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- loading
def load(session_dir: str | Path) -> dict:
    """One session. If the job was killed before it joined its checkpoint parts into
    trace.parquet, the parts are joined here. Runs that ran out of GPU memory
    (status "oom") are kept in ``runs_all`` and left out of ``runs``."""
    d = Path(session_dir)
    if (d / "trace.parquet").exists():
        trace = pd.read_parquet(d / "trace.parquet")
    else:
        parts = sorted(d.glob("trace_part*.parquet"))
        trace = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True).sort_values("t")
    s = {"dir": d, "trace": trace.reset_index(drop=True),
         "events": pd.read_parquet(d / "events.parquet"),
         "meta": json.loads((d / "meta.json").read_text())}
    for name in ("runs", "blocks"):
        p = d / f"{name}.csv"
        s[name] = pd.read_csv(p) if p.exists() else pd.DataFrame()
    s["runs_all"] = s["runs"]
    if "status" in s["runs"]:
        s["runs"] = s["runs"][s["runs"]["status"] == "ok"].reset_index(drop=True)
    return s


def power_column(trace: pd.DataFrame) -> str:
    """Instantaneous field if the driver gives it (needed on H200, where
    power_w is a 1 s average), otherwise the polled value (fine on V100)."""
    inst = trace["power_inst_w"]
    return "power_inst_w" if inst.notna().mean() > 0.95 else "power_w"


# ----------------------------------------------------------------------------- energy
def cumulative(trace: pd.DataFrame, col: str):
    t = trace["t"].to_numpy(float)
    p = trace[col].to_numpy(float)
    ok = ~np.isnan(p)
    t, p = t[ok], p[ok]
    e = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(t))])
    return t, e


def energy_between(cum, t0: float, t1: float, lag: float = 0.0) -> float:
    t, e = cum
    return float(np.interp(t1 + lag, t, e) - np.interp(t0 + lag, t, e))


# ----------------------------------------------------------------------------- intervals
def intervals(events: pd.DataFrame) -> pd.DataFrame:
    """Pair start/end marks into rows: run_id, phase, step, t0, t1."""
    rows = []
    ev = events.sort_values("t", kind="stable")
    for (run_id, phase), g in ev.groupby(["run_id", "phase"], sort=False):
        starts = g[g["edge"] == "start"]
        ends = g[g["edge"] == "end"]
        for (_, a), (_, b) in zip(starts.iterrows(), ends.iterrows()):
            ok = a["energy_mj"] >= 0 and b["energy_mj"] >= 0
            rows.append({"run_id": run_id, "phase": phase, "step": a["step"], "t0": a["t"], "t1": b["t"],
                         "counter_j": (b["energy_mj"] - a["energy_mj"]) / 1000.0 if ok else float("nan")})
    return pd.DataFrame(rows).sort_values("t0").reset_index(drop=True)


def label_samples(trace: pd.DataFrame, events: pd.DataFrame, lag: float) -> pd.DataFrame:
    """Each sample gets the phase of the most recent inner mark (plotting only)."""
    inner = events[~events["phase"].isin(["run"])].sort_values("t")
    tr = trace.sort_values("t").copy()
    slow = [c for c in ("temperature_c", "util_gpu_pct", "util_mem_pct", "clock_sm_mhz",
                        "clock_mem_mhz", "throttle_reasons") if c in tr]
    tr[slow] = tr[slow].ffill()  # read every 100 ms; carry the last value forward
    tr["t_label"] = tr["t"] - lag
    lab = pd.merge_asof(tr, inner[["t", "phase", "edge", "step", "run_id"]].rename(columns={"t": "t_label"}),
                        on="t_label", direction="backward")
    lab.loc[lab["edge"] == "end", "phase"] = "between"
    return lab.drop(columns=["edge"])


# ----------------------------------------------------------------------------- tables
def idle_power(s: dict, lag: float = 0.0, col: str | None = None, skip_s: float = 5.0) -> dict:
    """The GPU's resting power in this session (median watts):
    idle_w      during the marked idle at the start, after skip_s seconds of settling
                (the GPU at rest; the reference for energy above idle)
    hot_idle_w  during the 10 s gaps between runs, after 1 s (resting just after work)"""
    col = col or power_column(s["trace"])
    t = s["trace"]["t"].to_numpy(float)
    p = s["trace"][col].to_numpy(float)
    iv = intervals(s["events"])

    def median_over(rows, skip):
        for sk in (skip, 0.0):  # very short idles (quick test runs): use all of it
            m = np.zeros(len(t), dtype=bool)
            for a, b in zip(rows["t0"], rows["t1"]):
                m |= (t >= a + sk + lag) & (t <= b + lag)
            v = p[m & ~np.isnan(p)]
            if len(v):
                return float(np.median(v))
        return float("nan")

    return {"idle_w": median_over(iv[iv["phase"] == "idle_start"], skip_s),
            "hot_idle_w": median_over(iv[iv["phase"] == "gap"], 1.0)}


def phase_table(s: dict, lag: float, col: str | None = None) -> pd.DataFrame:
    """One row per (run_id, phase): calls, time, energy, mean power, per call."""
    col = col or power_column(s["trace"])
    cum = cumulative(s["trace"], col)
    iv = intervals(s["events"])
    iv = iv[~iv["phase"].isin(["run", "gap"])]
    iv["energy_j"] = [energy_between(cum, a, b, lag) for a, b in zip(iv["t0"], iv["t1"])]
    iv["dur_s"] = iv["t1"] - iv["t0"]
    g = iv.groupby(["run_id", "phase"]).agg(calls=("step", "size"), time_s=("dur_s", "sum"),
                                            energy_j=("energy_j", "sum"), counter_j=("counter_j", "sum"),
                                            min_call_s=("dur_s", "min")).reset_index()
    g["power_w"] = g["energy_j"] / g["time_s"]
    g["time_per_call_s"] = g["time_s"] / g["calls"]
    g["energy_per_call_j"] = g["energy_j"] / g["calls"]
    # energy above idle: what the work itself costs beyond the GPU's resting power
    g["idle_w"] = idle_power(s, lag, col)["idle_w"]
    g["energy_above_idle_j"] = g["energy_j"] - g["idle_w"] * g["time_s"]
    g["energy_above_idle_per_call_j"] = g["energy_above_idle_j"] / g["calls"]
    g["power_col"] = col
    return g


def run_table(s: dict, lag: float, col: str | None = None) -> pd.DataFrame:
    """runs.csv plus the integrated energy of each whole run, and loop per-call values."""
    col = col or power_column(s["trace"])
    cum = cumulative(s["trace"], col)
    r = s["runs"].copy()
    if r.empty:
        return r
    r["integrated_energy_j"] = [energy_between(cum, a, b, lag) for a, b in zip(r["t_start"], r["t_end"])]
    r["mean_power_w"] = r["integrated_energy_j"] / r["duration_s"]
    r["idle_w"] = idle_power(s, lag, col)["idle_w"]
    r["energy_above_idle_j"] = r["integrated_energy_j"] - r["idle_w"] * r["duration_s"]
    if "n_calls" in r:
        r["energy_per_call_j"] = r["integrated_energy_j"] / r["n_calls"]
        r["energy_above_idle_per_call_j"] = r["energy_above_idle_j"] / r["n_calls"]
        r["time_per_call_s"] = r["duration_s"] / r["n_calls"]
    r["power_col"] = col
    return r


def block_table(s: dict, lag: float, settle_s: float, col: str | None = None) -> pd.DataFrame:
    """Calibration blocks with mean power over [t_start + settle, t_end] and rates."""
    col = col or power_column(s["trace"])
    cum = cumulative(s["trace"], col)
    b = s["blocks"]
    b = b[b["kind"] != "square"].copy()
    t0 = b["t_start"] + settle_s
    b["power_w"] = [energy_between(cum, a, c, lag) / (c - a) for a, c in zip(t0, b["t_end"])]
    for k in ("flops_tc", "flops_simt", "bytes", "n_ops"):
        b[k.replace("flops", "F").replace("bytes", "B") + "_rate"] = b[k] / b["elapsed_s"]
    b["B_out_rate"] = (b["bytes_out_mm"] / b["elapsed_s"]) if "bytes_out_mm" in b else np.nan
    b["intensity"] = (b["flops_tc"] + b["flops_simt"]) / b["bytes"].replace(0, np.nan)
    b = b.join(block_state(s["trace"], t0, b["t_end"]))
    b["power_col"] = col
    return b


def block_state(trace: pd.DataFrame, t0: pd.Series, t1: pd.Series) -> pd.DataFrame:
    """Per block: share of the slow readings (every 100 ms) with the power-cap
    throttle reason (bit 0x4) set, mean SM clock and mean temperature. Missing or failed
    readings (NaN, -1) are left out; a block with none gets NaN."""
    t = trace["t"].to_numpy(float)
    cols = {c: trace[c].to_numpy(float) if c in trace else np.full(len(t), np.nan)
            for c in ("throttle_reasons", "clock_sm_mhz", "temperature_c")}
    rows = []
    for a, c in zip(t0, t1):
        m = (t >= a) & (t <= c)
        thr = cols["throttle_reasons"][m]
        thr = thr[~np.isnan(thr) & (thr >= 0)].astype(np.int64)
        clk = cols["clock_sm_mhz"][m]
        clk = clk[~np.isnan(clk) & (clk >= 0)]
        tmp = cols["temperature_c"][m]
        tmp = tmp[~np.isnan(tmp) & (tmp >= 0)]
        rows.append({"cap_share": float(((thr & 0x4) != 0).mean()) if len(thr) else np.nan,
                     "clock_sm_mean_mhz": float(clk.mean()) if len(clk) else np.nan,
                     "temperature_mean_c": float(tmp.mean()) if len(tmp) else np.nan})
    return pd.DataFrame(rows, index=t0.index)


# ----------------------------------------------------------------------------- checks
def run_gaps(s: dict, th: dict) -> pd.DataFrame:
    """Gaps between readings inside each run. Marked runs and loops (the runs
    whose readings are added up) are set aside when a gap exceeds max_gap_ms or more than
    max_frac_gaps_over_2x of their gaps are longer than twice the interval. Unmarked runs
    are only reported: they are checked with the energy counter and the clock."""
    r = s["runs"]
    if r.empty:
        return pd.DataFrame(columns=["run_id", "max_gap_ms", "frac_over_2x", "scored", "set_aside"])
    t = s["trace"]["t"].to_numpy(float)
    lim_ms = 2 * float(s["meta"].get("sampling_interval_ms") or 10.0)
    rows = []
    for _, x in r.iterrows():
        # the readings from the last one at or before the start to the first one at or after
        # the end: the gaps that cover any part of the run, also for runs shorter than a gap
        i0 = max(int(np.searchsorted(t, x["t_start"], "right")) - 1, 0)
        i1 = min(int(np.searchsorted(t, x["t_end"], "left")), len(t) - 1)
        g = np.diff(t[i0:i1 + 1]) * 1000.0
        mx = float(g.max()) if len(g) else float("nan")
        frac = float((g > lim_ms).mean()) if len(g) else float("nan")
        scored = bool(x.get("marks", True)) or x.get("kind") == "loop"
        bad = (not len(g)) or mx > th["max_gap_ms"] or frac > th["max_frac_gaps_over_2x"]
        rows.append({"run_id": x["run_id"], "max_gap_ms": mx, "frac_over_2x": frac,
                     "scored": scored, "set_aside": bool(scored and bad)})
    return pd.DataFrame(rows)


def checks(s: dict, lag: float, th: dict, col: str | None = None) -> dict:
    """The three energy-accounting checks (thresholds frozen in configs/checks.yaml).
    Check 3 (reading gaps) is per run; the session summary is kept for the report."""
    out = {}
    gaps = json.loads((s["dir"] / "monitor_gaps.json").read_text()) if (s["dir"] / "monitor_gaps.json").exists() else {}
    rg = run_gaps(s, th)
    out["runs_set_aside"] = rg.loc[rg["set_aside"], "run_id"].tolist()
    out["gaps_ok"] = not out["runs_set_aside"]
    out["gaps"] = gaps
    out["max_gap_ms_scored_runs"] = float(rg.loc[rg["scored"], "max_gap_ms"].max()) if rg["scored"].any() else None
    r = run_table(s, lag, col)
    if r.empty:
        return out
    long = r[(r["duration_s"] >= th["min_run_s_for_counter_check"]) & r["counter_energy_j"].notna()]
    ratio = (long["integrated_energy_j"] / long["counter_energy_j"] - 1).abs()
    out["counter_max_dev"] = float(ratio.max()) if len(ratio) else None
    out["counter_ok"] = None if not len(ratio) else bool(ratio.max() <= th["counter_vs_integrated_tol"])
    req = r[r.get("kind", pd.Series("request", index=r.index)) == "request"]
    keys = [k for k in ("batch", "out_len", "steps", "res") if k in req]
    over = []
    for _, g in req.groupby(keys):
        m, n = g[g["marks"]], g[~g["marks"]]
        if len(m) and len(n):
            # energy from the counter: unmarked runs can have reading gaps
            ecol = "counter_energy_j" if g["counter_energy_j"].notna().all() else "integrated_energy_j"
            over.append({**dict(zip(keys, g.iloc[0][keys])),
                         "time_dev": float(n["duration_s"].mean() / m["duration_s"].mean() - 1),
                         "energy_dev": float(n[ecol].mean() / m[ecol].mean() - 1), "energy_source": ecol})
    out["marks_overhead"] = over
    out["marks_ok"] = None if not over else all(abs(o["time_dev"]) <= th["marks_overhead_tol"]
                                         and abs(o["energy_dev"]) <= th["marks_overhead_tol"] for o in over)
    return out
