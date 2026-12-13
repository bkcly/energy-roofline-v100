"""Step A4 (laptop): phase energies and accounting checks for measured sessions.

  python analysis/a4_tables.py --sessions $ER_DATA/runs/llm_* $ER_DATA/runs/sd15_*  [--tag seen]
  python analysis/a4_tables.py --sessions $ER_DATA/runs/pixart_* --tag pixart

Outputs (analysis/):
  phase_table_<tag>.csv  every (run, phase): calls, time, energy, power, utilization
  runs_<tag>.csv         every run with integrated and counter energy
  checks_<tag>.json      the three accounting checks per session
  measured_<tag>.csv     energy and time PER CALL for each setting and phase, averaged over
                         repeats; long phases from natural runs, short ones from loops
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from a1_sensor import lag_for  # noqa: E402

from eroof import label  # noqa: E402
from eroof.paths import analysis_dir, config_path  # noqa: E402

SETTING = ["model", "batch", "out_len", "steps", "res"]
LOOP_PHASE = {"prefill", "text_encoder", "vae_decode"}


def util_by_phase(s, lag):
    lab = label.label_samples(s["trace"], s["events"], lag)
    return lab.groupby(["run_id", "phase"])["util_gpu_pct"].mean().div(100).rename("util").reset_index()


def util_by_run(s, runs, lag):
    """Mean busy share over each run's own window. Loop runs carry only start and end marks."""
    tr = s["trace"].sort_values("t")
    util = tr["util_gpu_pct"].where(tr["util_gpu_pct"] >= 0).ffill()  # read every 100 ms, carried forward
    t = tr["t"].to_numpy(float) - lag
    return [util[(t >= a) & (t <= b)].mean() / 100 for a, b in zip(runs["t_start"], runs["t_end"])]


def one_session(d: str, th: dict):
    s = label.load(d)
    col = label.power_column(s["trace"])
    lag = lag_for(col)
    ph = label.phase_table(s, lag, col)
    runs = label.run_table(s, lag, col)
    runs["util"] = util_by_run(s, runs, lag)
    chk = label.checks(s, lag, th, col)
    ph = ph.merge(util_by_phase(s, lag), on=["run_id", "phase"], how="left")
    keep = [c for c in SETTING + ["run_id", "kind", "marks", "rep"] if c in runs]
    ph = ph.merge(runs[keep], on="run_id", how="inner")
    name = Path(d).name
    for df in (ph, runs):
        df["session"] = name
        df["gpu_uuid"] = s["meta"]["gpu"]["gpu_uuid"]
    blocks = label.block_table(s, lag, th["settle_s"], col) if not s["blocks"].empty else None
    for name in ("anchor_gemm", "anchor_stream"):  # reference blocks for the shift between cards
        a = None if blocks is None else blocks[blocks["block_id"] == name]["power_w"]
        chk[f"{name}_w"] = float(a.iloc[0]) if a is not None and len(a) else None
    aside = set(chk.get("runs_set_aside", []))  # runs set aside for reading gaps: left out of every per-call value
    ph["set_aside"] = ph["run_id"].isin(aside)
    runs["set_aside"] = runs["run_id"].isin(aside)
    chk["gpu_uuid"] = s["meta"]["gpu"]["gpu_uuid"]
    chk["sampling_interval_ms"] = s["meta"].get("sampling_interval_ms")
    chk.update(label.idle_power(s, lag, col))  # resting power, cold and just after work
    return ph, runs, chk


def measured(ph: pd.DataFrame, runs: pd.DataFrame, th: dict, interval_s: float) -> pd.DataFrame:
    """Per-call energy and time per (setting, phase). Natural runs give the value
    unless calls are shorter than min_samples_natural samples; then the loop of
    the same job for the same model, batch (and resolution) gives energy, time and
    utilization."""
    keys = [k for k in SETTING if k in ph]
    keep = ~ph["set_aside"] if "set_aside" in ph else pd.Series(True, index=ph.index)
    nat = ph[(ph["kind"] == "request") & ph["marks"] & keep].copy()

    def spread(x):  # noise floor: (max - min) / median over the marked repeats
        return float((x.max() - x.min()) / x.median()) if len(x) > 1 and x.median() else float("nan")

    m = nat.groupby(keys + ["phase", "session", "gpu_uuid"], dropna=False).agg(
        E_meas_j=("energy_per_call_j", "median"), E_above_idle_j=("energy_above_idle_per_call_j", "median"),
        T_meas_s=("time_per_call_s", "median"), idle_w=("idle_w", "median"),
        util=("util", "median"), min_call_s=("min_call_s", "min"), reps=("run_id", "nunique"),
        E_spread=("energy_per_call_j", spread)).reset_index()
    m["source"] = "natural"
    loops = runs[runs["kind"] == "loop"] if "kind" in runs else runs.iloc[0:0]
    if "set_aside" in loops:
        loops = loops[~loops["set_aside"]]
    if "phase" not in loops:  # a session without loops, like the marks rerun
        loops = loops.assign(phase=pd.Series(dtype=object))
    short = m["phase"].isin(LOOP_PHASE) & (m["min_call_s"] < th["min_samples_natural"] * interval_s)
    for i in m.index[short]:
        r = m.loc[i]
        sel = loops[(loops["session"] == r["session"]) & (loops["model"] == r["model"])
                    & (loops["batch"] == r["batch"]) & (loops["phase"] == r["phase"])]
        if "res" in sel and not pd.isna(r.get("res", np.nan)):
            sel = sel[sel["res"] == r["res"]]
        if len(sel):
            m.loc[i, ["E_meas_j", "E_above_idle_j", "T_meas_s", "util"]] = [
                sel["energy_per_call_j"].mean(), sel["energy_above_idle_per_call_j"].mean(),
                sel["time_per_call_s"].mean(), sel["util"].mean()]
            m.loc[i, "source"] = "loop"
        else:
            m.loc[i, "source"] = "natural_short"
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument("--tag", default="seen")
    a = ap.parse_args(argv)
    th = yaml.safe_load(config_path("checks.yaml").read_text())
    phs, rns, chks = [], [], {}
    for d in a.sessions:
        ph, runs, chk = one_session(d, th)
        phs.append(ph)
        rns.append(runs)
        chks[Path(d).name] = chk
        print(f"[checks] {Path(d).name}: gaps_ok={chk.get('gaps_ok')} (set aside: {chk.get('runs_set_aside')}) "
              f"counter_ok={chk.get('counter_ok')} (max dev {chk.get('counter_max_dev')}) marks_ok={chk.get('marks_ok')}")
    ph = pd.concat(phs, ignore_index=True)
    runs = pd.concat(rns, ignore_index=True)
    out = analysis_dir()
    ph.to_csv(out / f"phase_table_{a.tag}.csv", index=False)
    runs.to_csv(out / f"runs_{a.tag}.csv", index=False)
    (out / f"checks_{a.tag}.json").write_text(json.dumps(chks, indent=2, default=str))
    interval_s = np.nanmedian([c.get("sampling_interval_ms") or 10 for c in chks.values()]) / 1000
    m = measured(ph, runs, th, interval_s)
    m.to_csv(out / f"measured_{a.tag}.csv", index=False)
    print(m.to_string(index=False))


if __name__ == "__main__":
    main()
