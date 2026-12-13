"""Step A1 (laptop): sensor response from the calibration job's square waves.

  python analysis/a1_sensor.py --calib $ER_DATA/runs/calib_<jobid>

Writes analysis/sensor_response.csv, analysis/sensor.json (lag and shortest
resolved period per power column) and figures/fig_sensor.pdf.
The lag from here is used by every later step.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from eroof import figures, label, spectra
from eroof.paths import analysis_dir, config_path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    a = ap.parse_args(argv)
    th = yaml.safe_load(config_path("checks.yaml").read_text())
    s = label.load(a.calib)
    cols = [c for c in ("power_w", "power_inst_w") if s["trace"][c].notna().mean() > 0.95]
    resp = pd.concat([spectra.sensor_response(s, c) for c in cols], ignore_index=True)
    out = analysis_dir()
    resp.to_csv(out / "sensor_response.csv", index=False)
    summary = {}
    for c, g in resp.groupby("power_col"):
        ok = g[g["amplitude_ratio"] >= th["resolvable_amplitude_ratio"]]
        slow = g[g["period_s"] >= 0.2]
        summary[c] = {"lag_s": float(slow["lag_s"].median()) if len(slow) else th["default_lag_s"],
                      "shortest_resolved_period_s": float(ok["period_s"].min()) if len(ok) else None}
    # short-phase check: is a single phase of min_samples_natural samples measured within 5%?
    need_ms = th["min_samples_natural"] * (s["meta"].get("sampling_interval_ms") or 10)
    for c in cols:
        tab, p_on = spectra.short_window_error(s, c, summary[c]["lag_s"])
        tab.to_csv(out / f"short_window_error_{c}.csv", index=False)
        ok = tab[tab["median_err"].abs() <= 0.05]["on_window_ms"]
        bad = tab[tab["median_err"].abs() > 0.05]["on_window_ms"]
        # shortest window from which every longer window is within 5%
        under = float(ok[ok > (bad.max() if len(bad) else -1)].min()) if len(ok) else None
        at = tab.iloc[(tab["on_window_ms"] - need_ms).abs().argsort()[:1]]
        summary[c]["short_phase_check"] = {
            "plateau_w": p_on, "threshold_ms": need_ms,
            "median_err_at_threshold": float(at["median_err"].iloc[0]),
            "window_at_threshold_ms": float(at["on_window_ms"].iloc[0]),
            "threshold_ok": bool(abs(at["median_err"].iloc[0]) <= 0.05),
            "shortest_window_within_5pct_ms": under,
            "table": tab.round(4).to_dict("records")}
    summary["gpu"] = s["meta"]["gpu"]
    (out / "sensor.json").write_text(json.dumps(summary, indent=2))
    figures.sensor(resp, out / "figures")
    print(resp.to_string(index=False))
    print(json.dumps(summary, indent=2))


def lag_for(col: str) -> float:
    """Lag measured by A1 for this power column, or the default before A1 runs."""
    p = analysis_dir() / "sensor.json"
    th = yaml.safe_load(config_path("checks.yaml").read_text())
    if p.exists():
        d = json.loads(p.read_text())
        if col in d and d[col].get("lag_s") is not None:
            return d[col]["lag_s"]
    return th["default_lag_s"]


if __name__ == "__main__":
    main()
