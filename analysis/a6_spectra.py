"""Step A6 (laptop): denoising step frequency and the 0.2 to 3 Hz band.

  python analysis/a6_spectra.py --sessions $ER_DATA/runs/sd15_* $ER_DATA/runs/pixart_*

For every marked diffusion request: step frequency (1 / median step time),
share of the power fluctuation's spectral energy inside the band, and the same
for 8 and 64 summed copies of the trace, in step or with random offsets.
Writes analysis/spectra.csv and figures/fig_step_freq.pdf.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from a1_sensor import lag_for  # noqa: E402

from eroof import figures, label, spectra  # noqa: E402
from eroof.paths import analysis_dir, config_path  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument("--dt", type=float, default=0.01)
    a = ap.parse_args(argv)
    lo, hi = yaml.safe_load(config_path("checks.yaml").read_text())["grid_band_hz"]
    rows = []
    for d in a.sessions:
        s = label.load(d)
        col = label.power_column(s["trace"])
        lag = lag_for(col)
        iv = label.intervals(s["events"])
        req = s["runs"][(s["runs"].get("kind") == "request") & s["runs"]["marks"]]
        for _, r in req.iterrows():
            den = iv[(iv["run_id"] == r["run_id"]) & (iv["phase"] == "denoise")]
            if len(den) < 3:
                continue
            x = spectra.resample(s["trace"], col, den["t0"].min() + lag, den["t1"].max() + lag, a.dt)
            row = {"session": Path(d).name, "model": r["model"], "batch": r["batch"], "steps": r["steps"],
                   "res": r["res"], "rep": r["rep"], "step_hz": spectra.step_frequency(s["events"], r["run_id"]),
                   "band_frac_1gpu": spectra.band_fraction(x, a.dt, lo, hi), "power_col": col}
            for n in (8, 64):
                for aligned in (True, False):
                    agg = spectra.aggregate(x, n, aligned, seed=int(r["rep"]))
                    tag = "aligned" if aligned else "random"
                    row[f"band_frac_{n}gpu_{tag}"] = spectra.band_fraction(agg, a.dt, lo, hi)
                    row[f"swing_ratio_{n}gpu_{tag}"] = float(agg.std() / (n * x.std())) if x.std() > 0 else None
            rows.append(row)
    df = pd.DataFrame(rows)
    out = analysis_dir()
    df.to_csv(out / "spectra.csv", index=False)
    if len(df):
        figures.step_frequency(df, (lo, hi), out / "figures")
        print(df.groupby(["model", "res", "batch", "steps"])[["step_hz", "band_frac_1gpu"]].median().to_string())


if __name__ == "__main__":
    main()
