"""Step A2 (laptop): fit the energy roofline on the calibration blocks, then lock it.

  python analysis/a2_fit_lock.py --calib $ER_DATA/runs/calib_<new> --repeat-calib $ER_DATA/runs/calib_10824544
  python analysis/a2_fit_lock.py --calib ... --repeat-calib ... --lock      # then freeze

The fit uses the second calibration job. Both forms are fitted with the measured cap
level: the primary form, and the secondary form with a price per byte written by
matrix-type ops. The report adds 95% intervals from resampled repeats, a
leave-one-family-out check, the repeat check on the first calibration job, and the
earlier fits of that job, whose predictions are locked too as labelled secondary
results. The FLOPs of the fma and stream kernels get their own price in the fit; both
forms without that price (as first registered) are fitted too and locked as labelled
secondary results. The report checks
every model on the launch block, which is not in the fit.

Look at the residuals before locking. Once locked, commit lock/ to git immediately;
the commit time is the proof that the fit came first.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from a1_sensor import lag_for  # noqa: E402

from eroof import figures, label, roofline  # noqa: E402
from eroof.paths import REPO, analysis_dir, config_path, lock_dir  # noqa: E402

RULES = {
    "fit_job": "the second calibration job alone; the first (10824544) is a repeat check (D27 item 2)",
    "cap": "P_cap = median power of the FP16 GEMM blocks with the power-cap reason in >= 50% of their "
           "samples; <= 5% counts as below the cap; in between is flagged (D27 item 6)",
    "forms": "primary P = min(P_static + e_tc F_tc + e_simt F_simt + e_byte B, P_cap); secondary adds "
             "e_out B_out; both reported for every cell, neither replaces the other (D27 items 7, 8)",
    "fma_split": "in the fit, the FLOPs of the fma and stream kernels get their own price e_fma, so e_simt "
                 "is the price of a CUDA-core GEMM FLOP; predictions do not use e_fma; the D27 forms "
                 "without it are locked as labelled secondary results (D28)",
    "time": "T = max(W_tc / F_ceil + W_simt / F_simt_ceil, Q / B_ceil); launch variant max with "
            "n_ops t_op; the cap applies to the average power of a call (D27 item 9)",
    "anchor_shift": "on a different V100: P_cap += anchor-GEMM power difference, P_static += anchor-copy "
                    "power difference; shifted is primary, unshifted and the idle difference reported "
                    "(D27 item 12)",
    "check_models": "Qwen (both LLM jobs) and SD v1.5 (both jobs) stay closed until this lock is committed; "
                    "their predictions are locked with PixArt-alpha's, with hashes of their raw files "
                    "(D27 item 13)",
    "variants": ["roofline", "roofline_launch", "measured_T"],
    "error_split": "ln(E_pred/E_meas) = ln(P_pred/P_meas) + ln(T_pred/T_meas), per phase and setting; "
                   "capped and uncapped cells reported separately (D27 item 14)",
    "baselines": "tdp (official limit x measured time), util, flop (k = anchor GEMM energy per FLOP), "
                 "cap_T (P_cap x measured time) (D27 item 15)",
    "decision_rule": "primary: primary form, measured_T variant, shifted; per phase the median absolute "
                     "error over settings (measured = median of the marked repeats); noise floor = median "
                     "over settings of (max - min) / median across the marked repeats; win = lower score "
                     "by more than the noise floor in at least 2 of 3 PixArt-alpha phases; loss = the "
                     "same for the baseline; otherwise tie; every cell shown (D27 item 16)",
    "gaps": "check 3 per run: marked runs and loops with a gap > max_gap_ms or > max_frac_gaps_over_2x of "
            "gaps over twice the interval are set aside; unmarked runs checked with the counter "
            "(D27 item 17)",
    "short_phase_rule": "phases with calls shorter than min_samples_natural samples are scored from loops; "
                        "threshold checked on the square waves before the lock (D10, D27 item 18)",
}


def calibration_inputs(calib: str):
    th = yaml.safe_load(config_path("checks.yaml").read_text())
    s = label.load(calib)
    col = label.power_column(s["trace"])
    lag = lag_for(col)
    blocks = label.block_table(s, lag, th["settle_s"], col)
    iv = label.intervals(s["events"])
    cum = label.cumulative(s["trace"], col)
    idle = iv[iv["phase"] == "idle_start"].iloc[0]
    p_idle = label.energy_between(cum, idle["t0"] + 5, idle["t1"], lag) / (idle["t1"] - idle["t0"] - 5)
    return s, blocks, col, lag, p_idle


def _anchors(blocks) -> dict:
    out = {}
    for name in ("anchor_gemm", "anchor_stream"):
        a = blocks[blocks["block_id"] == name]["power_w"]
        out[f"{name}_w"] = float(a.iloc[0]) if len(a) else None
    return out


def drift(s: dict, blocks, col: str, lag: float, window_s: float = 10.0) -> dict | None:
    """The long below-cap block (drift check). Mean power and temperature in 10 s windows,
    and the power change per degree (least-squares slope). Not used in the fit."""
    d = blocks[blocks["kind"] == "drift"]
    if not len(d):
        return None
    r = d.iloc[0]
    cum = label.cumulative(s["trace"], col)
    t = s["trace"]["t"].to_numpy(float)
    temp = s["trace"]["temperature_c"].to_numpy(float)
    rows = []
    a = r["t_start"]
    while a + window_s <= r["t_end"] + 1e-9:
        m = (t >= a) & (t <= a + window_s) & ~np.isnan(temp) & (temp >= 0)
        rows.append({"t_s": float(a - r["t_start"]),
                     "power_w": label.energy_between(cum, a, a + window_s, lag) / window_s,
                     "temperature_c": float(temp[m].mean()) if m.any() else float("nan")})
        a += window_s
    w = [x for x in rows if not np.isnan(x["temperature_c"])]
    slope = float(np.polyfit([x["temperature_c"] for x in w], [x["power_w"] for x in w], 1)[0]) \
        if len(w) >= 3 and np.ptp([x["temperature_c"] for x in w]) > 0 else None
    return {"block_id": r["block_id"], "windows": rows, "watts_per_degree": slope,
            "power_change_w": rows[-1]["power_w"] - rows[0]["power_w"] if rows else None}


def launch_check(blocks, models: dict) -> dict | None:
    """The launch block (tiny kernels, no memory traffic, not in the fit) against each
    model's power at zero work, which is P_static (capped)."""
    la = blocks[blocks["kind"] == "launch"]["power_w"].dropna()
    if not len(la):
        return None
    meas = float(la.mean())
    return {"measured_w": meas, "n": int(len(la)),
            **{name: {"model_w": min(m["P_static"], m["power_limit"]),
                      "rel_err": min(m["P_static"], m["power_limit"]) / meas - 1} for name, m in models.items()}}


def _model_from_nnls(f: dict) -> dict:
    """The uncapped straight-line fit as a predictable model (no cap)."""
    m = {k: f[k] for k in ("F_ceil", "F_simt_ceil", "B_ceil", "t_op", "k_flop", "p_idle",
                           "power_limit_official", "anchor_gemm_w", "anchor_stream_w") if k in f}
    m.update({k: f["uncapped_nnls"][k] for k in roofline.PARAMS})
    m.update({"power_limit": float("inf"), "form": "primary", "fit_form": "uncapped non-negative least squares"})
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True, help="the fit job (second calibration)")
    ap.add_argument("--repeat-calib", help="the first calibration job: repeat check and earlier fits")
    ap.add_argument("--lock", action="store_true")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--gpu-tag", default="v100")
    a = ap.parse_args(argv)
    s, blocks, col, lag, p_idle = calibration_inputs(a.calib)
    limit = s["meta"]["gpu"].get("power_limit_w") or 300.0
    info = {"power_col": col, "lag_s": lag, "gpu_uuid": s["meta"]["gpu"]["gpu_uuid"],
            "calibration_session": Path(a.calib).name, **_anchors(blocks)}
    fits = {form: {**roofline.fit(blocks, p_idle, limit, "measured", form), **info}
            for form in ("primary", "secondary")}
    report = {form: {"bootstrap": roofline.bootstrap(blocks, p_idle, limit, "measured", form, n=a.boot),
                     "leave_one_family_out": roofline.leave_one_family_out(blocks, fits[form], form)}
              for form in ("primary", "secondary")}
    report["drift"] = drift(s, blocks, col, lag)
    # both forms as first registered (one price for every CUDA-core FLOP)
    earlier = {"d27_registered": {**roofline.fit(blocks, p_idle, limit, "measured", "primary", split_fma=False), **info},
               "d27_registered_secondary": {**roofline.fit(blocks, p_idle, limit, "measured", "secondary",
                                                           split_fma=False), **info}}
    report["launch_check"] = launch_check(blocks, {"primary": fits["primary"], "secondary": fits["secondary"],
                                                   **earlier})

    out = analysis_dir()
    files = [out / "blocks_with_power.csv"]
    blocks.to_csv(files[0], index=False)
    if a.repeat_calib:
        s1, b1, col1, lag1, p_idle1 = calibration_inputs(a.repeat_calib)
        b1.to_csv(out / "blocks_with_power_repeat.csv", index=False)
        files.append(out / "blocks_with_power_repeat.csv")
        fb = b1[b1["kind"].isin(roofline.FIT_KINDS)].dropna(subset=["power_w"])
        report["repeat_check"] = {
            "session": Path(a.repeat_calib).name, "gpu_uuid": s1["meta"]["gpu"]["gpu_uuid"],
            "same_gpu": s1["meta"]["gpu"]["gpu_uuid"] == info["gpu_uuid"], **_anchors(b1),
            **{form: roofline._stats(fb["power_w"].to_numpy(float), roofline.block_power(fits[form], fb, form))
               for form in ("primary", "secondary")}}
        lim1 = s1["meta"]["gpu"].get("power_limit_w") or 300.0
        d26 = {**roofline.fit(b1, p_idle1, lim1, "official", "primary", split_fma=False),
               "calibration_session": Path(a.repeat_calib).name, **_anchors(b1)}
        earlier.update({"d26_capped": d26, "uncapped_nnls": _model_from_nnls(d26)})

    for form, f in fits.items():
        name = "roofline_fit.json" if form == "primary" else "roofline_fit_secondary.json"
        (out / name).write_text(json.dumps(f, indent=2))
    (out / "fit_report.json").write_text(json.dumps({**report, "earlier_fits": earlier}, indent=2, default=str))
    figures.roofline(blocks, fits["primary"], None, out / "figures", name="fig_roofline_calibration")

    cols = ["block_id", "kind", "power_w", "cap_share", "clock_sm_mean_mhz", "F_tc_rate", "F_simt_rate", "B_rate"]
    show = blocks.assign(model_w=np.nan)
    fb = blocks["kind"].isin(roofline.FIT_KINDS)
    show.loc[fb, "model_w"] = roofline.block_power(fits["primary"], blocks[fb])
    print(show[[c for c in cols if c in show] + ["model_w"]].round(3).to_string(index=False))
    for form, f in fits.items():
        print(f"\n[{form}]", json.dumps({k: v for k, v in f.items() if k not in ("units", "uncapped_nnls")},
                                        indent=1, default=str))
    print("\n[report]", json.dumps({k: v for k, v in report.items()}, indent=1, default=str)[:4000])

    if a.lock:
        path = lock_dir() / f"roofline_{a.gpu_tag}.json"
        if path.exists():
            sys.exit(f"{path} already exists. A lock is written once; delete it only with a written reason.")
        files += [config_path("checks.yaml"), REPO / "eroof/roofline.py", REPO / "eroof/counting.py",
                  REPO / "eroof/label.py"]
        content = {"fit": fits["primary"], "fit_secondary": fits["secondary"], "earlier_fits": earlier,
                   "report": report, "rules": RULES}
        digest = roofline.write_lock(path, content, files)
        print(f"\nLOCKED {path}\nsha256 {digest}\nNow run:  git add lock/ && git commit -m 'Lock energy roofline'")


if __name__ == "__main__":
    main()
