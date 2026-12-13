"""Step A7 (laptop): paper figures that combine sessions, copied into paper/figures/.

  python analysis/a7_figures.py --llm $ER_DATA/runs/llm_10825848 --llm-run batch64_out_len512_r4 \
      --sd $ER_DATA/runs/sd15_10825849_b1 --sd-run batch4_steps50_res512_r3

fig_timeline: phase-labeled power of one LLM request and one diffusion request (paper Fig. 1).
fig_measured_work: measured power, energy per token, energy per image and step rate against batch size, and
  the sensor's reading of single bursts (paper Fig. 2; needs spectra.csv from a6_spectra.py and
  short_window_error_power_inst_w.csv from a1_sensor.py; also writes measured_work.csv).
fig_roofline_phases: measured roofs (time and locked power) with every phase placed on them and
  arrows along batch size (paper Fig. 3).
fig_error_by_phase: predicted / measured energy per call for every scored setting (paper Fig. 4).
fig_roofline: roofline with calibration blocks and the measured model phases (not in the paper).
Then copies the paper figures into paper/figures/.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from a1_sensor import lag_for  # noqa: E402

from eroof import figures, label  # noqa: E402
from eroof.paths import REPO, analysis_dir  # noqa: E402

NAMES = {"qwen": "Qwen2.5-1.5B", "sd15": "SD v1.5", "pixart": "PixArt-\u03b1"}
ROWS = [("qwen", "prefill", "Qwen prefill"), ("qwen", "decode", "Qwen decode"),
        ("sd15", "text_encoder", "SD text enc."), ("sd15", "denoise", "SD denoise"),
        ("sd15", "vae_decode", "SD VAE dec."), ("pixart", "text_encoder", "PixArt text enc."),
        ("pixart", "denoise", "PixArt denoise"), ("pixart", "vae_decode", "PixArt VAE dec.")]
PAPER_FIGS = ["fig_timeline", "fig_measured_work", "fig_error_by_phase", "fig_roofline_phases"]  # the only ones copied into paper/figures
SUPP_FIGS = ["fig_roofline_calibration", "fig_sensor"]  # drawn by a2 and a1, copied for the supporting material
V100_PCIE_DATASHEET = {"F_tc": 112e12, "F_fp32": 14e12, "B": 900e9}  # NVIDIA V100 datasheet, Jan 2020, PCIe column


def supp_tables(chains: pd.DataFrame, fit: dict, dest: Path) -> None:
    """LaTeX rows for the supporting material: datasheet against measured roofs, and every point of Fig. 2."""
    ds = V100_PCIE_DATASHEET
    rows = [("Tensor-core FP16 (TFLOP/s)", ds["F_tc"] / 1e12, fit["F_ceil"] / 1e12),
            ("CUDA-core FP32 (TFLOP/s)", ds["F_fp32"] / 1e12, fit["F_simt_ceil"] / 1e12),
            ("Memory (GB/s)", ds["B"] / 1e9, fit["B_ceil"] / 1e9),
            ("Ridge $\\mathrm{AI}^\\star$ (FLOP/byte)", ds["F_tc"] / ds["B"], fit["F_ceil"] / fit["B_ceil"])]
    lines = [f"{n} & {d:.1f} & {m:.1f} & {100 * m / d:.1f} \\\\" for n, d, m in rows]
    head = "\\begin{tabular}{@{}lrrr@{}}\n\\toprule\nQuantity & Datasheet & Measured & Measured / datasheet (\\%) \\\\\n\\midrule\n"
    (dest / "supp_datasheet_table.tex").write_text(head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    names = {"qwen": "Qwen", "sd15": "SD v1.5", "pixart": "PixArt-$\\alpha$"}
    out = []
    for _, r in chains.iterrows():
        roof = min(fit["F_ceil"], r["ai"] * fit["B_ceil"])
        out.append(f"{names.get(r['model'], r['model'])} & {r['phase'].replace('_', ' ')} & {int(r['batch'])} & "
                   f"{r['ai']:.1f} & {r['F'] / 1e12:.2f} & {100 * r['F'] / roof:.0f} & {r['P']:.0f} \\\\")
    head = ("\\begin{tabular}{@{}llrrrrr@{}}\n\\toprule\nModel & Phase & Batch & FLOP/byte & TFLOP/s & \\% of roof & "
            "Power (W) \\\\\n\\midrule\n")
    (dest / "supp_phase_table.tex").write_text(head + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n")
CHAIN = {"qwen": {"out_len": 512}, "sd15": {"steps": 50, "res": 512}, "pixart": {"steps": 50, "res": 512}}


def batch_chains(df: pd.DataFrame) -> pd.DataFrame:
    """One point per model, phase and batch size at the fixed setting in CHAIN, median over sessions:
    counted intensity, measured FLOP rate and measured power per call."""
    rows = []
    for model, fixed in CHAIN.items():
        d = df[df["model"] == model]
        for col, v in fixed.items():
            d = d[d[col] == v]
        for (phase, batch), g in d.groupby(["phase", "batch"]):
            rows.append({"model": model, "phase": phase, "batch": int(batch), "n": len(g),
                         "ai": (g["flops"] / g["bytes"]).median(),
                         "F": (g["flops"] / g["T_meas_s"]).median(),
                         "P": (g["E_meas_j"] / g["T_meas_s"]).median()})
    return pd.DataFrame(rows, columns=["model", "phase", "batch", "n", "ai", "F", "P"])


def read_bandwidth_range(blocks: pd.DataFrame) -> tuple[float, float] | None:
    """Lowest and highest best bandwidth (bytes/s) of the stream kernels that read memory. The write-only
    fill is left out: it sets the locked B_ceil, but every model phase also reads."""
    s = blocks[(blocks["kind"] == "stream") & blocks["stream_kind"].notna() & (blocks["stream_kind"] != "fill")]
    if s.empty:
        return None
    best = s.groupby("stream_kind")["B_rate"].max()
    return float(best.min()), float(best.max())
METHODS = [("measured_T_E_j", "locked formula", "#0072B2", "o"), ("cap_T_E_j", "cap \u00d7 time", "#D55E00", "^"),
           ("util_E_j", "utilization rule", "#009E73", "s")]  # Okabe-Ito colors; shapes differ too


def work_table(measured: pd.DataFrame, phases: pd.DataFrame, runs: pd.DataFrame, spectra: pd.DataFrame | None
               ) -> pd.DataFrame:
    """One row per model, resolution and batch, medians over jobs: mean power of a marked request, decode energy
    per token (both output lengths), energy per image by phase at 50 steps, and denoising steps per second."""
    keys = ["model", "res", "batch"]
    ok = (phases["kind"] == "request") & phases["marks"].astype(bool) & ~phases["set_aside"].astype(bool)
    setting = ["model", "batch", "out_len", "steps", "res", "phase"]
    calls = phases[ok].groupby(setting, dropna=False)["calls"].median().rename("calls").reset_index()
    m = measured.merge(calls, on=setting, how="left")
    req = runs[(runs["kind"] == "request") & (runs["marks"] == True) & ~runs["set_aside"].astype(bool)]  # noqa: E712
    req = req[(req["model"] != "qwen") & (req["steps"] == 50) | (req["model"] == "qwen") & (req["out_len"] == 512)]
    w = req.groupby(keys, dropna=False)["mean_power_w"].median().rename("power_w").reset_index()
    d = m[m["phase"] == "decode"].assign(j_per_token=lambda x: x["E_meas_j"] / x["batch"])
    w = w.merge(d.groupby(keys, dropna=False)["j_per_token"].median().reset_index(), on=keys, how="left")
    im = m[m["steps"] == 50].assign(j=lambda x: x["E_meas_j"] * x["calls"] / x["batch"])
    im = im.pivot_table(index=keys, columns="phase", values="j", aggfunc="median").add_prefix("j_").reset_index()
    w = w.merge(im, on=keys, how="left")
    if spectra is not None:
        w = w.merge(spectra.groupby(keys)["step_hz"].median().reset_index(), on=keys, how="left")
    else:
        w["step_hz"] = float("nan")
    return w


def one_run(session: str, run_id: str):
    s = label.load(session)
    col = label.power_column(s["trace"])
    lab = label.label_samples(s["trace"], s["events"], lag_for(col))
    r = s["runs"].set_index("run_id").loc[run_id]
    lab = lab[(lab["t"] >= r["t_start"]) & (lab["t"] <= r["t_end"])].reset_index(drop=True)
    return lab, col, r


def describe(model: str, r) -> str:
    if model == "qwen":
        return f"{NAMES[model]}, batch {int(r['batch'])}, {int(r['out_len'])} new tokens"
    return f"{NAMES[model]}, batch {int(r['batch'])}, {int(r['steps'])} steps, {int(r['res'])} px"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm")
    ap.add_argument("--llm-run")
    ap.add_argument("--sd")
    ap.add_argument("--sd-run")
    ap.add_argument("--tags", nargs="*", default=["seen", "pixart"])
    ap.add_argument("--lock", default=str(REPO / "lock" / "roofline_v100.json"), help="for the cap and constant-power lines")
    ap.add_argument("--no-copy", action="store_true", help="do not copy into paper/figures (tests)")
    a = ap.parse_args(argv)
    out = analysis_dir() / "figures"
    panels, col = [], "power_w"
    if a.llm and a.llm_run:
        lab, col, r = one_run(a.llm, a.llm_run)
        panels.append((describe("qwen", r), lab))
    if a.sd and a.sd_run:
        lab, col, r = one_run(a.sd, a.sd_run)
        panels.append((describe("sd15", r), lab))
    refs = None
    if Path(a.lock).exists():
        fit = json.loads(Path(a.lock).read_text())["content"]["fit"]
        refs = {f"cap {fit['power_limit']:.0f} W": fit["power_limit"], f"constant {fit['P_static']:.0f} W": fit["P_static"]}
    if panels:
        figures.timeline(panels, col, out, refs=refs)

    scored = [pd.read_csv(p) for t in a.tags if (p := analysis_dir() / f"scored_{t}.csv").exists()]
    if scored:
        df = pd.concat(scored, ignore_index=True)
        rows = [r for r in ROWS if ((df["model"] == r[0]) & (df["phase"] == r[1])).any()]
        held = [i for i, r in enumerate(rows) if r[0] == "pixart"]
        figures.error_by_phase(df, rows, [m for m in METHODS if m[0] in df], out,
                               split_after=held[0] - 1 if held else None, split_label="held out \u2193")
        if Path(a.lock).exists():
            chains = batch_chains(df)
            chains.to_csv(analysis_dir() / "roofline_phases.csv", index=False)
            bp = analysis_dir() / "blocks_with_power.csv"
            blocks = pd.read_csv(bp) if bp.exists() else None
            band = read_bandwidth_range(blocks) if blocks is not None else None
            if band:
                print(f"read bandwidth band {band[0] / 1e9:.1f} to {band[1] / 1e9:.1f} GB/s")
            figures.roofline_phases(chains, blocks, fit, out, read_band=band)

    tab = {n: [pd.read_csv(p) for t in a.tags if (p := analysis_dir() / f"{n}_{t}.csv").exists()]
           for n in ("measured", "phase_table", "runs")}
    sp = analysis_dir() / "spectra.csv"
    bu = analysis_dir() / "short_window_error_power_inst_w.csv"
    if set(a.tags) == {"seen", "pixart"} and all(len(v) == 2 for v in tab.values()) and sp.exists() and bu.exists():
        work = work_table(*(pd.concat(v, ignore_index=True) for v in tab.values()), pd.read_csv(sp))
        work.to_csv(analysis_dir() / "measured_work.csv", index=False)
        figures.measured_work(work, fit["power_limit"], pd.read_csv(bu), out)

    fitp = analysis_dir() / "roofline_fit.json"
    bp = analysis_dir() / "blocks_with_power.csv"
    if fitp.exists() and bp.exists():
        phases = []
        for t in a.tags:
            p = analysis_dir() / f"scored_{t}.csv"
            if p.exists():
                d = pd.read_csv(p)
                d["intensity"] = d["flops"] / d["bytes"]
                d["F_rate"] = d["flops"] / d["T_meas_s"]
                d["power_w"] = d["E_meas_j"] / d["T_meas_s"]
                phases.append(d)
        figures.roofline(pd.read_csv(bp), json.loads(fitp.read_text()),
                         pd.concat(phases) if phases else None, out)
    if a.no_copy:
        return
    dest = REPO / "paper" / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    for n in PAPER_FIGS + SUPP_FIGS:
        if (out / f"{n}.pdf").exists():
            shutil.copy(out / f"{n}.pdf", dest / f"{n}.pdf")
    if scored and Path(a.lock).exists():
        supp_tables(chains, fit, REPO / "paper")
    print(f"figures copied to {dest}")


if __name__ == "__main__":
    main()
