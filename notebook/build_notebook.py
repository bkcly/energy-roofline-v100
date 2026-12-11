"""Build and run notebook/reproduce.ipynb: every number, table and figure of the report and the
Supporting Material, recomputed from the result tables, with checks against the printed values.

  python notebook/build_notebook.py            # writes the notebook and runs it (outputs kept)
  python notebook/build_notebook.py --no-run   # writes it without running
"""

import argparse
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
NB = HERE / "reproduce.ipynb"


def md(s: str):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s: str):
    return nbf.v4.new_code_cell(s.strip())


CELLS = [
    md("""
# Reproduce the report from the result tables

**What:** this notebook recomputes the numbers, tables and figures of the report *Can an Energy Roofline Predict the Energy of Each Phase of AI Inference? A Blind Test on an NVIDIA V100 GPU* and of its Supporting Material. It checks each one against the value printed in the report.

**Why:** the report's claims rest on a formula that was fitted on small test programs (microbenchmarks) and locked before any model's results were seen. This notebook lets a reader confirm that the locks are intact, that the tables follow from the measurements, and that the figures are drawn from the same numbers.

**How:** run the cells from top to bottom. It reads the result tables in `results/` (in the public repository) or in `$ER_DATA/analysis`, writes its figures to `notebook/out/`, and stops with an error if a recomputed number differs from the report. Only Fig. 1 needs the raw power traces; without them that cell says so and the rest still runs.

**Baseline and proposed method:** the baselines are four simple estimates of the energy of one call of a phase: the rated-power estimate (250 W times the measured time), the utilization rule, the FLOP estimate and the cap estimate (cap times the measured time). The proposed method is the locked energy roofline. The measure is the error of the energy per call in each phase.
"""),
    code("""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, display

REPO = Path.cwd().parent if Path.cwd().name == "notebook" else Path.cwd()
sys.path[:0] = [str(REPO), str(REPO / "analysis")]
from eroof import figures, roofline          # noqa: E402
import a7_figures, a10_kernel_roofline       # noqa: E402

if (REPO / "results" / "blocks_with_power.csv").exists():  # the public repository ships the tables here
    DATA = REPO / "results"
else:
    DATA = Path(os.environ.get("ER_DATA", Path.home() / "cosc738-data")).expanduser() / "analysis"
RUNS = Path(os.environ.get("ER_DATA", Path.home() / "cosc738-data")).expanduser() / "runs"
OUT = REPO / "notebook" / "out"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.precision", 3)
def short(p):
    return str(p).replace(str(Path.home()), "~")


print("result tables:", short(DATA))
print("raw traces:   ", short(RUNS), "(found)" if RUNS.exists() else "(not here: Fig. 1 is skipped)")


def show(pdf_path):
    display(Image(filename=str(Path(pdf_path).with_suffix(".png")), width=640))


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"{'ok ' if ok else 'MISMATCH'} {name}: recomputed {got:.4g}, report {want}")
    assert ok, name
"""),
    md("""
## 1. The locks are intact

**What:** each lock file stores a SHA-256 fingerprint of its own content and of its input files. **Why:** if any number in a lock had been changed after it was written, the fingerprint would no longer match. **How:** `roofline.read_lock` recomputes the fingerprint and stops if it differs; the first 8 characters must equal the ones printed in the Supporting Material (S9).
"""),
    code("""
PAPER_FINGERPRINTS = {"roofline_v100.json": "7c1a44c6", "predictions_pixart.json": "f41fb684",
                      "predictions_seen.json": "24c7a352"}
locks = {}
for name, paper8 in PAPER_FINGERPRINTS.items():
    locks[name] = roofline.read_lock(REPO / "lock" / name)
    got = locks[name]["lock_sha256"][:8]
    print(f"{'ok ' if got == paper8 else 'MISMATCH'} {name}: {got} (report {paper8}), written {locks[name]['created_utc']}")
    assert got == paper8
fit = locks["roofline_v100.json"]["content"]["fit"]
"""),
    md("""
## 2. The locked formula

**What:** the power formula $P=\\min(P_s+e_{tc}F_{tc}+e_{simt}F_{simt}+e_bB,\\;P_{cap})$ and the measured roofs, as locked. **Why:** these constants are the whole model; nothing below was fitted on the three AI models. **How:** read from the roofline lock and compared with the NVIDIA V100 PCIe datasheet (Supporting Material, Table S1).
"""),
    code("""
params = pd.DataFrame([
    ("P_s, always-on power", fit["P_static"], "W"),
    ("e_tc, per tensor-core FLOP", fit["e_tc"] * 1e12, "pJ"),
    ("e_simt, per CUDA-core FLOP", fit["e_simt"] * 1e12, "pJ"),
    ("e_b, per byte", fit["e_byte"] * 1e12, "pJ"),
    ("P_cap, measured cap level", fit["power_limit"], "W"),
    ("F_ceil, tensor-core roof", fit["F_ceil"] / 1e12, "TFLOP/s"),
    ("F_simt_ceil, CUDA-core roof", fit["F_simt_ceil"] / 1e12, "TFLOP/s"),
    ("B_ceil, memory roof (write-only fill)", fit["B_ceil"] / 1e9, "GB/s"),
], columns=["quantity", "value", "unit"])
display(params)
check("P_s (W)", fit["P_static"], 70, 0.5)
check("e_tc (pJ)", fit["e_tc"] * 1e12, 9.6, 0.05)
check("e_simt (pJ)", fit["e_simt"] * 1e12, 11.6, 0.05)
check("e_b (pJ/byte)", fit["e_byte"] * 1e12, 75, 0.5)
check("P_cap (W)", fit["power_limit"], 246, 0.5)
ds = a7_figures.V100_PCIE_DATASHEET
check("datasheet ridge (FLOP/byte)", ds["F_tc"] / ds["B"], 124, 0.5)
check("measured ridge (FLOP/byte)", fit["F_ceil"] / fit["B_ceil"], 102, 0.5)
"""),
    md("""
## 3. Calibration blocks and the sensor

**What:** the microbenchmarks the formula was fitted on (Supporting Material, Fig. S1), and how much of a fast power swing the GPU's sensor can see (Fig. S2). **Why:** the fit can only be trusted over the range the blocks cover, and phases shorter than the sensor can resolve must be measured in loops. **How:** drawn from `blocks_with_power.csv` and `sensor_response.csv`.
"""),
    code("""
blocks = pd.read_csv(DATA / "blocks_with_power.csv")
show(figures.roofline(blocks, fit, None, OUT, name="fig_roofline_calibration"))
resp = pd.read_csv(DATA / "sensor_response.csv")
show(figures.sensor(resp, OUT))
band = a7_figures.read_bandwidth_range(blocks)
check("slowest reading stream kernel (GB/s)", band[0] / 1e9, 781, 0.5)
check("fastest reading stream kernel (GB/s)", band[1] / 1e9, 839, 0.5)
amp = resp[resp["power_col"] == "power_w"].set_index("period_s")["amplitude_ratio"]
check("share of a 100 ms swing seen", 100 * amp[0.1], 59, 0.5)
"""),
    md("""
## 4. Table II: error of the locked formula and the baselines

**What:** the median absolute error of the energy per call, phase by phase, for the locked formula with measured time, its second form, the ablation and the four baselines. Noise is the spread of the repeats. **Why:** this is the main result. The formula wins by a wide margin on Qwen's decode, a phase far from the power cap, and equals the cap estimate on the capped phases. **How:** from `score_summary_*.csv` (written by `a5_score.py`, which re-checks the prediction locks).
"""),
    code("""
cols = {"measured_T_E_j": "Roof.", "sec_measured_T_E_j": "Form 2", "d27_measured_T_E_j": "Abl.", "tdp_E_j": "Rated",
        "cap_T_E_j": "Cap", "util_E_j": "Util", "flop_E_j": "FLOP"}
summary = pd.concat([pd.read_csv(DATA / f"score_summary_{t}.csv") for t in ("seen", "pixart")])
table2 = (100 * summary[summary["method"].isin(cols)]
          .pivot_table(index=["model", "phase"], columns="method", values="median_abs_err")).rename(columns=cols)
scored = pd.concat([pd.read_csv(DATA / f"scored_{t}.csv") for t in ("seen", "pixart")])
table2["Noise"] = 100 * scored.groupby(["model", "phase"])["E_spread"].median()
display(table2[list(cols.values()) + ["Noise"]].round(1))
PAPER_ROOF = {("qwen", "prefill"): 13.5, ("qwen", "decode"): 16.0, ("sd15", "text_encoder"): 65.6,
              ("sd15", "denoise"): 10.0, ("sd15", "vae_decode"): 15.6, ("pixart", "text_encoder"): 8.6,
              ("pixart", "denoise"): 2.2, ("pixart", "vae_decode"): 12.1}
for key, want in PAPER_ROOF.items():
    check(f"Table II Roof. {key}", table2.loc[key, "Roof."], want, 0.05)
check("Table II Util, Qwen decode", table2.loc[("qwen", "decode"), "Util"], 48.3, 0.05)
check("Table II Cap, Qwen decode", table2.loc[("qwen", "decode"), "Cap"], 206, 0.5)
"""),
    md("""
## 5. The decision rule: wins, ties and losses

**What:** for each model, the locked formula against each baseline, phase by phase. **Why:** the pre-registered rule counts a phase as a win only if the formula's error is lower by more than the noise floor. **How:** from `decision_*.csv`.
"""),
    code("""
dec = pd.concat([pd.read_csv(DATA / f"decision_{t}.csv") for t in ("seen", "pixart")])
dec = dec[dec["roofline_method"] == "measured_T_E_j"]
display(dec.pivot_table(index="model", columns="baseline", values="verdict", aggfunc="first"))
"""),
    md("""
## 6. Fig. 3: every setting

**What:** predicted over measured energy per call for every scored setting and job. **Why:** the medians in Table II hide the spread; on Qwen's decode the locked formula stays within 0.84 to 1.44 of the measurement, while the cap estimate is off by up to 4.5 times. **How:** the same function and inputs as the report's figure.
"""),
    code("""
rows = [r for r in a7_figures.ROWS if ((scored["model"] == r[0]) & (scored["phase"] == r[1])).any()]
held = [i for i, r in enumerate(rows) if r[0] == "pixart"]
show(figures.error_by_phase(scored, rows, [m for m in a7_figures.METHODS if m[0] in scored], OUT,
                            split_after=held[0] - 1, split_label="held out \\u2193"))
d = scored[(scored["model"] == "qwen") & (scored["phase"] == "decode")]
ratio = d["measured_T_E_j"] / d["E_meas_j"]
check("Qwen decode, lowest predicted/measured", ratio.min(), 0.84, 0.005)
check("Qwen decode, highest predicted/measured", ratio.max(), 1.44, 0.005)
"""),
    md("""
## 7. Fig. 2: the phases on the roofline, and batching as the acceleration

**What:** every phase at its counted intensity and its measured FLOP rate and power, with arrows along batch size. **Why:** this places the work against the machine (the ridge at 102 FLOP/byte measured, 124 on the datasheet) and shows how batching, the acceleration in these data, moves it. **How:** `a7_figures.batch_chains` takes the median over jobs at a fixed setting; the decode speed-up and energy per token come from the measured step times and energies.
"""),
    code("""
chains = a7_figures.batch_chains(scored)
show(figures.roofline_phases(chains, blocks, fit, OUT, read_band=band))
display(chains.assign(TFLOPs=chains["F"] / 1e12).drop(columns="F").round(2))
q = scored[(scored["model"] == "qwen") & (scored["phase"] == "decode")]
by = q.groupby("batch").agg(T=("T_meas_s", "median"), E=("E_meas_j", "median"))
tok_s = by.index / by["T"]
j_tok = by["E"] / by.index
print(pd.DataFrame({"tokens per second": tok_s.round(1), "J per token": j_tok.round(3)}))
check("decode speed-up, batch 64 over batch 1", tok_s[64] / tok_s[1], 58.2, 0.05)
check("decode energy per token, batch 1 over batch 64", j_tok[1] / j_tok[64], 22.1, 0.05)
dec64 = chains[(chains["model"] == "qwen") & (chains["phase"] == "decode") & (chains["batch"] == 64)].iloc[0]
check("decode intensity at batch 64 (FLOP/byte)", dec64["ai"], 13.6, 0.05)
"""),
    md("""
## 8. Supporting Material S6: kernels inside the phases

**What:** the matrix operations of three phases placed on the roofline, from the profiler traces of one request per setting. **Why:** it shows the intensity of the matrix operations themselves, and explains why the decode phase as a whole sits far left of its own matrix multiplies. **How:** `kernel_ops.csv` (written by `a10_kernel_roofline.py` from the traces) holds, per operation and shape, the FLOPs and bytes from the recorded shapes and the measured kernel time.
"""),
    code("""
kops = pd.read_csv(DATA / "kernel_ops.csv")
shares = pd.read_csv(DATA / "kernel_shares.csv")
show(figures.kernel_roofline(kops, fit, OUT))
pos = a10_kernel_roofline.position_table(kops, shares, fit)
display(pos[["model", "batch", "phase", "class", "share", "ai", "tflops", "pct_roof", "copy_share"]].round(2))
mm64 = pos[(pos["setting"] == "batch64_out_len128") & (pos["phase"] == "decode") & (pos["class"] == "matrix multiply")].iloc[0]
check("decode matrix multiplies at batch 64 (FLOP/byte)", mm64["ai"], 61, 0.5)
check("decode copies and concatenations at batch 64 (% of GPU time)", 100 * mm64["copy_share"], 33, 0.5)
"""),
    md("""
## 9. Why capped phases come out high (Supporting Material S7)

**What:** a task-mix estimate that gives matrix kernels the cap, the other kernels the formula's memory-bound 138 W, and idle time the constant power P_s, against capping the phase average. **Why:** capping the average can only overestimate. **How:** from `kernel_mix_vs_measured.csv` (written by `a9_kernels.py`), over the phases the locked formula put at the cap.
"""),
    code("""
mix = pd.read_csv(DATA / "kernel_mix_vs_measured.csv")
keys = ["model", "batch", "res", "phase"]
capped = scored.groupby(keys, dropna=False)["measured_T_capped"].any().reset_index()
mix = mix.merge(capped, on=keys, how="left")
mix = mix[mix["measured_T_capped"] == True]  # noqa: E712  phases the locked formula put at the cap
print(f"{len(mix)} capped phases; task mix too low in {(mix['err_mix'] < 0).sum()}")
check("median error, cap (%)", 100 * mix["err_cap"].abs().median(), 10.3, 0.05)
check("median error, task mix (%)", 100 * mix["err_mix"].abs().median(), 8.7, 0.05)
between = ((mix["P_meas_w"] > mix["P_mix_w"]) & (mix["P_meas_w"] < mix["P_cap_w"])).sum()
check("phases with measured power between the two", between, 18, 0)
"""),
    md("""
## 10. Fig. 1: power of one request (needs the raw traces)

**What:** the power of one Qwen request and one SD v1.5 request, phases shaded. **How:** download `energy-roofline-v100-traces.tar.gz` from the repository's release `data-v1`, unpack it with `mkdir -p _data && tar -xzf energy-roofline-v100-traces.tar.gz -C _data`, and start Jupyter with `ER_DATA=$PWD/_data`; this cell then draws the figure.
"""),
    code("""
llm, sd = RUNS / "llm_10825848", RUNS / "sd15_10825849_b1"
if llm.exists() and sd.exists():
    panels = []
    for model, sess, run in (("qwen", llm, "batch64_out_len512_r4"), ("sd15", sd, "batch4_steps50_res512_r3")):
        lab, col, r = a7_figures.one_run(str(sess), run)
        panels.append((a7_figures.describe(model, r), lab))
    refs = {f"cap {fit['power_limit']:.0f} W": fit["power_limit"], f"static {fit['P_static']:.0f} W": fit["P_static"]}
    show(figures.timeline(panels, col, OUT, refs=refs))
else:
    print("raw traces not found in", short(RUNS), "- Fig. 1 skipped")
"""),
    md("""
## Done

Every check above compares a recomputed number with the value printed in the report or the Supporting Material; a mismatch stops the notebook. The scripts that produced the result tables from the raw traces are in `analysis/` (steps a1 to a10), and the cluster jobs that recorded the traces are in `scripts/hpc/`.
"""),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-run", action="store_true")
    a = ap.parse_args(argv)
    nb = nbf.v4.new_notebook()
    nb["cells"] = CELLS
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if not a.no_run:
        from nbclient import NotebookClient

        NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
    nbf.write(nb, NB)
    print(f"wrote {NB}" + ("" if a.no_run else " (run, outputs kept)"))


if __name__ == "__main__":
    main()
