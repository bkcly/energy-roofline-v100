"""Step A5 (laptop): score predictions against measurements, with the baselines.

  python analysis/a5_score.py --tag seen --verify-lock      # Qwen + SD v1.5 (locked before their results were opened)
  python analysis/a5_score.py --tag pixart --verify-lock    # held-out model

Reads analysis/measured_<tag>.csv and checks_<tag>.json (from A4) and the locked
predictions. Writes:
  scored_<tag>.csv          every cell, every method, with the power/time error split
  score_summary_<tag>.csv   median absolute, signed and maximum error per model, phase, method
  score_capped_<tag>.csv    the same, split by capped and uncapped cells
  decision_<tag>.csv        the decision rule: roofline against each baseline, per model
  figures/fig_pred_vs_meas_<tag>.pdf

Cross-card rule: when a measured job ran on a different V100, every model
is shifted (cap by the anchor-GEMM difference, P_static by the anchor-copy difference)
and the shifted prediction is primary; the locked unshifted one stays in the table.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from a3_predict import locked_models  # noqa: E402

from eroof import figures, roofline  # noqa: E402
from eroof.paths import analysis_dir, lock_dir  # noqa: E402

PRIMARY = "measured_T_E_j"
BASELINES = ["tdp_E_j", "util_E_j", "flop_E_j", "cap_T_E_j"]


def join_keys(model: str) -> list[str]:
    return ["model", "batch", "out_len", "phase"] if model == "qwen" else ["model", "batch", "res", "phase"]


def shifted_models(models: dict, chk: dict) -> tuple[dict, bool]:
    fit = models[""]
    other = chk.get("gpu_uuid") and fit.get("gpu_uuid") and chk["gpu_uuid"] != fit["gpu_uuid"]
    if not (other and chk.get("anchor_gemm_w") and fit.get("anchor_gemm_w")):
        return models, False
    return {p: roofline.anchor_shift(m, chk["anchor_gemm_w"], chk.get("anchor_stream_w")) if m.get("anchor_gemm_w")
            else m for p, m in models.items()}, True


def score_row(models: dict, ms: dict, r) -> dict:
    """Shifted blind variants, the measured-time variant, baselines and the error split."""
    out = {}
    for prefix, m in ms.items():
        bo = r["bytes_out_mm"] if m.get("form") == "secondary" and not pd.isna(r["bytes_out_mm"]) else 0.0
        for v in ("roofline", "roofline_launch", "measured_T"):
            p = roofline.predict2(m, r["flops_tc"], r["flops_simt"], r["bytes"], r["n_ops"], v,
                                  t_meas=r["T_meas_s"], bytes_out=bo)
            tag = f"{prefix}{v}"
            out.update({f"{tag}_E_j": p["E_j"], f"{tag}_P_w": p["P_w"], f"{tag}_T_s": p["T_s"],
                        f"{tag}_capped": p["capped"]})
            if prefix == "":  # error split: ln(E_pred/E_meas) = ln(P_pred/P_meas) + ln(T_pred/T_meas)
                out[f"{v}_lnE"] = math.log(p["E_j"] / r["E_meas_j"])
                out[f"{v}_lnP"] = math.log(p["P_w"] / (r["E_meas_j"] / r["T_meas_s"]))
                out[f"{v}_lnT"] = math.log(p["T_s"] / r["T_meas_s"])
    for name, v in roofline.baselines(ms[""], r["flops"], r["T_meas_s"], r.get("util")).items():
        out[f"{name}_E_j"] = v
    return out


def decide(summary: pd.DataFrame, noise: pd.Series, roof: str, baselines: list[str]) -> list[dict]:
    """The decision rule. Per model: a phase is a win when the roofline's median absolute error is
    lower than the baseline's by more than that phase's noise floor, a loss the other way,
    otherwise a tie. Verdict: win (loss) when wins (losses) reach a majority of the phases,
    2 of 3 for the diffusion models and PixArt-alpha; otherwise tie."""
    rows = []
    for model, g in summary.groupby("model"):
        piv = g.pivot_table(index="phase", columns="method", values="median_abs_err")
        if roof not in piv:
            continue
        need = len(piv) // 2 + 1
        for b in baselines:
            if b not in piv:
                continue
            detail, wins, losses = [], 0, 0
            for phase in piv.index:
                d = piv.loc[phase, b] - piv.loc[phase, roof]
                nf = float(noise.get((model, phase), 0.0) or 0.0)
                res = "win" if d > nf else ("loss" if -d > nf else "tie")
                wins += res == "win"
                losses += res == "loss"
                detail.append(f"{phase}:{res} ({piv.loc[phase, roof]:.3f} vs {piv.loc[phase, b]:.3f}, floor {nf:.3f})")
            verdict = "win" if wins >= need else ("loss" if losses >= need else "tie")
            rows.append({"model": model, "roofline_method": roof, "baseline": b, "phases": len(piv),
                         "wins": wins, "losses": losses, "verdict": verdict, "detail": "; ".join(detail)})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--lock", default=str(lock_dir() / "roofline_v100.json"))
    ap.add_argument("--verify-lock", action="store_true")
    a = ap.parse_args(argv)
    out = analysis_dir()
    lk = roofline.read_lock(Path(a.lock))
    models = locked_models(lk["content"])
    if a.verify_lock:
        pl = roofline.read_lock(lock_dir() / f"predictions_{a.tag}.json")
        name = f"predictions_{a.tag}.csv"
        if roofline.sha256_file(lock_dir() / name) != pl["file_sha256"][name]:
            raise SystemExit("predictions file does not match its lock")
        if pl["content"]["roofline_lock_sha256"] != lk["lock_sha256"]:
            raise SystemExit("predictions were made with a different roofline lock")
        pred = pd.read_csv(lock_dir() / name)
        print(f"[lock] predictions verified, locked {pl['created_utc']}")
    else:
        pred = pd.read_csv(out / f"predictions_{a.tag}.csv")
    meas = pd.read_csv(out / f"measured_{a.tag}.csv")
    checks = json.loads((out / f"checks_{a.tag}.json").read_text())

    rows = []
    for model, g in meas.groupby("model"):
        k = join_keys(model)
        p = pred[pred["model"] == model].drop_duplicates(subset=k)
        p = p.drop(columns=[c for c in ("steps", "out_len", "res") if c in p and c not in k])
        p = p.rename(columns={c: f"locked_{c}" for c in p.columns if c.endswith(("_E_j", "_P_w", "_T_s", "_capped"))})
        rows.append(g.merge(p, on=k, how="inner"))
    df = pd.concat(rows, ignore_index=True)

    new = []
    for _, r in df.iterrows():
        ms, shifted = shifted_models(models, checks.get(r["session"], {}))
        new.append({**score_row(models, ms, r), "shifted": shifted})
    df = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)

    methods = [c for c in df.columns if c.endswith("_E_j") and not c.startswith("locked_")
               and c not in ("E_meas_j",)]
    summary = roofline.score(df, methods)
    capped = []
    for flag, g in df.groupby("roofline_capped"):
        s = roofline.score(g, [PRIMARY, "roofline_E_j", "roofline_launch_E_j"] + [b for b in BASELINES if b in g])
        capped.append(s.assign(roofline_capped=flag))
    noise = df.groupby(["model", "phase"])["E_spread"].median() if "E_spread" in df else pd.Series(dtype=float)
    dec = []
    for roof in [PRIMARY, "roofline_E_j", "roofline_launch_E_j", "sec_measured_T_E_j", "sec_roofline_E_j"]:
        dec += decide(summary, noise, roof, [b for b in BASELINES if b in df])
    df.to_csv(out / f"scored_{a.tag}.csv", index=False)
    summary.to_csv(out / f"score_summary_{a.tag}.csv", index=False)
    pd.concat(capped, ignore_index=True).to_csv(out / f"score_capped_{a.tag}.csv", index=False)
    pd.DataFrame(dec).to_csv(out / f"decision_{a.tag}.csv", index=False)
    figures.pred_vs_meas(df, [c for c in [PRIMARY, "roofline_E_j", "roofline_launch_E_j", "tdp_E_j", "flop_E_j"]
                              if c in df], out / "figures", name=f"fig_pred_vs_meas_{a.tag}")
    print(summary.pivot_table(index=["model", "phase"], columns="method", values="median_abs_err")
          .round(3).to_string())
    if dec:
        print(pd.DataFrame(dec)[["model", "roofline_method", "baseline", "wins", "losses", "verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
