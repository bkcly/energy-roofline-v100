"""Energy roofline: fit, lock, predict, baselines, score.

Power model (Choi et al., IPDPS 2013, extended with a CUDA-core FLOP term):
    P = min(P_static + e_tc * F_tc + e_simt * F_simt + e_byte * B, P_limit)
The cap is part of the fit as well as the prediction: on the V100 the GPU's own power
limiter holds heavy tensor-core work just under P_limit.
F_tc   tensor-core FLOP/s (FP16 GEMM, convolution, attention)
F_simt CUDA-core FLOP/s of matrix multiplies (FP32 GEMM)
B      bytes/s moved to and from GPU memory
In the fit only, the FLOPs of the simple loop kernels (the fma ladder and the
arithmetic of the stream blocks) get their own price e_fma, when the calibration has
FP32 GEMMs; the model phases have no such FLOPs, so predictions do not use e_fma.

Time model for a phase with FLOPs W, bytes Q and n_ops ops:
    roofline         T = max(W / F_ceil, Q / B_ceil)
    roofline_launch  T = max(W / F_ceil, Q / B_ceil, n_ops * t_op)
    measured_T       T = measured time (separates power error from time error)
Then F = W / T, B = Q / T, P from the formula (capped at the power limit), E = P T.

Baselines (they cannot predict time, so they use the measured time):
    tdp      E = P_limit * T_meas
    util     E = (P_idle + (P_limit - P_idle) * util) * T_meas
    flop     E = k * W, with k (J/FLOP) from the calibration GEMMs
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, nnls

PARAMS = ["P_static", "e_tc", "e_simt", "e_byte"]
PARAMS2 = PARAMS + ["e_out"]  # secondary form: adds a price per byte written by matrix ops
FIT_KINDS = ["gemm", "stream", "fma"]
CAP_BIT = 0x4  # NVML clocks-event (throttle) reason: software power cap
FAMILIES = ["gemm_fp16", "gemm_fp32", "stream", "fma"]


def _params(form: str, split: bool = False) -> list[str]:
    if form not in ("primary", "secondary"):
        raise ValueError(form)
    return PARAMS + (["e_fma"] if split else []) + (["e_out"] if form == "secondary" else [])


def _design(b: pd.DataFrame, form: str = "primary", split: bool = False) -> np.ndarray:
    """Columns in the order of _params(form, split). With split, CUDA-core FLOPs of
    GEMM blocks stay in F_simt and those of the other kernels (fma, stream) move to F_fma."""
    fs = b["F_simt_rate"].to_numpy(float)
    gemm = (b["kind"] == "gemm").to_numpy() if "kind" in b else np.ones(len(b), bool)
    cols = [np.ones(len(b)), b["F_tc_rate"], np.where(gemm | (not split), fs, 0.0), b["B_rate"]]
    if split:
        cols.append(np.where(gemm, 0.0, fs))
    if form == "secondary":
        cols.append(b["B_out_rate"].fillna(0.0) if "B_out_rate" in b else np.zeros(len(b)))
    return np.column_stack(cols).astype(float)


def _stats(y: np.ndarray, pred: np.ndarray) -> dict:
    if len(y) == 0:
        return {"n": 0}
    resid = y - pred
    ss_tot = ((y - y.mean()) ** 2).sum()
    return {"n": int(len(y)),
            "r2": float(1 - (resid ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
            "rmse_w": float(np.sqrt((resid ** 2).mean())),
            "max_abs_resid_w": float(np.abs(resid).max()),
            "max_rel_resid": float(np.abs(resid / y).max())}


def families(b: pd.DataFrame) -> pd.Series:
    """gemm_fp16 (tensor cores), gemm_fp32 (CUDA cores), stream, fma, or the kind itself.
    Rows from the first calibration job have no dtype column: they are FP16 GEMMs."""
    fam = b["kind"].astype(str).copy()
    dt = b["dtype"] if "dtype" in b else pd.Series("float16", index=b.index)
    g = b["kind"] == "gemm"
    fam[g] = np.where(dt[g].fillna("float16").astype(str) == "float32", "gemm_fp32", "gemm_fp16")
    return fam


def block_power(m: dict, b: pd.DataFrame, form: str = "primary") -> np.ndarray:
    """Model power for calibration rows (rates in the columns of blocks_with_power.csv)."""
    split = "e_fma" in m
    c = np.array([m.get(k, 0.0) for k in _params(form, split)])
    return np.minimum(_design(b, form, split) @ c, m["power_limit"])


def cap_level(blocks: pd.DataFrame, official: float) -> dict:
    """The cap level: median power of the FP16 GEMM blocks (anchor included) with the power-cap
    reason set in at least half of their samples; between 5% and 50% is flagged."""
    g = blocks[families(blocks).eq("gemm_fp16")].dropna(subset=["power_w"])
    if "cap_share" not in g or g["cap_share"].isna().all():
        return {"P_cap": float(official), "rule": "official limit (no throttle data)", "n_capped": 0, "flagged": []}
    capped = g[g["cap_share"] >= 0.5]
    flagged = g[(g["cap_share"] > 0.05) & (g["cap_share"] < 0.5)]["block_id"].astype(str).tolist()
    if not len(capped):
        return {"P_cap": float(official), "rule": "official limit (no capped block)", "n_capped": 0,
                "flagged": flagged}
    return {"P_cap": float(capped["power_w"].median()), "rule": "median of capped FP16 GEMM blocks",
            "n_capped": int(len(capped)), "flagged": flagged,
            "capped_range_w": [float(capped["power_w"].min()), float(capped["power_w"].max())]}


def _solve(b: pd.DataFrame, cap: float, form: str, split: bool = False):
    """Bounded least squares of min(X u, cap) on y, u >= 0, from fixed starting points."""
    X = _design(b, form, split)
    y = b["power_w"].to_numpy(float)
    scale = X.max(axis=0)
    scale[scale == 0] = 1.0
    Xs = X / scale
    u_lin, _ = nnls(Xs, y)
    below = y < 0.9 * cap
    u0, _ = nnls(Xs[below], y[below]) if below.sum() >= X.shape[1] else (u_lin, None)
    best = None
    out_starts = (0.0, 100.0, 300.0) if form == "secondary" else (None,)
    for tc_start in (0.0, 100.0, 300.0, 1000.0, 3000.0):  # tensor-core term in W at the largest rate
        for out_start in out_starts:
            x0 = u0.copy()
            x0[1] = tc_start
            if out_start is not None:
                x0[-1] = out_start  # e_out is the last column
            r = least_squares(lambda u: np.minimum(Xs @ u, cap) - y, x0, bounds=(0.0, np.inf))
            if best is None or r.cost < best.cost - 1e-9:
                best = r
    coef = best.x / scale
    # a term with no data at all (e.g. no written-bytes column in the first calibration
    # job) is unidentified: it keeps its starting value, so set it to zero
    empty = ~X.any(axis=0)
    coef[empty], u_lin[empty] = 0.0, 0.0
    return coef, u_lin / scale, X, y


def fit(blocks: pd.DataFrame, p_idle: float, power_limit: float, cap_rule: str = "official",
        form: str = "primary", split_fma: bool = True) -> dict:
    """Non-negative fit of P = min(linear model, cap) on the calibration blocks (gemm, stream,
    fma; anchors included). cap_rule "official" caps at ``power_limit``; "measured" uses
    cap_level(). form "secondary" adds e_out * B_out. With
    split_fma and FP32 GEMM blocks present, the FLOPs of the fma and stream kernels
    get their own price e_fma and e_simt is the price of a CUDA-core GEMM FLOP; without
    FP32 GEMMs the fma ladder stays the only CUDA-core source. split_fma=False
    is the form as first registered. The plain uncapped non-negative fit is kept under
    "uncapped_nnls". Deterministic."""
    b = blocks[blocks["kind"].isin(FIT_KINDS)].dropna(subset=["power_w"])
    split = bool(split_fma and families(b).eq("gemm_fp32").any())
    params = _params(form, split)
    cap_info = cap_level(b, power_limit) if cap_rule == "measured" else \
        {"P_cap": float(power_limit), "rule": "official limit", "n_capped": None, "flagged": []}
    cap = cap_info["P_cap"]
    coef, u_lin, X, y = _solve(b, cap, form, split)
    pred = np.minimum(X @ coef, cap)
    fam = families(b)
    g16, g32, fma = b[fam == "gemm_fp16"], b[fam == "gemm_fp32"], b[fam == "fma"]
    stream = b[fam == "stream"]
    launch = blocks[blocks["kind"] == "launch"]
    anchor = blocks[blocks["block_id"] == "anchor_gemm"] if "block_id" in blocks else blocks.iloc[0:0]
    if len(anchor):  # k of the FLOP baseline: the anchor GEMM's energy per FLOP
        k_flop = float(anchor["power_w"].iloc[0] * anchor["elapsed_s"].iloc[0] / anchor["flops_tc"].iloc[0])
        k_src = "anchor_gemm"
    else:
        k_flop = float(np.median(g16["power_w"] * g16["elapsed_s"] / g16["flops_tc"]))
        k_src = "median of FP16 GEMM blocks"
    if len(g32):
        f_simt_ceil, f_simt_src = float(g32["F_simt_rate"].max()), "fastest FP32 GEMM"
    elif len(fma):
        f_simt_ceil, f_simt_src = float(fma["F_simt_rate"].max()), "fastest fma block (no FP32 GEMM)"
    else:
        f_simt_ceil, f_simt_src = 0.0, "none"
    if "cap_share" in b and b["cap_share"].notna().any():
        below = (b["cap_share"] <= 0.05).to_numpy()
    else:
        below = X @ coef < cap
    units = {"P_static": "W", "e_tc": "J/FLOP", "e_simt": "J/FLOP", "e_byte": "J/byte", "e_fma": "J/FLOP",
             "e_out": "J/byte", "F_ceil": "FLOP/s", "F_simt_ceil": "FLOP/s", "B_ceil": "byte/s", "t_op": "s",
             "k_flop": "J/FLOP"}
    lin = (" + e_fma F_fma" if split else "") + (" + e_out B_out" if form == "secondary" else "")
    return {
        **dict(zip(params, map(float, coef))),
        "form": form,
        "fma_split": split,
        "F_ceil": float(g16["F_tc_rate"].max()) if len(g16) else 0.0,
        "F_simt_ceil": f_simt_ceil, "F_simt_ceil_source": f_simt_src,
        "B_ceil": float(stream["B_rate"].max()) if len(stream) else 0.0,
        "t_op": float((launch["elapsed_s"] / launch["n_ops"]).median()) if len(launch) else 0.0,
        "k_flop": k_flop, "k_flop_source": k_src,
        "p_idle": float(p_idle),
        "power_limit": float(cap),               # the cap used in fit and predictions
        "power_limit_official": float(power_limit),  # for the TDP baseline
        "cap": cap_info,
        **_stats(y, pred),
        "below_cap": _stats(y[below], pred[below]),
        "n_blocks": int(len(b)),
        "n_blocks_at_cap": int((X @ coef >= cap).sum()),
        "fit_form": f"P = min(P_static + e_tc F_tc + e_simt F_simt + e_byte B{lin}, P_cap), coefficients >= 0"
                    + ("; F_fma = FLOP/s of the fma and stream kernels, fit only (D28)" if split else ""),
        "uncapped_nnls": {**dict(zip(params, map(float, u_lin))), **_stats(y, X @ u_lin)},
        "units": {k: v for k, v in units.items() if k in params or k not in PARAMS2 + ["e_fma"]},
    }


def bootstrap(blocks: pd.DataFrame, p_idle: float, power_limit: float, cap_rule: str = "measured",
              form: str = "primary", n: int = 1000, seed: int = 20261120, split_fma: bool = True) -> dict:
    """95% intervals from refits on resampled block repeats (each block keeps
    its own repeats, drawn with replacement). Reported, never used to change the fit."""
    rng = np.random.default_rng(seed)
    b = blocks[blocks["kind"].isin(FIT_KINDS)].dropna(subset=["power_w"]).reset_index(drop=True)
    groups = [g.index.to_numpy() for _, g in b.groupby("block_id")]
    split = bool(split_fma and families(b).eq("gemm_fp32").any())
    keys = _params(form, split) + ["power_limit"]
    draws = {k: [] for k in keys}
    for _ in range(n):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        f = fit(b.loc[idx].reset_index(drop=True), p_idle, power_limit, cap_rule, form, split_fma)
        for k in keys:
            draws[k].append(f[k])
    return {k: {"p2.5": float(np.percentile(v, 2.5)), "p50": float(np.percentile(v, 50)),
                "p97.5": float(np.percentile(v, 97.5))} for k, v in draws.items()} | {"n": n, "seed": seed}


def leave_one_family_out(blocks: pd.DataFrame, m: dict, form: str = "primary") -> dict:
    """Refit without one block family (same cap as the full fit) and predict it."""
    b = blocks[blocks["kind"].isin(FIT_KINDS)].dropna(subset=["power_w"])
    fam = families(b)
    out = {}
    for f in FAMILIES:
        held = b[fam == f]
        if not len(held) or (fam != f).sum() < len(_params(form, True)):
            continue
        sub = fit(b[fam != f], m["p_idle"], m["power_limit"], "official", form, m.get("fma_split", False))
        pred = block_power(sub, held, form)
        out[f] = {**_stats(held["power_w"].to_numpy(float), pred),
                  "params": {k: sub[k] for k in _params(form, sub["fma_split"])}}
    return out


def predict2(m: dict, flops_tc: float, flops_simt: float, nbytes: float, n_ops: float = 0,
             variant: str = "roofline", t_meas: float | None = None, bytes_out: float = 0.0) -> dict:
    """One call of a phase. Time from phase totals:
        roofline         T = max(W_tc / F_ceil + W_simt / F_simt_ceil, Q / B_ceil)
        roofline_launch  T = max(that, n_ops * t_op)
        measured_T       T = measured time
    then F = W / T, B = Q / T, power from the fitted form, capped at the cap level."""
    f_simt_ceil = m.get("F_simt_ceil") or 0.0
    if flops_simt and not f_simt_ceil:
        raise ValueError("CUDA-core FLOPs but no CUDA-core ceiling in the model")
    t_c = flops_tc / m["F_ceil"] + (flops_simt / f_simt_ceil if flops_simt else 0.0)
    t_m = nbytes / m["B_ceil"]
    t_l = n_ops * m.get("t_op", 0.0)
    if variant == "roofline":
        T = max(t_c, t_m)
    elif variant == "roofline_launch":
        T = max(t_c, t_m, t_l)
    elif variant == "measured_T":
        T = float(t_meas)
    else:
        raise ValueError(variant)
    T = max(T, 1e-12)
    P_lin = (m["P_static"] + m["e_tc"] * flops_tc / T + m.get("e_simt", 0.0) * flops_simt / T
             + m["e_byte"] * nbytes / T + m.get("e_out", 0.0) * bytes_out / T)
    P = min(P_lin, m["power_limit"])  # the same cap as in fit()
    bound = "launch" if variant == "roofline_launch" and t_l > max(t_c, t_m) else \
        ("compute" if t_c >= t_m else "memory")
    return {"T_s": T, "P_w": P, "E_j": P * T, "bound": bound, "capped": bool(P_lin >= m["power_limit"])}


def predict(m: dict, flops: float, nbytes: float, n_ops: int = 0, variant: str = "roofline",
            t_meas: float | None = None) -> dict:
    """All FLOPs on tensor cores (the form used before the tensor/CUDA-core split; kept for old callers)."""
    return predict2(m, flops, 0.0, nbytes, n_ops, variant, t_meas)


def baselines(m: dict, flops: float, t_meas: float, util_frac: float | None) -> dict:
    """The baselines. TDP uses the official limit; cap_T the measured cap level."""
    official = m.get("power_limit_official", m["power_limit"])
    out = {"tdp": official * t_meas, "flop": m["k_flop"] * flops, "cap_T": m["power_limit"] * t_meas}
    if util_frac is not None and not np.isnan(util_frac):
        out["util"] = (m["p_idle"] + (official - m["p_idle"]) * util_frac) * t_meas
    return out


def anchor_shift(m: dict, anchor_gemm_job: float, anchor_stream_job: float | None) -> dict:
    """For a job on a different V100: the cap moves by the difference in
    anchor-GEMM power (that block sits at the cap), P_static by the difference in
    anchor-copy power (below the cap)."""
    out = dict(m)
    d_cap = anchor_gemm_job - m["anchor_gemm_w"]
    out["power_limit"] = m["power_limit"] + d_cap
    out["anchor_shift_cap_w"] = d_cap
    if anchor_stream_job is not None and m.get("anchor_stream_w") is not None:
        d_static = anchor_stream_job - m["anchor_stream_w"]
        out["P_static"] = m["P_static"] + d_static
        out["anchor_shift_static_w"] = d_static
    return out


# ----------------------------------------------------------------------------- lock
def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


def write_lock(path: Path, content: dict, files: list[Path]) -> str:
    """Freeze ``content`` together with the hashes of the files it depends on.
    Returns the lock digest; commit the file to git right after."""
    names = [Path(f).name for f in files]
    # files with the same name (two counts.csv) are keyed by folder/name, so none is lost
    keys = [f"{Path(f).parent.name}/{n}" if names.count(n) > 1 else n for f, n in zip(files, names)]
    if len(set(keys)) != len(keys):
        raise ValueError(f"two lock inputs share a key: {keys}")
    body = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "content": content,
            "file_sha256": {k: sha256_file(f) for k, f in zip(keys, files)}}
    body["lock_sha256"] = hashlib.sha256(_canonical(body)).hexdigest()
    Path(path).write_text(json.dumps(body, indent=2, default=str))
    return body["lock_sha256"]


def read_lock(path: Path) -> dict:
    body = json.loads(Path(path).read_text())
    claimed = body.pop("lock_sha256")
    if hashlib.sha256(_canonical(body)).hexdigest() != claimed:
        raise ValueError(f"{path} was edited after locking")
    body["lock_sha256"] = claimed
    return body


# ----------------------------------------------------------------------------- scoring
def score(df: pd.DataFrame, pred_cols: list[str], meas_col: str = "E_meas_j") -> pd.DataFrame:
    """Signed relative error per row and method, and a summary by model and method."""
    rows = []
    for c in pred_cols:
        err = df[c] / df[meas_col] - 1
        for (model, phase), g in df.assign(err=err).groupby(["model", "phase"]):
            rows.append({"model": model, "phase": phase, "method": c, "n": len(g),
                         "median_abs_err": float(g["err"].abs().median()),
                         "median_signed_err": float(g["err"].median()),
                         "max_abs_err": float(g["err"].abs().max())})
    return pd.DataFrame(rows)
