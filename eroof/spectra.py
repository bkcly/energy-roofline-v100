"""Time-domain analysis: sensor square-wave response, step frequency, band energy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .label import intervals


def resample(trace: pd.DataFrame, col: str, t0: float, t1: float, dt: float) -> np.ndarray:
    t = trace["t"].to_numpy(float)
    p = trace[col].to_numpy(float)
    ok = ~np.isnan(p)
    grid = np.arange(t0, t1, dt)
    return np.interp(grid, t[ok], p[ok])


def ideal_wave(events: pd.DataFrame, run_id: str, t0: float, t1: float, dt: float) -> np.ndarray:
    """1 while a marked on-interval is running, 0 otherwise."""
    iv = intervals(events[events["run_id"] == run_id])
    iv = iv[iv["phase"] == "sq_on"]
    grid = np.arange(t0, t1, dt)
    x = np.zeros_like(grid)
    for a, b in zip(iv["t0"], iv["t1"]):
        x[(grid >= a) & (grid < b)] = 1.0
    return x


def sensor_response(s: dict, col: str, dt: float = 0.001, max_lag_s: float = 0.5) -> pd.DataFrame:
    """For each square-wave block: delay that best aligns the sensor with the true
    on/off pattern, and the amplitude the sensor reports relative to the slowest
    period (1.0 = fully resolved, near 0 = averaged away)."""
    rows = []
    sq = s["blocks"][s["blocks"]["kind"] == "square"]
    for _, b in sq.iterrows():
        t0, t1 = b["t_start"], b["t_end"]
        ideal = ideal_wave(s["events"], b["block_id"], t0, t1, dt)
        meas = resample(s["trace"], col, t0, t1 + max_lag_s, dt)
        n = len(ideal)
        best, best_lag = -np.inf, 0.0
        for k in range(0, int(max_lag_s / dt)):
            seg = meas[k:k + n]
            if len(seg) < n:
                break
            c = np.corrcoef(ideal, seg)[0, 1]
            if c > best:
                best, best_lag = c, k * dt
        k = int(best_lag / dt)
        seg = meas[k:k + n]
        on, off = seg[ideal > 0.5], seg[ideal < 0.5]
        rows.append({"period_s": b["period_s"], "lag_s": best_lag, "corr": best,
                     "swing_w": float(on.mean() - off.mean()) if len(on) and len(off) else np.nan})
    df = pd.DataFrame(rows).sort_values("period_s")
    ref = df["swing_w"].iloc[-1] if len(df) else np.nan
    df["amplitude_ratio"] = df["swing_w"] / ref
    df["power_col"] = col
    return df


def step_frequency(events: pd.DataFrame, run_id: str) -> float:
    iv = intervals(events[events["run_id"] == run_id])
    st = iv[iv["phase"] == "denoise"]["t0"].to_numpy()
    return float(1.0 / np.median(np.diff(st))) if len(st) > 2 else np.nan


def spectrum(x: np.ndarray, dt: float):
    x = x - x.mean()
    f = np.fft.rfftfreq(len(x), dt)
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    return f, p


def band_fraction(x: np.ndarray, dt: float, lo: float = 0.2, hi: float = 3.0) -> float:
    f, p = spectrum(x, dt)
    tot = p[1:].sum()
    return float(p[(f >= lo) & (f <= hi)].sum() / tot) if tot > 0 else np.nan


def aggregate(x: np.ndarray, n: int, aligned: bool, seed: int = 0) -> np.ndarray:
    """Sum of n copies of one GPU's trace, either in step or with random offsets."""
    if aligned:
        return n * x
    rng = np.random.default_rng(seed)
    return sum(np.roll(x, int(rng.integers(len(x)))) for _ in range(n))


def short_window_error(s: dict, col: str, lag: float) -> tuple[pd.DataFrame, float]:
    """Short-phase check: how well a single on-window of the square waves is measured. Each
    on-window's lag-shifted integrated energy is compared with plateau power x duration,
    where the plateau is the median power over the middle half of the longest period's
    on-windows. A burst that starts from idle is a harder case than a phase inside a run
    (clocks still ramping), so the error found here is an upper estimate."""
    from .label import cumulative, energy_between

    cum = cumulative(s["trace"], col)
    t = s["trace"]["t"].to_numpy(float)
    p = s["trace"][col].to_numpy(float)
    on = intervals(s["events"])
    on = on[on["phase"] == "sq_on"]
    sq = s["blocks"][s["blocks"]["kind"] == "square"]
    longest = sq.loc[sq["period_s"].idxmax(), "block_id"]
    ref = on[on["run_id"] == longest]
    plate = []
    for a, b in zip(ref["t0"], ref["t1"]):
        q = (b - a) / 4
        v = p[(t >= a + q + lag) & (t <= b - q + lag)]
        v = v[~np.isnan(v)]
        if len(v):
            plate.append(float(np.median(v)))
    p_on = float(np.median(plate))
    rows = []
    for _, blk in sq.iterrows():
        w = on[on["run_id"] == blk["block_id"]]
        if not len(w):
            continue
        d = (w["t1"] - w["t0"]).to_numpy(float)
        e = np.array([energy_between(cum, a, b, lag) for a, b in zip(w["t0"], w["t1"])])
        err = e / (p_on * d) - 1
        rows.append({"period_s": float(blk["period_s"]), "on_window_ms": float(1000 * np.median(d)),
                     "n_windows": int(len(w)), "median_err": float(np.median(err)),
                     "p90_abs_err": float(np.percentile(np.abs(err), 90))})
    return pd.DataFrame(rows).sort_values("on_window_ms").reset_index(drop=True), p_on
