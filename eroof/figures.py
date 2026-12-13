"""Figures for the paper. One function per figure; all save PDF and PNG."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PHASE_COLORS = {"prefill": "#0072B2", "decode": "#E69F00", "text_encoder": "#009E73",
                "denoise": "#D55E00", "vae_decode": "#CC79A7", "between": "#bbbbbb"}  # Okabe-Ito, colorblind safe
PHASE_NAMES = {"prefill": "prefill", "decode": "decode", "text_encoder": "text enc.",
               "denoise": "denoise", "vae_decode": "VAE dec."}
plt.rcParams.update({"font.size": 8, "figure.dpi": 150, "savefig.bbox": "tight"})


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    return out / f"{name}.pdf"


def timeline(panels: list[tuple[str, pd.DataFrame]], col: str, out: Path, name="fig_timeline",
             refs: dict[str, float] | None = None):
    """panels: (title, labeled samples of one run) -> power against time, each phase shaded
    from its first to its last sample. refs: {label: watts} drawn as dotted lines."""
    fig, axes = plt.subplots(len(panels), 1, figsize=(3.5, 0.92 * len(panels) + 0.22), squeeze=False)
    for ax, (title, lab) in zip(axes[:, 0], panels):
        t = lab["t"] - lab["t"].min()
        span = float(t.max()) or 1.0
        top = max(float(lab[col].max()), *(refs or {0: 0}).values()) * 1.12
        for ph, g in lab.groupby("phase"):
            if ph not in PHASE_NAMES:
                continue
            x0, x1 = float(t[g.index].min()), float(t[g.index].max())
            ax.axvspan(x0, x1, color=PHASE_COLORS[ph], alpha=0.25, lw=0)
            if x1 - x0 > 0.15 * span:  # wide: name in the middle; narrow: beside it
                ax.text((x0 + x1) / 2, 0.06 * top, PHASE_NAMES[ph], ha="center", va="bottom", fontsize=7)
            elif x0 < span / 2:
                ax.text(x1 + 0.01 * span, 0.06 * top, PHASE_NAMES[ph], ha="left", va="bottom", fontsize=7)
            else:
                ax.text(x0 - 0.01 * span, 0.06 * top, PHASE_NAMES[ph], ha="right", va="bottom", fontsize=7)
        ax.plot(t, lab[col], color="black", lw=0.6)
        for txt, w in (refs or {}).items():
            ax.axhline(w, color="#555555", lw=0.6, ls=":")
            ax.text(span, w + 0.02 * top, txt, ha="right", va="bottom", fontsize=6.5, color="#333333",
                    bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
        ax.set_xlim(0, span)
        ax.set_ylim(0, top)
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_ylabel("Power (W)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xlabel("Time since the request started (s)")
    fig.tight_layout(h_pad=0.4)
    return _save(fig, out, name)


SERIES = {("qwen", None): ("Qwen", "#222222", "o", "-"), ("sd15", 512): ("SD 512 px", "#117733", "s", "-"),
          ("sd15", 768): ("SD 768 px", "#44AA99", "s", "--"), ("pixart", 512): ("PixArt 512 px", "#AA4499", "^", "-")}


def measured_work(work: pd.DataFrame, cap_w: float, bursts: pd.DataFrame, out: Path,
                  name="fig_measured_work"):
    """What was measured, against batch size: (a) mean power of a whole request, (b) decode energy per
    token, (c) energy per image by phase, (d) denoising steps per second; and (e) the share of a single burst's energy that the sensor reads,
    against the burst's length. work: one row per model, resolution and batch; bursts: short_window_error."""
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 1.72), gridspec_kw={"width_ratios": [0.95, 0.75, 2.5, 0.8, 0.95]})
    get = {k: work[(work["model"] == k[0]) & (work["res"].isna() if k[1] is None else work["res"] == k[1])]
           .sort_values("batch") for k in SERIES}
    for ax, col in ((axes[0], "power_w"), (axes[3], "step_hz")):
        for k, (lab, color, mk, ls) in SERIES.items():
            g = get[k].dropna(subset=[col])
            if len(g):
                ax.plot(g["batch"], g[col], ls=ls, marker=mk, ms=3.2, lw=1, color=color, label=lab)
    ax = axes[0]
    ax.axhline(cap_w, color="#555555", lw=0.7, ls=":")
    ax.text(1, cap_w + 4, f"cap {cap_w:.0f} W", fontsize=6, va="bottom", ha="left", color="#333333")
    ax.set_ylim(0, 290)
    ax.set_title("(a) Mean power (W)", fontsize=7.5, loc="left")
    ax = axes[1]
    g = get[("qwen", None)]
    ax.plot(g["batch"], g["j_per_token"], "o-", ms=3.2, lw=1, color="#222222")
    for i in (0, -1):
        ax.annotate(f"{g['j_per_token'].iloc[i]:.{2 if i == 0 else 3}f}", (g["batch"].iloc[i], g["j_per_token"].iloc[i]), fontsize=6.5,
                    xytext=(4, 2) if i == 0 else (0, 5), textcoords="offset points", ha="left" if i == 0 else "center")
    ax.set_yscale("log")
    ax.set_ylim(0.05, 5)
    ax.set_yticks([0.1, 1], ["0.1", "1"])
    ax.set_title("(b) J per token", fontsize=7.5, loc="left")
    for ax in (axes[0], axes[1], axes[3]):
        ax.set_xscale("log", base=4)
        ax.set_xticks([1, 4, 16, 64], ["1", "4", "16", "64"])
        ax.minorticks_off()
        ax.set_xlabel("Batch size", fontsize=7)
    ax = axes[2]
    x, ticks, mids = 0.0, [], []
    for k in [k for k in SERIES if k[0] != "qwen"]:
        g, x0 = get[k], x
        for _, r in g.iterrows():
            bottom = 0.0
            for ph in ("denoise", "vae_decode", "text_encoder"):
                ax.bar(x, r[f"j_{ph}"], 0.8, bottom=bottom, color=PHASE_COLORS[ph], lw=0.4, edgecolor="white")
                bottom += r[f"j_{ph}"]
            ax.text(x, bottom + 25, f"{bottom:.0f}", ha="center", va="bottom", fontsize=4.9)
            ticks.append((x, f"{int(r['batch'])}"))
            x += 1.12
        mids.append(((x0 + x - 1.12) / 2, SERIES[k][0]))
        x += 1.0
    ax.set_xticks([v for v, _ in ticks], [s for _, s in ticks])
    for m, s in mids:
        ax.text(m, -0.2, s, ha="center", va="top", fontsize=6, transform=ax.get_xaxis_transform())
    ax.text(-0.02, -0.12, "batch", ha="right", va="top", fontsize=6, transform=ax.transAxes)
    ax.set_ylim(0, 1950)
    ax.set_title("(c) J per image, 50 steps", fontsize=7.5, loc="left")
    for ph in ("denoise", "vae_decode", "text_encoder"):
        ax.bar([0], [0], color=PHASE_COLORS[ph], label=PHASE_NAMES[ph])
    ax.legend(fontsize=5.8, frameon=False, loc="upper right", handlelength=1, handletextpad=0.4, labelspacing=0.2,
              borderaxespad=0)
    ax = axes[3]
    ax.set_yscale("log")
    ax.set_ylim(0.15, 40)
    ax.set_yticks([0.3, 1, 3, 10], ["0.3", "1", "3", "10"])
    ax.set_xlim(0.8, 22)
    ax.set_title("(d) Steps per s", fontsize=7.5, loc="left")
    for ax in axes:
        ax.tick_params(labelsize=6.5, length=2)
        ax.minorticks_off()
        ax.spines[["top", "right"]].set_visible(False)
    ax = axes[4]
    b = bursts.sort_values("on_window_ms")
    ax.axhline(100, color="#555555", lw=0.7, ls=":")
    ax.axvline(250, color="#999999", lw=0.7, ls="--")
    ax.plot(b["on_window_ms"], 100 * (1 + b["median_err"]), "D-", ms=2.8, lw=1, color="#555555")
    ax.text(225, 4, "250 ms", fontsize=6, ha="right", va="bottom", color="#333333")
    ax.set_xscale("log")
    ax.set_xticks([5, 50, 500], ["5", "50", "500"])
    ax.minorticks_off()
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("Burst length (ms)", fontsize=7)
    ax.set_title("(e) Energy read (%)", fontsize=7.5, loc="left")
    h, lab = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.6, rect=(0, 0.045, 1, 1))
    fig.legend(h, lab, fontsize=6.5, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.025), handlelength=2.2)
    return _save(fig, out, name)


def error_by_phase(df: pd.DataFrame, rows: list[tuple[str, str, str]], methods: list[tuple[str, str, str, str]],
                   out: Path, name="fig_error_by_phase", split_after: int | None = None, split_label: str = ""):
    """Predicted / measured energy per call, one dot per setting and repeat session.
    rows: (model, phase, row label), top to bottom; methods: (column, legend, color, marker)."""
    fig, ax = plt.subplots(figsize=(3.5, 0.2 * len(rows) + 0.62))
    off = np.linspace(-0.22, 0.22, len(methods))
    lo, hi = 1.0, 1.0
    for i, (model, phase, _) in enumerate(rows):
        g = df[(df["model"] == model) & (df["phase"] == phase)]
        for k, (c, _, color, mk) in enumerate(methods):
            r = (g[c] / g["E_meas_j"]).dropna().to_numpy()
            if not len(r):
                continue
            lo, hi = min(lo, r.min()), max(hi, r.max())
            jitter = (np.arange(len(r)) % 5 - 2) * 0.025
            ax.scatter(r, i + off[k] + jitter, s=9, color=color, marker=mk, alpha=0.75, lw=0)
    ax.axvline(1, color="black", lw=0.6)
    if split_after is not None:
        ax.axhline(split_after + 0.5, color="#555555", lw=0.5, ls="--")
        ax.text(hi * 1.15, split_after + 0.62, split_label, ha="right", va="top", fontsize=6.5, color="#333333")
    ax.set_xscale("log")
    ax.set_xlim(lo / 1.15, hi * 1.15)
    ticks = [t for t in (0.25, 0.5, 1, 2, 4) if lo / 1.15 <= t <= hi * 1.15]
    ax.set_xticks(ticks, [f"{t:g}\u00d7" for t in ticks])
    ax.minorticks_off()
    ax.set_yticks(range(len(rows)), [r[2] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel("Predicted / measured energy per call")
    ax.spines[["top", "right"]].set_visible(False)
    for c, lab_, color, mk in methods:
        ax.scatter([], [], s=12, color=color, marker=mk, label=lab_)
    ax.legend(fontsize=6.5, frameon=False, ncol=len(methods), loc="lower left", bbox_to_anchor=(0, 1.0),
              handletextpad=0.2, columnspacing=1.0, borderaxespad=0.2)
    return _save(fig, out, name)


def roofline(blocks: pd.DataFrame, fit: dict, phases: pd.DataFrame | None, out: Path, name="fig_roofline"):
    """Achieved FLOP/s vs intensity; color = measured power."""
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    x = np.logspace(-2, 4, 200)
    ax.plot(x, np.minimum(fit["F_ceil"], x * fit["B_ceil"]), "k--", lw=0.8, label="measured ceilings")
    b = blocks[blocks["kind"].isin(["gemm", "stream", "fma"])]
    sc = ax.scatter(b["intensity"], b["F_tc_rate"] + b["F_simt_rate"], c=b["power_w"], cmap="viridis",
                    s=14, marker="s", label="calibration")
    if phases is not None and len(phases):
        ax.scatter(phases["intensity"], phases["F_rate"], c=phases["power_w"], cmap="viridis", s=18,
                   marker="o", edgecolors="k", linewidths=0.4, label="model phases",
                   vmin=sc.get_clim()[0], vmax=sc.get_clim()[1])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
    ax.set_ylabel("FLOP/s")
    fig.colorbar(sc, ax=ax, label="Power (W)")
    ax.legend(fontsize=6, frameon=False)
    return _save(fig, out, name)


MODEL_MARKERS = {"qwen": ("o", "Qwen2.5-1.5B"), "sd15": ("s", "SD v1.5"), "pixart": ("^", "PixArt-α")}


def power_roof(x: np.ndarray, fit: dict) -> np.ndarray:
    """Locked power formula for a kernel that runs on the roof at intensity x (tensor-core FLOPs)."""
    rate = np.minimum(fit["F_ceil"], x * fit["B_ceil"])
    return np.minimum(fit["P_static"] + fit["e_tc"] * rate + fit["e_byte"] * rate / x, fit["power_limit"])


def roofline_phases(chains: pd.DataFrame, blocks: pd.DataFrame | None, fit: dict, out: Path,
                    name="fig_roofline_phases", read_band: tuple[float, float] | None = None):
    """Two panels sharing the intensity axis: (a) FLOP rate under the measured roofs, (b) power under
    the locked formula at the roof. chains: model, phase, batch, ai, F, P (one row per batch size);
    points of one model and phase are joined by arrows in order of batch size. read_band: (low, high)
    bytes/s reached by stream kernels that read memory, drawn as a band under the locked memory roof."""
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.45, 2.8), sharex=True, gridspec_kw={"hspace": 0.08})
    x = np.logspace(-1, 4, 300)
    ridge = fit["F_ceil"] / fit["B_ceil"]
    if read_band:
        ax.fill_between(x, np.minimum(fit["F_ceil"], x * read_band[0]), np.minimum(fit["F_ceil"], x * read_band[1]),
                        color="0.45", alpha=0.55, lw=0, zorder=0)
    ax.plot(x, np.minimum(fit["F_ceil"], x * fit["B_ceil"]), "k--", lw=0.8)
    ax.plot(x, np.minimum(fit["F_simt_ceil"], x * fit["B_ceil"]), "k:", lw=0.8)
    ax.text(9000, fit["F_ceil"] * 1.15, "FP16 tensor cores", ha="right", va="bottom", fontsize=6)
    ax.text(9000, fit["F_simt_ceil"] / 1.2, "FP32 CUDA cores", ha="right", va="top", fontsize=6)
    ax.text(0.6, 4e12, f"{fit['B_ceil'] / 1e9:.0f} GB/s", fontsize=6, ha="left", va="center")
    ax.axvline(ridge, color="0.6", lw=0.5, ls="-", zorder=0)
    ax.text(ridge * 1.08, 1.2e11, f"ridge {ridge:.0f}", fontsize=6, color="0.35", va="bottom")
    bx.plot(x, power_roof(x, fit), "k--", lw=0.8)
    bx.axhline(fit["P_static"], color="0.6", lw=0.6, ls=":", zorder=0)
    bx.text(0.12, fit["P_static"] + 3, f"constant {fit['P_static']:.0f} W", ha="left", va="bottom", fontsize=6,
            color="0.35")
    bx.text(9000, fit["power_limit"] + 4, f"cap {fit['power_limit']:.0f} W", ha="right", va="bottom", fontsize=6)
    bx.axvline(ridge, color="0.6", lw=0.5, ls="-", zorder=0)
    if blocks is not None and len(blocks):
        b = blocks[(blocks["intensity"] > 0) & blocks["kind"].isin(["gemm", "fma"])]
        ax.scatter(b["intensity"], b["F_tc_rate"] + b["F_simt_rate"], s=6, marker="s", color="0.75", lw=0,
                   zorder=1)
        bx.scatter(b["intensity"], b["power_w"], s=6, marker="s", color="0.75", lw=0, zorder=1)
    for (model, phase), g in chains.groupby(["model", "phase"], sort=False):
        g = g.sort_values("batch")
        c = PHASE_COLORS.get(phase, "k")
        mk = MODEL_MARKERS.get(model, ("o", model))[0]
        for axis, col in ((ax, "F"), (bx, "P")):
            axis.scatter(g["ai"], g[col], s=16, marker=mk, color=c, edgecolors="k", linewidths=0.3, zorder=3)
            pts = list(zip(g["ai"], g[col]))
            for p1, p2 in zip(pts[:-1], pts[1:]):
                axis.annotate("", xy=p2, xytext=p1, zorder=2,
                              arrowprops=dict(arrowstyle="-|>", color=c, lw=0.7, mutation_scale=6, shrinkA=2.5,
                                              shrinkB=2.5))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(5e10, 2.5e14)
    bx.set_ylim(0, 275)
    ax.set_ylabel("FLOP/s")
    bx.set_ylabel("Power (W)")
    bx.set_xlabel("Intensity (FLOP per byte)")
    for axis, tag in ((ax, "(a)"), (bx, "(b)")):
        axis.text(0.02, 0.97, tag, transform=axis.transAxes, va="top", fontsize=7)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    shapes = [plt.Line2D([], [], ls="", marker=m, color="0.3", markersize=4, label=lab)
              for key, (m, lab) in MODEL_MARKERS.items() if (chains["model"] == key).any()]
    colors = [plt.Line2D([], [], ls="", marker="o", color=PHASE_COLORS[p], markersize=4, label=PHASE_NAMES[p])
              for p in PHASE_NAMES if (chains["phase"] == p).any()]
    ax.legend(handles=shapes, loc="upper left", bbox_to_anchor=(0.06, 1.0), fontsize=6, frameon=False,
              handletextpad=0.2, borderaxespad=0.2)
    bx.legend(handles=colors, loc="lower right", fontsize=6, frameon=False, ncol=3, handletextpad=0.2,
              columnspacing=0.8, borderaxespad=0.1)
    return _save(fig, out, name)


CLASS_COLORS = {"matrix multiply": "#0072B2", "attention": "#D55E00", "convolution": "#009E73"}


def kernel_roofline(df: pd.DataFrame, fit: dict, out: Path, name="fig_kernels_roofline",
                    panels=(("qwen", "prefill", "Qwen prefill"), ("qwen", "decode", "Qwen decode"),
                            ("sd15", "denoise", "SD v1.5 denoising (512 px)"))):
    """Matrix operations of one phase on the measured roofs, smallest and largest batch of each model.
    Colour: kind of operation; circle: smallest batch, triangle: largest batch; area: share of the phase's
    GPU kernel time. Operations without counted FLOPs are left out (their share is in kernel_shares.csv)."""
    fig, axes = plt.subplots(1, len(panels), figsize=(6.6, 2.5), sharey=True)
    x = np.logspace(-1, 4, 200)
    for ax, (model, phase, title) in zip(axes, panels):
        d = df[(df["model"] == model) & (df["phase"] == phase) & (df["flops"] > 0)]
        if model == "sd15":
            d = d[d["setting"].str.endswith("res512")]
        ax.plot(x, np.minimum(fit["F_ceil"], x * fit["B_ceil"]), "k--", lw=0.8)
        ax.plot(x, np.minimum(fit["F_simt_ceil"], x * fit["B_ceil"]), "k:", lw=0.8)
        ax.axvline(fit["F_ceil"] / fit["B_ceil"], color="0.6", lw=0.5, zorder=0)
        if len(d):
            lo, hi = d["batch"].min(), d["batch"].max()
            for (b, cls), g in d.groupby(["batch", "class"]):
                if b not in (lo, hi):
                    continue
                ax.scatter(g["ai"], g["rate"], s=8 + 260 * g["share"], marker="o" if b == lo else "^",
                           color=CLASS_COLORS.get(cls, "0.5"), alpha=0.75, edgecolors="k", linewidths=0.3,
                           zorder=3)
            ax.text(0.03, 0.97, f"{title}\n\u25cb batch {int(lo)}   \u25b3 batch {int(hi)}", transform=ax.transAxes,
                    va="top", fontsize=6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(1e10, 2e14)
        ax.set_xlabel("Intensity (FLOP per byte)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("FLOP/s")
    handles = [plt.Line2D([], [], ls="", marker="s", color=c, markersize=5, label=k) for k, c in CLASS_COLORS.items()]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=6, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    return _save(fig, out, name)


def pred_vs_meas(df: pd.DataFrame, methods: list[str], out: Path, name="fig_pred_vs_meas"):
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    lo, hi = df["E_meas_j"].min() / 2, df["E_meas_j"].max() * 2
    ax.plot([lo, hi], [lo, hi], "k-", lw=0.6)
    for m in methods:
        ax.scatter(df["E_meas_j"], df[m], s=8, label=m)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Measured energy per call (J)")
    ax.set_ylabel("Predicted energy per call (J)")
    ax.legend(fontsize=6, frameon=False)
    return _save(fig, out, name)


def sensor(resp: pd.DataFrame, out: Path, name="fig_sensor"):
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for col, g in resp.groupby("power_col"):
        ax.plot(g["period_s"] * 1000, g["amplitude_ratio"], "o-", ms=3, label=col)
    ax.axhline(0.5, color="gray", lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("Square-wave period (ms)")
    ax.set_ylabel("Reported swing / true swing")
    ax.legend(fontsize=6, frameon=False)
    return _save(fig, out, name)


def step_frequency(df: pd.DataFrame, band: tuple[float, float], out: Path, name="fig_step_freq"):
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    ax.axhspan(band[0], band[1], color="orange", alpha=0.2, label=f"{band[0]} to {band[1]} Hz band")
    for (model, res), g in df.groupby(["model", "res"]):
        g = g.groupby("batch")["step_hz"].median()
        ax.plot(g.index, g.values, "o-", ms=3, label=f"{model} {res}px")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Denoising step frequency (Hz)")
    ax.legend(fontsize=6, frameon=False)
    return _save(fig, out, name)
