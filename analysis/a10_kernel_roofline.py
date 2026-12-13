"""Step A10 (laptop): kernel-level roofline from the profiling traces. AFTER-THE-FACT analysis
for the supporting material; it is not a locked test.

  python analysis/a10_kernel_roofline.py --traces $ER_DATA/runs/prof_qwen_<jobid> $ER_DATA/runs/prof_sd15_<jobid>

Every GPU kernel in a trace carries the "External id" of the PyTorch operation that launched it,
and every operation records its input shapes and number types. For the matrix operations
(mm, addmm, bmm, baddbmm, memory-efficient attention, cuDNN convolution) the FLOPs follow
PyTorch's own counting rules (torch.utils.flop_counter: 2MKN for a matrix multiply, 4 b h s_q s_k d
for attention, 2 x output elements x weight elements per output channel for a convolution), and the
bytes are the inputs read plus the output written, as in eroof/counting.py. The measured GPU time
of the kernels then gives each operation's FLOP rate. Operations are grouped by phase, name and
shapes. Other operations (copies, concatenations, normalizations, elementwise) carry no FLOPs in
this counting and are reported by their share of GPU time only.

Writes kernel_ops.csv and kernel_shares.csv in the analysis folder, and figures/fig_kernels_roofline.
"""

import argparse
import bisect
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from eroof.paths import REPO, analysis_dir  # noqa: E402

ELEM = {"c10::Half": 2, "c10::BFloat16": 2, "float": 4, "double": 8, "long int": 8, "int": 4, "bool": 1,
        "unsigned char": 1, "signed char": 1}
MATRIX_OPS = {"aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm", "aten::_efficient_attention_forward",
              "aten::cudnn_convolution"}
SETTING = re.compile(r"batch(\d+)_(?:out_len(\d+)|steps(\d+)_res(\d+))")
CLASS = [("matrix multiply", re.compile(r"^aten::(mm|addmm|bmm|baddbmm)$")),
         ("attention", re.compile(r"attention")),
         ("convolution", re.compile(r"convolution")),
         ("copy and concatenate", re.compile(r"^aten::(copy_|cat|contiguous|clone|index_select|index)$")),
         ("normalization", re.compile(r"norm|mean|pow|rsqrt|var")),
         ("other elementwise", re.compile(r"."))]


def op_class(name: str) -> str:
    for label, pat in CLASS:
        if pat.search(name):
            return label
    return "other elementwise"


def _numel(d) -> int:
    return int(np.prod(d)) if d else 1


def flops_bytes(name: str, dims: list, types: list, concrete: list) -> tuple[float, float]:
    """FLOPs and bytes (inputs read + output written) of one matrix operation, from its recorded shapes."""
    es = ELEM.get(types[0] if types else "", 2)
    if name == "aten::mm":
        (m, k), (_, n) = dims[0], dims[1]
        return 2.0 * m * k * n, es * (m * k + k * n + m * n)
    if name == "aten::addmm":  # bias, A, B
        (m, k), (_, n) = dims[1], dims[2]
        return 2.0 * m * k * n, es * (_numel(dims[0]) + m * k + k * n + m * n)
    if name in ("aten::bmm", "aten::baddbmm"):
        a, b = (dims[0], dims[1]) if name == "aten::bmm" else (dims[1], dims[2])
        bb, m, k = a
        n = b[2]
        extra = _numel(dims[0]) if name == "aten::baddbmm" else 0
        return 2.0 * bb * m * k * n, es * (extra + bb * (m * k + k * n + m * n))
    if name == "aten::_efficient_attention_forward":  # q, k, v as [B, M, H, K]
        q, k, v = dims[0], dims[1], dims[2]
        b, sq, h, d = q
        sk = k[1]
        dv = v[3]
        return 4.0 * b * h * sq * sk * d, es * (_numel(q) + _numel(k) + _numel(v) + b * sq * h * dv)
    if name == "aten::cudnn_convolution":  # input, weight, padding, stride, dilation, groups, ...
        x, w = dims[0], dims[1]
        pad, stride, dil = (json.loads(concrete[i]) for i in (2, 3, 4))
        n, _, hh, ww = x
        cout, cin_g, kh, kw = w
        ho = (hh + 2 * pad[0] - dil[0] * (kh - 1) - 1) // stride[0] + 1
        wo = (ww + 2 * pad[1] - dil[1] * (kw - 1) - 1) // stride[1] + 1
        out = n * cout * ho * wo
        return 2.0 * out * cin_g * kh * kw, es * (_numel(x) + _numel(w) + out)
    return 0.0, 0.0


def parse_trace(path: Path) -> pd.DataFrame:
    """One row per (phase, operation, shapes): calls, kernel time, FLOPs and bytes."""
    ev = json.load(gzip.open(path))["traceEvents"]
    ops = {}
    spans = []
    for e in ev:
        c = e.get("cat")
        if c == "cpu_op" and "External id" in e.get("args", {}):
            ops[e["args"]["External id"]] = e
        elif c == "user_annotation" and e.get("name", "").startswith("phase:"):
            spans.append((e["ts"], e["ts"] + e["dur"], e["name"].split(":")[1]))
    spans.sort()
    starts = [s[0] for s in spans]
    rows = defaultdict(lambda: {"calls": set(), "kernel_s": 0.0})
    for e in ev:
        if e.get("cat") != "kernel":
            continue
        op = ops.get(e.get("args", {}).get("External id"))
        if op is None:
            continue
        i = bisect.bisect_right(starts, op["ts"]) - 1
        if i < 0 or op["ts"] > spans[i][1]:
            continue
        a = op["args"]
        key = (spans[i][2], op["name"], json.dumps(a.get("Input Dims")), json.dumps(a.get("Input type")),
               json.dumps(a.get("Concrete Inputs")))
        r = rows[key]
        r["calls"].add(a["External id"])
        r["kernel_s"] += e["dur"] * 1e-6
    out = []
    for (phase, name, dims, types, conc), r in rows.items():
        f, b = (flops_bytes(name, json.loads(dims), json.loads(types), json.loads(conc))
                if name in MATRIX_OPS else (0.0, 0.0))
        n = len(r["calls"])
        out.append({"phase": phase, "op": name, "class": op_class(name), "dims": dims, "calls": n,
                    "kernel_s": r["kernel_s"], "flops": f * n, "bytes": b * n})
    df = pd.DataFrame(out)
    m = SETTING.search(path.name)
    df["setting"] = path.name.replace(".json.gz", "")
    df["batch"] = int(m.group(1)) if m else np.nan
    df["model"] = "qwen" if "qwen" in str(path.parent.name) else ("sd15" if "sd15" in str(path.parent.name) else
                                                                   path.parent.name)
    return df


def shares(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["model", "setting", "batch", "phase", "class"])["kernel_s"].sum().reset_index()
    g["share"] = g["kernel_s"] / g.groupby(["model", "setting", "phase"])["kernel_s"].transform("sum")
    return g


TABLE_SETTINGS = {("qwen", "batch1_out_len128"), ("qwen", "batch64_out_len128"), ("sd15", "batch1_steps4_res512"),
                  ("sd15", "batch16_steps4_res512")}
TABLE_PHASES = {"prefill", "decode", "denoise"}


def _wmedian(values, weights) -> float:
    o = np.argsort(values)
    v, w = np.asarray(values)[o], np.asarray(weights)[o]
    return float(v[np.searchsorted(np.cumsum(w) / w.sum(), 0.5)])


def position_table(df: pd.DataFrame, sh: pd.DataFrame, fit: dict) -> pd.DataFrame:
    """Per setting, phase and kind of matrix operation: share of GPU time, and the kernel-time-weighted
    median intensity, FLOP rate and share of the roof; plus the time share of copies and concatenations."""
    rows = []
    for (m, st, ph, cl), g in df[df["flops"] > 0].groupby(["model", "setting", "phase", "class"]):
        if (m, st) not in TABLE_SETTINGS or ph not in TABLE_PHASES:
            continue
        roof = np.minimum(fit["F_ceil"], g["ai"] * fit["B_ceil"])
        cp = sh[(sh["setting"] == st) & (sh["phase"] == ph) & (sh["class"] == "copy and concatenate")]["share"].sum()
        rows.append({"model": m, "setting": st, "phase": ph, "class": cl, "share": g["share"].sum(),
                     "ai": _wmedian(g["ai"], g["kernel_s"]), "tflops": _wmedian(g["rate"], g["kernel_s"]) / 1e12,
                     "pct_roof": 100 * _wmedian(g["rate"] / roof, g["kernel_s"]), "copy_share": cp})
    t = pd.DataFrame(rows)
    if len(t):
        t["batch"] = t["setting"].str.extract(r"batch(\d+)_")[0].astype(int)
        t = t.sort_values(["model", "batch", "phase", "class"], ascending=[True, True, False, True])
    return t


def write_table(t: pd.DataFrame, path: Path) -> None:
    names = {"qwen": "Qwen", "sd15": "SD v1.5"}
    lines = ["\\begin{tabular}{@{}llllrrrrr@{}}", "\\toprule",
             "Model & Batch & Phase & Operations & Time (\\%) & FLOP/byte & TFLOP/s & \\% of roof & Copies (\\%) \\\\",
             "\\midrule"]
    for _, r in t.iterrows():
        b = SETTING.search(r["setting"]).group(1)
        lines.append(f"{names.get(r['model'], r['model'])} & {b} & {r['phase']} & {r['class']} & {100 * r['share']:.0f} & "
                     f"{r['ai']:.0f} & {r['tflops']:.1f} & {r['pct_roof']:.0f} & {100 * r['copy_share']:.0f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", nargs="+", required=True, help="prof_<model>_<jobid> folders")
    ap.add_argument("--lock", default=str(REPO / "lock" / "roofline_v100.json"))
    ap.add_argument("--no-copy", action="store_true", help="do not write into paper/ (tests)")
    a = ap.parse_args(argv)
    parts = []
    for folder in a.traces:
        for p in sorted(Path(folder).glob("*.json.gz")):
            parts.append(parse_trace(p))
            print(f"read {p.name} ({Path(folder).name})")
    df = pd.concat(parts, ignore_index=True)
    df["ai"] = np.where(df["bytes"] > 0, df["flops"] / df["bytes"].where(df["bytes"] > 0), np.nan)
    df["rate"] = np.where(df["kernel_s"] > 0, df["flops"] / df["kernel_s"].where(df["kernel_s"] > 0), np.nan)
    df["share"] = df["kernel_s"] / df.groupby(["model", "setting", "phase"])["kernel_s"].transform("sum")
    out = analysis_dir()
    df.to_csv(out / "kernel_ops.csv", index=False)
    sh = shares(df)
    sh.to_csv(out / "kernel_shares.csv", index=False)
    fit = json.loads(Path(a.lock).read_text())["content"]["fit"]
    from eroof import figures

    figures.kernel_roofline(df, fit, out / "figures")
    t = position_table(df, sh, fit)
    t.to_csv(out / "kernel_positions.csv", index=False)
    if not a.no_copy:
        import shutil

        write_table(t, REPO / "paper" / "supp_kernel_table.tex")
        shutil.copy(out / "figures" / "fig_kernels_roofline.pdf", REPO / "paper" / "figures" / "fig_kernels_roofline.pdf")
    print(f"wrote kernel_ops.csv ({len(df)} groups), kernel_shares.csv, figures/fig_kernels_roofline")


if __name__ == "__main__":
    main()
