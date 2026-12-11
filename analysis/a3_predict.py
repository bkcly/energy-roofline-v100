"""Step A3 (laptop): predictions from the locked roofline and the FLOP/byte counts.

  python analysis/a3_predict.py --counts $ER_DATA/runs/counts_pixart_<id> --tag pixart --lock-out
  python analysis/a3_predict.py --counts $ER_DATA/runs/counts_qwen_<id> $ER_DATA/runs/counts_sd15_<id> \
      --tag seen --lock-out --hash-sessions $ER_DATA/runs/llm_* $ER_DATA/runs/sd15_*

Both must run with --lock-out and be committed before the PixArt job is submitted
(the blind protocol). --hash-sessions writes the SHA-256 of the raw files of measured
but unopened sessions into the lock, without reading what they contain.

Predictions are per call (one prefill, one decode step, one text-encoder call, one
denoising step, one VAE decode), for every locked model (primary and secondary form,
and the earlier fits as labelled secondary results) and both blind
variants. Columns: <prefix><variant>_{T_s,P_w,E_j,capped}, with prefix "" for the
primary form, "sec_" for the secondary form, "d26_" and "nnls_" for the earlier fits,
"d27_" and "d27s_" for the two forms as first registered, without the fma price (the
prefixes are decision numbers from the design notes; see the README).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from eroof import roofline
from eroof.paths import analysis_dir, lock_dir

KEYS = ["model", "batch", "out_len", "steps", "res", "phase"]
PHASES = ["prefill", "decode", "text_encoder", "denoise", "vae_decode"]
RAW = ("trace.parquet", "events.parquet", "runs.csv", "blocks.csv", "meta.json")


def per_call(counts: pd.DataFrame) -> pd.DataFrame:
    c = counts[counts["phase"].isin(PHASES)].copy()
    if "flops_tc" not in c:  # counts from before the number-type split: every FLOP was a tensor-core FLOP
        print("[warn] counts without the number-type split: all FLOPs treated as tensor-core FLOPs")
        c["flops_tc"], c["flops_simt"] = c["flops"], 0.0
        c["bytes_out_mm"], c["bytes_small"] = 0.0, float("nan")
        c["counts_version"] = "pre-D27"
    else:
        c["counts_version"] = "D27"
    for k in ("flops", "flops_tc", "flops_simt", "bytes", "bytes_out_mm", "bytes_small", "n_ops"):
        c[k + "_per_call"] = c[k] / c["calls"]
    return c


def locked_models(content: dict) -> dict:
    """prefix -> model dict, for every model in the roofline lock."""
    ms = {"": content["fit"]}
    if content.get("fit_secondary"):
        ms["sec_"] = content["fit_secondary"]
    for name, prefix in (("d26_capped", "d26_"), ("uncapped_nnls", "nnls_"),
                         ("d27_registered", "d27_"), ("d27_registered_secondary", "d27s_")):
        if content.get("earlier_fits", {}).get(name):
            ms[prefix] = content["earlier_fits"][name]
    return ms


def predict_row(models: dict, r) -> dict:
    row = {}
    for prefix, m in models.items():
        out = r["bytes_out_mm_per_call"] if m.get("form") == "secondary" else 0.0
        for v in ("roofline", "roofline_launch"):
            p = roofline.predict2(m, r["flops_tc_per_call"], r["flops_simt_per_call"], r["bytes_per_call"],
                                  r["n_ops_per_call"], v, bytes_out=out)
            row.update({f"{prefix}{v}_T_s": p["T_s"], f"{prefix}{v}_P_w": p["P_w"],
                        f"{prefix}{v}_E_j": p["E_j"], f"{prefix}{v}_capped": p["capped"]})
            if prefix == "":
                row[f"{v}_bound"] = p["bound"]
    m = models[""]
    row["byte_energy_share"] = m["e_byte"] * r["bytes_per_call"] / row["roofline_E_j"]
    row["small_byte_share"] = r["bytes_small_per_call"] / r["bytes_per_call"] if r["bytes_per_call"] else float("nan")
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", nargs="+", required=True)
    ap.add_argument("--lock", default=str(lock_dir() / "roofline_v100.json"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--lock-out", action="store_true")
    ap.add_argument("--hash-sessions", nargs="*", default=[])
    a = ap.parse_args(argv)
    lk = roofline.read_lock(Path(a.lock))  # refuses an edited lock
    models = locked_models(lk["content"])
    counts = pd.concat([pd.read_csv(Path(d) / "counts.csv") for d in a.counts], ignore_index=True)
    c = per_call(counts)
    rows = []
    for _, r in c.iterrows():
        row = {k: r.get(k) for k in KEYS if k in r}
        row.update({"flops": r["flops_per_call"], "flops_tc": r["flops_tc_per_call"],
                    "flops_simt": r["flops_simt_per_call"], "bytes": r["bytes_per_call"],
                    "bytes_out_mm": r["bytes_out_mm_per_call"], "bytes_small": r["bytes_small_per_call"],
                    "n_ops": r["n_ops_per_call"], "counts_version": r["counts_version"]})
        row.update(predict_row(models, r))
        rows.append(row)
    pred = pd.DataFrame(rows)
    out = analysis_dir() / f"predictions_{a.tag}.csv"
    pred.to_csv(out, index=False)
    show = [k for k in KEYS if k in pred] + ["roofline_P_w", "roofline_E_j", "roofline_capped", "sec_roofline_E_j"]
    print(pred[[k for k in show if k in pred]].to_string(index=False))
    if a.lock_out:
        path = lock_dir() / f"predictions_{a.tag}.json"
        if path.exists():
            sys.exit(f"{path} already exists; predictions are written once.")
        raw = {}
        for d in a.hash_sessions:
            for f in RAW:
                p = Path(d) / f
                if p.exists():
                    raw[f"{Path(d).name}/{f}"] = roofline.sha256_file(p)
        content = {"roofline_lock_sha256": lk["lock_sha256"], "tag": a.tag, "n_rows": len(pred),
                   "models": sorted(k or "primary" for k in models), "raw_files_sha256": raw}
        digest = roofline.write_lock(path, content, [out] + [Path(d) / "counts.csv" for d in a.counts])
        # keep a copy of the predictions next to the lock so the hash can be checked later
        pred.to_csv(lock_dir() / f"predictions_{a.tag}.csv", index=False)
        print(f"\nLOCKED {path}\nsha256 {digest}\nNow run:  git add lock/ && git commit -m 'Lock {a.tag} predictions'")


if __name__ == "__main__":
    main()
