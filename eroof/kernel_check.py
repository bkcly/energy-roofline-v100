"""Which GPU kernel each calibration GEMM shape uses, to confirm which ones run on tensor cores.

  python -m eroof.kernel_check --name kernels_<jobid>

One call of every GEMM shape in the calibration plan runs under the PyTorch
profiler (activity trace only, no hardware counters), after one warm call. The
kernel names show whether the thin FP16 GEMMs really run on tensor cores and the
FP32 ones on CUDA cores. No power or timing is recorded. It runs as the last step
of the count job, in its own process, so a profiler failure cannot touch any
measurement; a shape whose profiling fails is written down with the error.
"""

from __future__ import annotations

import argparse
import json

import torch

from . import microbench as mb
from .meta import _revision
from .paths import runs_dir


def kernel_names(spec: dict) -> dict:
    if not torch.cuda.is_available():
        return {"status": "skipped: no GPU"}
    try:
        from torch.profiler import ProfilerActivity, profile

        dt = torch.float32 if spec.get("dtype", "float16") == "float32" else torch.float16
        M, N, K = spec["M"], spec["N"], spec["K"]
        a = torch.randn(M, K, device="cuda", dtype=dt)
        b = torch.randn(K, N, device="cuda", dtype=dt)
        c = torch.empty(M, N, device="cuda", dtype=dt)
        torch.mm(a, b, out=c)  # warm call: the library picks and loads its kernel here
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            torch.mm(a, b, out=c)
            torch.cuda.synchronize()
        names = sorted({e.name for e in prof.events() if str(getattr(e, "device_type", "")).endswith("CUDA")})
        del a, b, c
        torch.cuda.empty_cache()
        return {"status": "ok" if names else "no kernel events recorded", "kernels": names}
    except Exception as e:  # noqa: BLE001
        return {"status": f"failed: {type(e).__name__}: {e}"}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    rows = []
    for spec in mb.calibration_plan(quick=a.quick):
        if spec["kind"] != "gemm":
            continue
        r = {"block": mb.block_name(spec), "M": spec["M"], "N": spec["N"], "K": spec["K"],
             "dtype": spec.get("dtype", "float16"), **kernel_names(spec)}
        rows.append(r)
        print(f"[kernels] {r['block']}: {r['status']} {r.get('kernels', '')}", flush=True)
    out = runs_dir() / a.name
    out.mkdir(parents=True, exist_ok=True)
    result = {"torch": torch.__version__,
              "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
              **_revision(), "shapes": rows}
    (out / "kernels.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
