"""Calibration kernels.

Each block runs one kernel for a fixed time between two marks and returns one
row: how many FLOPs (tensor core and plain), how many bytes, how many kernel
launches, and the time window. The power for the row is read from the trace
later. The energy roofline is fitted on these rows.

Blocks
------
gemm    FP16 matrix multiply (M x K) @ (K x N). Small K = low intensity, large K = high.
        FLOPs 2MNK (tensor cores); bytes 2(MK + KN + MN), the minimum traffic.
        Thin GEMMs (small M, N = K = 8192) stream the K x N matrix from memory at a low
        tensor-core rate. FP32 GEMMs run on CUDA cores (the V100's tensor cores take FP16
        only), so their FLOPs count as CUDA-core FLOPs; bytes 4(MK + KN + MN).
        bytes_out_mm is the output written (es * M * N per call), for the second model form.
stream  copy / add / scale / fill / sum on 1 GiB tensors (far larger than the 6 MB L2).
        fill only writes; sum only reads.
fma     Triton kernel: load x, do K fused multiply-adds in registers, store. FP32
        CUDA-core FLOPs 2K per element, 8 bytes per element. Skipped without Triton.
launch  tiny in-place add on a one-element tensor: measures time per kernel launch.
sq_on   square wave: GEMMs for half a period, idle for the other half. Tests the sensor.
"""

from __future__ import annotations

import random
import time
from typing import Optional

import torch

from .marks import EventLog


def _dev():
    return ("cuda", torch.float16) if torch.cuda.is_available() else ("cpu", torch.float32)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _loop(fn, seconds: float) -> int:
    """Call fn repeatedly for about ``seconds``; chunks of ~50 ms between syncs."""
    t0 = time.perf_counter()
    fn()
    _sync()
    t_one = max(time.perf_counter() - t0, 1e-6)
    chunk = max(1, int(0.05 / t_one))
    iters = 1
    while time.perf_counter() - t0 < seconds:
        for _ in range(chunk):
            fn()
        _sync()
        iters += chunk
    return iters


def _warm(fn) -> None:
    """One untimed call before a block: compiles kernels, sets up the library's work
    buffers, and makes the chunk size in _loop come from a warm call."""
    fn()
    _sync()


def _row(log: EventLog, block_id: str, phase: str, kind: str, iters: int, params: dict,
         flops_tc: float = 0.0, flops_simt: float = 0.0, nbytes: float = 0.0, n_ops: int = 0,
         bytes_out_mm: float = 0.0) -> dict:
    ev = [r for r in log.rows if r["phase"] == phase and r["run_id"] == log.run_id]
    assert ev[-2]["edge"] == "start" and ev[-1]["edge"] == "end", "block marks out of order"
    t0, t1 = ev[-2]["t"], ev[-1]["t"]
    e0, e1 = ev[-2]["energy_mj"], ev[-1]["energy_mj"]
    return {"block_id": block_id, "phase": phase, "kind": kind, **params, "iters": iters,
            "t_start": t0, "t_end": t1, "elapsed_s": t1 - t0, "flops_tc": flops_tc * iters,
            "flops_simt": flops_simt * iters, "bytes": nbytes * iters, "n_ops": n_ops * iters,
            "bytes_out_mm": bytes_out_mm * iters,
            "energy_counter_j": (e1 - e0) / 1000.0 if (e0 >= 0 and e1 >= 0) else float("nan")}


def block_name(spec: dict) -> str:
    """Unique, readable name of a calibration block (also its run id, plus _r<rep>)."""
    k = spec["kind"]
    if k == "gemm":
        M, N, K = spec["M"], spec["N"], spec["K"]
        if spec.get("dtype", "float16") == "float32":
            return f"gemm32_M{M}_K{K}"
        return f"gemm_K{K}" if M == N else f"gemm_M{M}_K{K}"
    if k == "stream":
        return f"stream_{spec['stream_kind']}"
    if k == "fma":
        return f"fma_K{spec['K']}"
    if k == "launch":
        return "launch"
    raise ValueError(k)


def gemm_block(log: EventLog, M: int, N: int, K: int, seconds: float,
               block_id: Optional[str] = None, phase: str = "gemm", dtype: str = "float16") -> dict:
    """``dtype`` is the GPU number type: "float16" runs on tensor cores, "float32" on CUDA
    cores. FLOPs are booked by the declared type (on the Mac everything runs in FP32)."""
    if dtype not in ("float16", "float32"):
        raise ValueError(dtype)
    dev, dt = _dev()
    if dtype == "float32":
        dt = torch.float32
    a = torch.randn(M, K, device=dev, dtype=dt)
    b = torch.randn(K, N, device=dev, dtype=dt)
    c = torch.empty(M, N, device=dev, dtype=dt)
    es = a.element_size()
    _warm(lambda: torch.mm(a, b, out=c))
    with log.span(phase, force=True):
        iters = _loop(lambda: torch.mm(a, b, out=c), seconds)
    del a, b, c
    flops = 2.0 * M * N * K
    tc = dtype == "float16"
    name = block_id or block_name({"kind": "gemm", "M": M, "N": N, "K": K, "dtype": dtype})
    return _row(log, name, phase, "gemm", iters, {"M": M, "N": N, "K": K, "dtype": dtype},
                flops_tc=flops if tc else 0.0, flops_simt=0.0 if tc else flops,
                nbytes=es * (M * K + K * N + M * N), n_ops=1, bytes_out_mm=es * M * N)


def stream_block(log: EventLog, kind: str, n_bytes: int, seconds: float,
                 block_id: Optional[str] = None, phase: str = "stream") -> dict:
    dev, dt = _dev()
    n = n_bytes // torch.tensor([], dtype=dt).element_size()
    x = torch.randn(n, device=dev, dtype=dt)
    y = torch.empty_like(x)
    es = x.element_size()
    if kind == "copy":
        fn, nb, fl = (lambda: y.copy_(x)), 2 * n * es, 0
    elif kind == "add":
        z = torch.randn_like(x)
        fn, nb, fl = (lambda: torch.add(x, z, out=y)), 3 * n * es, n
    elif kind == "scale":
        fn, nb, fl = (lambda: torch.mul(x, 3.0, out=y)), 2 * n * es, n
    elif kind == "fill":
        fn, nb, fl = (lambda: y.fill_(1.0)), n * es, 0
    elif kind == "sum":
        fn, nb, fl = (lambda: torch.sum(x)), n * es, n
    else:
        raise ValueError(kind)
    _warm(fn)
    with log.span(phase, force=True):
        iters = _loop(fn, seconds)
    return _row(log, block_id or f"stream_{kind}", phase, "stream", iters,
                {"stream_kind": kind, "n_bytes": n_bytes}, flops_simt=fl, nbytes=nb, n_ops=1)


# Triton looks up the names a kernel uses (here `tl`) in this module's globals, so it must
# be imported at module level; importing it inside a function gave "tl is not defined" on
# the cluster (probe 10824010).
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _fma(x_ptr, y_ptr, n, K: tl.constexpr, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        a = tl.load(x_ptr + offs, mask=m, other=0.0)
        for _ in range(K):
            a = a * 0.999 + 0.001
        tl.store(y_ptr + offs, a, mask=m)
except Exception:  # Triton is not installed on the Mac
    triton = None
    _fma = None


def _fma_kernel():
    """The Triton kernel and module, or False where Triton is unavailable."""
    return (_fma, triton) if _fma is not None else False


def fma_block(log: EventLog, k_iters: int, n_elems: int, seconds: float,
              phase: str = "fma") -> Optional[dict]:
    kern = _fma_kernel() if torch.cuda.is_available() else False
    if not kern:
        return None
    fma, triton = kern
    x = torch.randn(n_elems, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    BLOCK = 1024
    grid = (triton.cdiv(n_elems, BLOCK),)
    call = lambda: fma[grid](x, y, n_elems, K=k_iters, BLOCK=BLOCK)  # noqa: E731
    try:
        _warm(call)  # Triton compiles here, once per K, outside the measured block
    except Exception as e:  # noqa: BLE001
        print(f"[fma] K={k_iters}: Triton kernel failed ({type(e).__name__}: {e}); block skipped", flush=True)
        return None
    with log.span(phase, force=True):
        iters = _loop(call, seconds)
    return _row(log, f"fma_K{k_iters}", phase, "fma", iters, {"K": k_iters, "n_elems": n_elems},
                flops_simt=2.0 * k_iters * n_elems, nbytes=8.0 * n_elems, n_ops=1)


def launch_block(log: EventLog, seconds: float, phase: str = "launch") -> dict:
    dev, dt = _dev()
    x = torch.zeros(1, device=dev, dtype=dt)
    _warm(lambda: x.add_(1))
    with log.span(phase, force=True):
        iters = _loop(lambda: x.add_(1), seconds)
    return _row(log, "launch", phase, "launch", iters, {}, n_ops=1)


def busy_gemm(seconds: float, n: int = 8192) -> None:
    dev, dt = _dev()
    n = n if dev == "cuda" else 256
    a = torch.randn(n, n, device=dev, dtype=dt)
    c = torch.empty_like(a)
    _loop(lambda: torch.mm(a, a, out=c), seconds)


def square_wave(log: EventLog, period_s: float, seconds: float, duty: float = 0.5,
                n: int = 2048) -> dict:
    """GEMMs for duty*period, idle for the rest, repeated for ``seconds``.
    Every on-interval is marked (phase sq_on), so the true edges are known."""
    dev, dt = _dev()
    n = n if dev == "cuda" else 128
    a = torch.randn(n, n, device=dev, dtype=dt)
    c = torch.empty_like(a)
    t_end = time.perf_counter() + seconds
    cycles = 0
    while time.perf_counter() < t_end:
        on_until = time.perf_counter() + duty * period_s
        with log.span("sq_on", step=cycles, force=True):
            while time.perf_counter() < on_until:
                torch.mm(a, a, out=c)
                _sync()
        rest = (1 - duty) * period_s
        time.sleep(max(0.0, rest))
        cycles += 1
    t_first = next(r["t"] for r in log.rows if r["phase"] == "sq_on" and r["run_id"] == log.run_id)
    return {"block_id": log.run_id, "phase": "square", "kind": "square", "period_s": period_s,
            "duty": duty, "cycles": cycles, "t_start": t_first, "t_end": log.rows[-1]["t"]}


# ----------------------------------------------------------------------------- plan
def calibration_plan(quick: bool = False) -> list[dict]:
    """Default calibration set. ``quick`` shrinks sizes and times for tests."""
    s = 0.3 if quick else 8.0  # seconds per block
    big = 512 if quick else 8192
    blocks = [{"kind": "gemm", "M": big, "N": big, "K": k, "seconds": s}
              for k in ([8, 64, 512] if quick else [8, 12, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192])]
    # thin GEMMs: tensor cores below the power cap
    blocks += [{"kind": "gemm", "M": m, "N": big, "K": big, "seconds": s}
               for m in ([8, 32] if quick else [8, 12, 16, 24, 32, 48, 64])]
    # FP32 GEMMs at the shapes of PixArt-alpha's T5 `wo` layers (CUDA cores)
    blocks += [{"kind": "gemm", "M": m, "N": n, "K": k, "dtype": "float32", "seconds": s}
               for m, n, k in ([(16, 256, 640)] if quick else [(240, 4096, 10240), (960, 4096, 10240),
                                                                (3840, 4096, 10240)])]
    blocks += [{"kind": "stream", "stream_kind": k, "n_bytes": (1 << 22) if quick else (1 << 30), "seconds": s}
               for k in ("copy", "add", "scale", "fill", "sum")]
    blocks += [{"kind": "fma", "K": k, "n_elems": 1 << 26, "seconds": s}
               for k in ([1, 4] if quick else [1, 2, 4, 8, 16, 32, 64, 128, 256])]
    blocks += [{"kind": "launch", "seconds": s}]
    return blocks


def run_block(log: EventLog, spec: dict) -> Optional[dict]:
    k = spec["kind"]
    if k == "gemm":
        return gemm_block(log, spec["M"], spec["N"], spec["K"], spec["seconds"],
                          dtype=spec.get("dtype", "float16"))
    if k == "stream":
        return stream_block(log, spec["stream_kind"], spec["n_bytes"], spec["seconds"])
    if k == "fma":
        return fma_block(log, spec["K"], spec["n_elems"], spec["seconds"])
    if k == "launch":
        return launch_block(log, spec["seconds"])
    raise ValueError(k)


def shuffled(blocks: list[dict], seed: int) -> list[dict]:
    b = list(blocks)
    random.Random(seed).shuffle(b)
    return b
