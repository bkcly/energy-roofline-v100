"""Background GPU power sampler.

Adapted from the author's earlier NVML monitor.
Changes for this project:

* Every sample carries the absolute ``time.perf_counter()`` value (column ``t``),
  the same clock the event log uses, so labels line up without offsets.
* One GPU only, selected by the UUID that CUDA reports. NVML numbers GPUs on its
  own and ignores CUDA_VISIBLE_DEVICES, so index 0 may not be your GPU.
* A fake backend with a scripted power curve, so the whole pipeline can be
  tested on a Mac without a GPU.

Signals recorded (NaN when the driver does not expose them):
  power_w        nvmlDeviceGetPowerUsage. Latest reading on V100; 1 s average on Ampere and newer.
  power_inst_w   NVML field 186 (instantaneous) on drivers that have it.
  energy_mj      cumulative energy counter (mJ since driver load).
"""

from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

COLUMNS = [
    "t", "t_unix", "power_w", "power_inst_w", "energy_mj", "temperature_c",
    "util_gpu_pct", "util_mem_pct", "clock_sm_mhz", "clock_mem_mhz", "throttle_reasons",
]


def _pkg_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return "unknown"


def _safe(fn, *args, default=None):
    try:
        return fn(*args)
    except Exception:
        return default


# --------------------------------------------------------------------------- backends
class NvmlBackend:
    """Reads one GPU through NVML. Read-only calls, no special permissions."""

    def __init__(self, uuid: Optional[str] = None, index: int = 0):
        import pynvml  # nvidia-ml-py

        self.nv = pynvml
        pynvml.nvmlInit()
        self.visible_count = pynvml.nvmlDeviceGetCount()
        if uuid:
            self.h = pynvml.nvmlDeviceGetHandleByUUID(uuid)
        else:
            self.h = pynvml.nvmlDeviceGetHandleByIndex(index)
        self._inst_field = getattr(pynvml, "NVML_FI_DEV_POWER_INSTANT", 186)
        self._inst_ok = True
        self._inst_ok = not math.isnan(self._inst())  # decided once; skipped every tick if unsupported
        # the throttle-reason call was renamed in newer NVML; keep the first one that works here
        self._reasons, self.reasons_fn_name = None, None
        for name in ("nvmlDeviceGetCurrentClocksEventReasons", "nvmlDeviceGetCurrentClocksThrottleReasons"):
            fn = getattr(pynvml, name, None)
            if fn is None:
                continue
            try:
                fn(self.h)
                self._reasons, self.reasons_fn_name = fn, name
                break
            except Exception:
                continue

    def _inst(self) -> float:
        if not self._inst_ok:
            return math.nan
        try:
            v = self.nv.nvmlDeviceGetFieldValues(self.h, [self._inst_field])[0]
            if v.nvmlReturn != 0:
                return math.nan
            # valueType: 0 double, 1 uint, 2 ulong, 3 ulonglong, 4 signed long long
            vt = getattr(v, "valueType", 1)
            raw = {0: "dVal", 1: "uiVal", 2: "ulVal", 3: "ullVal", 4: "sllVal"}.get(vt, "uiVal")
            raw = float(getattr(v.value, raw))
            # milliwatts on the drivers seen so far; same heuristic as the earlier monitor
            return raw / 1000.0 if raw > 5000 else raw
        except Exception:
            return math.nan

    def energy_mj(self) -> int:
        return int(_safe(self.nv.nvmlDeviceGetTotalEnergyConsumption, self.h, default=-1))

    def read(self, slow: bool = True) -> dict:
        """Power, instantaneous power and energy every tick. Temperature, clocks,
        utilization and throttle reasons only when ``slow`` (every 10th tick): each NVML
        call hands the Python lock back and forth, so fewer calls keep the 10 ms rhythm."""
        nv, h = self.nv, self.h
        p = _safe(nv.nvmlDeviceGetPowerUsage, h)
        row = {"power_w": math.nan if p is None else p / 1000.0,
               "power_inst_w": self._inst(), "energy_mj": self.energy_mj()}
        if slow:
            util = _safe(nv.nvmlDeviceGetUtilizationRates, h)
            row.update({
                "temperature_c": _safe(nv.nvmlDeviceGetTemperature, h, nv.NVML_TEMPERATURE_GPU, default=-1),
                "util_gpu_pct": -1 if util is None else util.gpu,
                "util_mem_pct": -1 if util is None else util.memory,
                "clock_sm_mhz": _safe(nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_SM, default=-1),
                "clock_mem_mhz": _safe(nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_MEM, default=-1),
                "throttle_reasons": -1 if self._reasons is None else _safe(self._reasons, h, default=-1),
            })
        return row

    def static_info(self) -> dict:
        nv, h = self.nv, self.h

        def dec(v):
            return v.decode() if isinstance(v, bytes) else v

        limit = _safe(nv.nvmlDeviceGetPowerManagementLimit, h)
        pci = _safe(nv.nvmlDeviceGetPciInfo, h)
        return {
            "gpu_name": dec(_safe(nv.nvmlDeviceGetName, h, default="unknown")),
            "gpu_uuid": dec(_safe(nv.nvmlDeviceGetUUID, h, default="unknown")),
            "pci_bus_id": dec(getattr(pci, "busId", "unknown")) if pci else "unknown",
            "driver_version": dec(_safe(nv.nvmlSystemGetDriverVersion, default="unknown")),
            "nvml_version": dec(_safe(nv.nvmlSystemGetNVMLVersion, default="unknown")),
            "power_limit_w": None if limit is None else limit / 1000.0,
            "nvml_visible_gpus": self.visible_count,
            "inst_field_supported": self._inst_ok,
            "energy_counter_supported": self.energy_mj() >= 0,
            "throttle_reasons_fn": self.reasons_fn_name,
            "nvidia_ml_py_version": _pkg_version("nvidia-ml-py"),
        }


class FakeBackend:
    """Scripted power for tests: power_fn(t) -> watts, with a sensor that holds
    each value for ``update_s`` seconds (like the V100's ~20 ms updates)."""

    def __init__(self, power_fn: Callable[[float], float] = lambda t: 50.0,
                 update_s: float = 0.02, power_limit_w: float = 300.0):
        self.power_fn = power_fn
        self.update_s = update_s
        self.power_limit_w = power_limit_w
        self._e_mj = 0.0
        self._last_t = time.perf_counter()
        self.visible_count = 1

    def energy_mj(self) -> int:
        now = time.perf_counter()
        # integrate the true curve finely so the counter is the ground truth
        n = max(1, int((now - self._last_t) / 0.001))
        dt = (now - self._last_t) / n
        for i in range(n):
            self._e_mj += self.power_fn(self._last_t + (i + 0.5) * dt) * dt * 1000.0
        self._last_t = now
        return int(self._e_mj)

    def read(self, slow: bool = True) -> dict:
        now = time.perf_counter()
        held = math.floor(now / self.update_s) * self.update_s
        row = {"power_w": self.power_fn(held), "power_inst_w": math.nan, "energy_mj": self.energy_mj()}
        if slow:
            row.update({"temperature_c": 40, "util_gpu_pct": 0, "util_mem_pct": 0, "clock_sm_mhz": 0,
                        "clock_mem_mhz": 0, "throttle_reasons": 0})
        return row

    def static_info(self) -> dict:
        return {"gpu_name": "fake", "gpu_uuid": "GPU-fake", "pci_bus_id": "fake",
                "driver_version": "fake", "nvml_version": "fake",
                "power_limit_w": self.power_limit_w, "nvml_visible_gpus": 1,
                "inst_field_supported": False, "energy_counter_supported": True}


def cuda_uuid() -> Optional[str]:
    """UUID of CUDA device 0 in NVML's format ("GPU-..."), or None."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        u = str(torch.cuda.get_device_properties(0).uuid)
        return u if u.startswith("GPU-") else "GPU-" + u
    except Exception:
        return None


def default_backend():
    """Real NVML on a GPU node, matched to CUDA's device by UUID. The fake sensor is used
    ONLY where there is no CUDA at all (Mac tests). On a GPU node any NVML problem raises,
    so a job can never record fake power."""
    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except Exception:
        has_cuda = False
    if not has_cuda:
        if os.environ.get("SLURM_JOB_ID"):
            raise RuntimeError("inside a SLURM job but PyTorch sees no GPU; refusing to record fake power")
        return FakeBackend()
    uuid = cuda_uuid()
    be = NvmlBackend(uuid=uuid)  # raises if NVML is missing or the UUID is not found
    if uuid is None and be.visible_count > 1:
        raise RuntimeError("NVML sees several GPUs and CUDA did not report its UUID; refusing to guess")
    return be


# --------------------------------------------------------------------------- monitor
@dataclass
class PowerMonitor:
    interval_ms: float = 10.0
    backend: object = None
    slow_every: int = 10  # temperature, clocks, utilization: every 10th tick (100 ms)

    def __post_init__(self):
        if self.backend is None:
            self.backend = default_backend()
        self.rows: list[dict] = []
        self._saved_n = 0      # rows already written to part files
        self._parts = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @staticmethod
    def clock() -> float:
        return time.perf_counter()

    def read_energy_mj(self) -> int:
        return self.backend.energy_mj()

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("monitor already started")
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="power-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=5)
        self._thread = None

    def _loop(self) -> None:
        dt = self.interval_ms / 1000.0
        next_tick = time.perf_counter()
        k = 0
        while not self._stop.is_set():
            t = time.perf_counter()
            row = self.backend.read(slow=(k % self.slow_every == 0))
            row["t"] = t
            row["t_unix"] = time.time()
            self.rows.append(row)
            k += 1
            next_tick += dt
            wait = next_tick - time.perf_counter()
            if wait > 0:
                self._stop.wait(wait)
            else:
                next_tick = time.perf_counter()  # fell behind; do not burst

    @staticmethod
    def _to_frame(rows: list[dict]) -> pd.DataFrame:
        return pd.DataFrame(rows, columns=COLUMNS)

    def frame(self) -> pd.DataFrame:
        rows = self.rows[:]  # snapshot: the monitor thread may still be appending
        return self._to_frame(rows).sort_values("t").reset_index(drop=True)

    def save(self, path: str | Path) -> Path:
        """Whole trace in one file; for short recordings such as the probe."""
        _atomic_parquet(self.frame(), Path(path))
        return Path(path)

    def save_part(self, folder: str | Path) -> Optional[Path]:
        """Write only the rows recorded since the last part. Small and quick, so the
        monitor thread is barely delayed (a full rewrite of a long trace stalls it)."""
        n = len(self.rows)
        if n <= self._saved_n:
            return None
        part = self.rows[self._saved_n:n]
        path = Path(folder) / f"trace_part{self._parts:04d}.parquet"
        self._parts += 1  # claim the name first, so an interrupted save never reuses it
        _atomic_parquet(self._to_frame(part), path)
        self._saved_n = n
        return path

    def gap_stats(self, exclude: Optional[list[tuple[float, float]]] = None) -> dict:
        """Gaps between samples, leaving out gaps that overlap ``exclude`` windows
        (checkpoint writes, which happen during idle gaps between runs)."""
        df = self.frame()
        if len(df) < 2:
            return {"n": len(df)}
        t = df["t"].to_numpy()
        gaps = pd.Series((t[1:] - t[:-1]) * 1000.0)
        keep = pd.Series(True, index=gaps.index)
        for a, b in exclude or []:
            keep &= ~((t[1:] >= a) & (t[:-1] <= b))
        g = gaps[keep]
        lim = 2 * self.interval_ms
        return {"n": len(df), "median_ms": float(g.median()), "p99_ms": float(g.quantile(0.99)),
                "max_ms": float(g.max()), "frac_over_2x": float((g > lim).mean()),
                "excluded_windows": len(exclude or []), "max_ms_all": float(gaps.max())}


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write to a temporary name, then rename: a kill mid-write never destroys a good file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def combine_parts(folder: str | Path) -> Optional[Path]:
    """Join trace_part*.parquet into trace.parquet (in time order), then delete the parts."""
    folder = Path(folder)
    parts = sorted(folder.glob("trace_part*.parquet"))
    if not parts:
        return None
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df = df.sort_values("t").reset_index(drop=True)
    _atomic_parquet(df, folder / "trace.parquet")
    for p in parts:
        p.unlink()
    return folder / "trace.parquet"
