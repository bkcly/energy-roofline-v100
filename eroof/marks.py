"""Phase marks.

Every mark waits for the GPU to finish the work queued so far (synchronize), then
records the clock time, the phase name, start/end, a step number, the current
run id, and the GPU energy counter. The model code is never edited: marks come
from forward hooks on model parts, or from wrapping one method (the VAE decode).

Phase names used in this project
--------------------------------
LLM:        prefill, decode
Diffusion:  text_encoder, denoise, vae_decode
Session:    run (whole request), idle, warmup, anchor_gemm, anchor_stream
Calibration: one name per block (gemm, stream, fma, launch, sq_on)
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Optional

import pandas as pd

EVENT_COLUMNS = ["t", "phase", "edge", "step", "run_id", "energy_mj"]


def _default_sync() -> Callable[[], None]:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.synchronize
    except Exception:
        pass
    return lambda: None


class EventLog:
    def __init__(self, clock: Callable[[], float], energy_fn: Callable[[], int] = lambda: -1,
                 sync: Optional[Callable[[], None]] = None, enabled: bool = True):
        self.clock = clock
        self.energy_fn = energy_fn
        self.sync = sync or _default_sync()
        self.enabled = enabled  # False = run with no phase marks (overhead check)
        self.run_id = ""
        self.rows: list[dict] = []

    def mark(self, phase: str, edge: str, step: int = 0, force: bool = False) -> None:
        if not (self.enabled or force):
            return
        self.sync()
        t = self.clock()
        # the counter is read only at run and block edges (force=True); reading it at every
        # phase mark would add an NVML call inside each measured phase
        e = int(self.energy_fn()) if force else -1
        self.rows.append({"t": t, "phase": phase, "edge": edge, "step": int(step),
                          "run_id": self.run_id, "energy_mj": e})

    @contextmanager
    def span(self, phase: str, step: int = 0, force: bool = False):
        self.mark(phase, "start", step, force)
        try:
            yield
        finally:
            self.mark(phase, "end", step, force)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=EVENT_COLUMNS)


class HookHandle:
    """Counts calls of one hooked module; reset() before every new request."""

    def __init__(self):
        self.n = 0
        self.handles = []

    def reset(self):
        self.n = 0

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def hook_module(log: EventLog, module, phase_of_call: Callable[[int], str]) -> HookHandle:
    """Mark the start and end of every forward call of ``module``.

    phase_of_call(n) names the n-th call since the last reset. For the LLM,
    ``lambda n: "prefill" if n == 0 else "decode"``.
    """
    hh = HookHandle()

    def before(mod, args):
        log.mark(phase_of_call(hh.n), "start", hh.n)

    def after(mod, args, out):
        log.mark(phase_of_call(hh.n), "end", hh.n)
        hh.n += 1

    hh.handles.append(module.register_forward_pre_hook(before))
    hh.handles.append(module.register_forward_hook(after))
    return hh


def wrap_method(log: EventLog, obj, method: str, phase: str):
    """Mark a method that is not a forward call (the VAE's ``decode``).
    Returns a function that restores the original method."""
    original = getattr(obj, method)

    def wrapped(*args, **kwargs):
        with log.span(phase):
            return original(*args, **kwargs)

    setattr(obj, method, wrapped)
    return lambda: setattr(obj, method, original)


def mark_diffusion_pipeline(log: EventLog, pipe) -> list:
    """Hooks for Stable Diffusion (unet) and PixArt-alpha (transformer)."""
    handles = [hook_module(log, pipe.text_encoder, lambda n: "text_encoder")]
    core = getattr(pipe, "unet", None) or getattr(pipe, "transformer")
    handles.append(hook_module(log, core, lambda n: "denoise"))
    restore = wrap_method(log, pipe.vae, "decode", "vae_decode")
    return handles + [restore]


def mark_llm(log: EventLog, model) -> HookHandle:
    return hook_module(log, model, lambda n: "prefill" if n == 0 else "decode")
