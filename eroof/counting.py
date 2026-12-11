"""FLOP and byte counts per phase, in software.

No hardware counters are needed. A PyTorch dispatch mode sees every operation
(aten op) the model runs, with its input and output tensors:

* FLOPs come from PyTorch's own formulas (torch.utils.flop_counter), which cover
  matrix multiplies, convolutions and attention. Elementwise ops are not counted
  as FLOPs; they are memory bound, so their bytes matter, not their FLOPs.
* Bytes are "op-level traffic": for each op, the bytes of the tensors it reads
  plus the bytes it writes. View ops (reshape, transpose...) move no data and
  count zero. This matches eager PyTorch, where each op is roughly one kernel
  that reads its inputs from memory and writes its output back. It ignores
  reuse in the 6 MB L2 cache, so it overestimates traffic for small tensors.
  That is a stated limitation.
* n_ops counts data-moving ops, a proxy for kernel launches.
* FLOPs are split by the number type of the op's output: FP16/BF16 matrix
  multiplies, convolutions and attention run on tensor cores (flops_tc); FP32 ones
  (PixArt-alpha's T5 `wo` layers) run on CUDA cores (flops_simt). "flops" is the sum.
* bytes_out_mm: bytes written by ops that have a FLOP formula (matrix multiply,
  convolution, attention), for the second model form.
* bytes_small: the part of "bytes" that comes from tensors under 6 MiB, which may be
  served from the L2 cache instead of memory (reported, not used in the model).

Phases are set by the same hooks as the power marks (marks.hook_module), so
counts and measurements are split the same way.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

try:
    from torch.utils.flop_counter import flop_registry as _TORCH_FLOPS
except Exception:  # pragma: no cover
    _TORCH_FLOPS = {}

aten = torch.ops.aten
FLOPS = dict(_TORCH_FLOPS)
# CPU attention op (used in Mac tests) has the same leading q, k, v arguments
if hasattr(aten, "_scaled_dot_product_flash_attention_for_cpu") and aten._scaled_dot_product_flash_attention in FLOPS:
    FLOPS[aten._scaled_dot_product_flash_attention_for_cpu] = FLOPS[aten._scaled_dot_product_flash_attention]

_SKIP_PREFIX = ("empty", "detach", "lift_fresh", "_local_scalar_dense", "alias", "set_")
# _unsafe_view relabels a tensor's shape without moving data, but its schema carries no
# alias information, so _is_view misses it (matmul emits it after most linear layers).
_SKIP_EXACT = {"_unsafe_view"}
# Lookup ops read only the rows they pick, not the whole table: count the index tensor,
# the rows read (same size as the output) and the output written.
_GATHER = {"embedding", "index_select", "gather", "index"}


def _is_view(func) -> bool:
    for r in func._schema.returns:
        ai = r.alias_info
        if ai is not None and not ai.is_write:
            return True
    return False


L2_BYTES = 6 * 1024 * 1024  # V100 L2 cache
_TC_TYPES = (torch.float16, torch.bfloat16)


def _sizes(obj) -> list[int]:
    out = []
    for t in tree_flatten(obj)[0]:
        if isinstance(t, torch.Tensor) and t.device.type != "meta":
            logical = t.numel() * t.element_size()
            try:
                logical = min(logical, t.untyped_storage().nbytes())  # broadcast tensors
            except Exception:
                pass
            out.append(logical)
    return out


def _nbytes(obj) -> int:
    return sum(_sizes(obj))


def _small(obj) -> int:
    return sum(n for n in _sizes(obj) if n < L2_BYTES)


def _out_dtype(out):
    for t in tree_flatten(out)[0]:
        if isinstance(t, torch.Tensor) and t.is_floating_point():
            return t.dtype
    return None


class CountMode(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.phase = "none"
        self.flops = defaultdict(float)
        self.flops_tc = defaultdict(float)
        self.flops_simt = defaultdict(float)
        self.bytes = defaultdict(float)
        self.bytes_out_mm = defaultdict(float)
        self.bytes_small = defaultdict(float)
        self.n_ops = defaultdict(int)
        self.flop_errors = defaultdict(int)  # formula failures, reported, never silent

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = func._overloadpacket.__name__
        if _is_view(func) or name in _SKIP_EXACT or name.startswith(_SKIP_PREFIX):
            return out
        f = FLOPS.get(func._overloadpacket)
        if f is not None:
            try:
                n = float(f(*args, **kwargs, out_val=out))
                self.flops[self.phase] += n
                if _out_dtype(out) in _TC_TYPES:
                    self.flops_tc[self.phase] += n
                else:
                    self.flops_simt[self.phase] += n
            except Exception:
                self.flop_errors[name] += 1
            self.bytes_out_mm[self.phase] += _nbytes(out)
        if name in _GATHER:
            table = args[1] if name == "embedding" else args[0]  # embedding(weight, indices); others (self, ...)
            idx = [a for a in tree_flatten((args, kwargs))[0]
                   if isinstance(a, torch.Tensor) and a is not table and not a.is_floating_point()]
            self.bytes[self.phase] += _nbytes(idx) + 2 * _nbytes(out)
            self.bytes_small[self.phase] += _small(idx) + 2 * _small(out)
        else:
            self.bytes[self.phase] += _nbytes((args, kwargs)) + _nbytes(out)
            self.bytes_small[self.phase] += _small((args, kwargs)) + _small(out)
        self.n_ops[self.phase] += 1
        return out

    def table(self) -> list[dict]:
        phases = sorted(set(self.flops) | set(self.bytes))
        return [{"phase": p, "flops": self.flops[p], "flops_tc": self.flops_tc[p],
                 "flops_simt": self.flops_simt[p], "bytes": self.bytes[p],
                 "bytes_out_mm": self.bytes_out_mm[p], "bytes_small": self.bytes_small[p],
                 "n_ops": self.n_ops[p]} for p in phases]


class PhaseSetter:
    """Event-log stand-in that moves CountMode.phase instead of writing times.
    Pass it to marks.mark_llm / mark_diffusion_pipeline in a counting run."""

    def __init__(self, mode: CountMode):
        self.mode = mode
        self.calls = defaultdict(int)  # completed calls per phase

    def mark(self, phase: str, edge: str, step: int = 0, force: bool = False) -> None:
        if edge == "start":
            self.mode.phase = phase
        else:
            self.calls[phase] += 1
            self.mode.phase = "between"

    @contextmanager
    def span(self, phase: str, step: int = 0, force: bool = False):
        self.mark(phase, "start", step)
        try:
            yield
        finally:
            self.mark(phase, "end", step)
