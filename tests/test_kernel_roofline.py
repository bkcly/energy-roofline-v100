"""Supporting material S6: kernel-level roofline from profiler traces."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))


def test_flops_bytes_known_values():
    from a10_kernel_roofline import flops_bytes

    h = ["c10::Half", "c10::Half", "c10::Half"]
    assert flops_bytes("aten::mm", [[4, 8], [8, 16]], h, ["", ""]) == (1024.0, 2 * (32 + 128 + 64))
    assert flops_bytes("aten::addmm", [[16], [4, 8], [8, 16]], h, ["", "", ""]) == (1024.0, 2 * (16 + 32 + 128 + 64))
    f, b = flops_bytes("aten::bmm", [[3, 4, 8], [3, 8, 16]], h, ["", ""])
    assert f == 3 * 1024.0 and b == 2 * 3 * (32 + 128 + 64)
    q, kv = [1, 128, 8, 64], [1, 256, 8, 64]
    f, b = flops_bytes("aten::_efficient_attention_forward", [q, kv, kv], h, [""] * 3)
    assert f == 4.0 * 8 * 128 * 256 * 64
    assert b == 2 * (128 * 8 * 64 + 2 * 256 * 8 * 64 + 128 * 8 * 64)
    conc = ["", "", "[1, 1]", "[1, 1]", "[1, 1]", "1"]
    f, b = flops_bytes("aten::cudnn_convolution", [[1, 4, 8, 8], [16, 4, 3, 3]], h, conc)
    assert f == 2.0 * 1024 * 4 * 9 and b == 2 * (256 + 576 + 1024)
    # stride 2 halves each output side
    f2, _ = flops_bytes("aten::cudnn_convolution", [[1, 4, 8, 8], [16, 4, 3, 3]], h,
                        ["", "", "[1, 1]", "[2, 2]", "[1, 1]", "1"])
    assert f2 == f / 4
    assert flops_bytes("aten::add", [[4], [4]], h, ["", ""]) == (0.0, 0.0)


def test_parse_trace_links_kernels_to_ops_and_phases(tmp_path):
    from a10_kernel_roofline import op_class, parse_trace

    ev = [
        {"cat": "user_annotation", "name": "phase:decode:0", "ts": 100.0, "dur": 100.0},
        {"cat": "user_annotation", "name": "phase:prefill:0", "ts": 0.0, "dur": 50.0},
        {"cat": "cpu_op", "name": "aten::mm", "ts": 110.0, "dur": 5.0,
         "args": {"External id": 1, "Input Dims": [[4, 8], [8, 16]], "Input type": ["c10::Half"] * 2,
                  "Concrete Inputs": ["", ""]}},
        {"cat": "cpu_op", "name": "aten::mm", "ts": 130.0, "dur": 5.0,
         "args": {"External id": 2, "Input Dims": [[4, 8], [8, 16]], "Input type": ["c10::Half"] * 2,
                  "Concrete Inputs": ["", ""]}},
        {"cat": "cpu_op", "name": "aten::cat", "ts": 140.0, "dur": 5.0,
         "args": {"External id": 3, "Input Dims": [[]], "Input type": ["TensorList"], "Concrete Inputs": [""]}},
        {"cat": "cpu_op", "name": "aten::mm", "ts": 300.0, "dur": 5.0,  # outside every phase: dropped
         "args": {"External id": 4, "Input Dims": [[4, 8], [8, 16]], "Input type": ["c10::Half"] * 2,
                  "Concrete Inputs": ["", ""]}},
        {"cat": "kernel", "name": "gemm", "ts": 111.0, "dur": 2.0, "args": {"External id": 1}},
        {"cat": "kernel", "name": "gemm", "ts": 131.0, "dur": 4.0, "args": {"External id": 2}},
        {"cat": "kernel", "name": "cat", "ts": 141.0, "dur": 6.0, "args": {"External id": 3}},
        {"cat": "kernel", "name": "gemm", "ts": 301.0, "dur": 9.0, "args": {"External id": 4}},
    ]
    folder = tmp_path / "prof_qwen_1"
    folder.mkdir()
    p = folder / "batch64_out_len128.json.gz"
    with gzip.open(p, "wt") as fh:
        json.dump({"traceEvents": ev}, fh)
    df = parse_trace(p)
    mm = df[df["op"] == "aten::mm"].iloc[0]
    assert len(df[df["op"] == "aten::mm"]) == 1 and mm["phase"] == "decode" and mm["calls"] == 2
    assert np.isclose(mm["kernel_s"], 6e-6) and mm["flops"] == 2 * 1024.0
    cat = df[df["op"] == "aten::cat"].iloc[0]
    assert cat["flops"] == 0.0 and np.isclose(cat["kernel_s"], 6e-6)
    assert set(df["model"]) == {"qwen"} and set(df["batch"]) == {64}
    assert op_class("aten::cat") == "copy and concatenate" and op_class("aten::addmm") == "matrix multiply"
