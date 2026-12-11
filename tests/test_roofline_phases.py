"""Paper Fig. 3: phases placed on the measured roofs, joined along batch size."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

FIT = {"F_ceil": 90e12, "F_simt_ceil": 14e12, "B_ceil": 900e9, "P_static": 70.0, "e_tc": 1e-11,
       "e_byte": 7.5e-11, "power_limit": 246.0}


def test_power_roof_known_values():
    from eroof.figures import power_roof

    # memory side: rate = B x, bytes/s = B, so P = 70 + 1e-11 * 900e9 * x + 7.5e-11 * 900e9 = 137.5 + 9 x
    assert np.isclose(power_roof(np.array([1.0]), FIT)[0], 146.5)
    assert np.isclose(power_roof(np.array([10.0]), FIT)[0], 227.5)
    # past the cap and on the compute side it stays at the cap
    assert np.allclose(power_roof(np.array([20.0, 100.0, 1000.0]), FIT), 246.0)


def test_batch_chains_medians_and_filter():
    import a7_figures

    rows = []
    for session in ("s1", "s2"):
        for batch, t in ((1, 2.0), (4, 1.0)):
            rows.append({"model": "qwen", "phase": "decode", "batch": batch, "out_len": 512, "steps": np.nan,
                         "res": np.nan, "session": session, "flops": 4e9 * batch, "bytes": 2e9,
                         "T_meas_s": t if session == "s1" else 3 * t, "E_meas_j": 100.0 * t})
        rows.append({"model": "qwen", "phase": "decode", "batch": 1, "out_len": 128, "steps": np.nan,
                     "res": np.nan, "session": session, "flops": 1.0, "bytes": 1.0, "T_meas_s": 1.0,
                     "E_meas_j": 1.0})  # other setting: left out
    ch = a7_figures.batch_chains(pd.DataFrame(rows))
    assert list(ch["batch"]) == [1, 4] and list(ch["n"]) == [2, 2]
    b1 = ch.iloc[0]
    assert np.isclose(b1["ai"], 2.0)
    assert np.isclose(b1["F"], np.median([4e9 / 2.0, 4e9 / 6.0]))
    assert np.isclose(b1["P"], np.median([100.0, 200.0 / 6.0]))


def test_batch_chains_empty_and_figure(tmp_path):
    import a7_figures
    from eroof import figures

    empty = a7_figures.batch_chains(pd.DataFrame(columns=["model", "phase", "batch", "out_len", "steps", "res",
                                                          "flops", "bytes", "T_meas_s", "E_meas_j"]))
    assert empty.empty and {"ai", "F", "P"} <= set(empty.columns)
    figures.roofline_phases(empty, None, FIT, tmp_path)  # roofs only
    ch = pd.DataFrame({"model": ["qwen"] * 2 + ["sd15"] * 2, "phase": ["decode"] * 2 + ["denoise"] * 2,
                       "batch": [1, 4, 1, 4], "ai": [1.0, 4.0, 200.0, 250.0], "F": [1e11, 4e11, 3e13, 4e13],
                       "P": [65.0, 75.0, 210.0, 230.0]})
    blocks = pd.DataFrame({"kind": ["gemm", "stream"], "intensity": [100.0, 0.0], "F_tc_rate": [5e13, 0.0],
                           "F_simt_rate": [0.0, 0.0], "power_w": [240.0, 125.0]})
    pdf = figures.roofline_phases(ch, blocks, FIT, tmp_path, name="fig_rp", read_band=(780e9, 840e9))
    assert pdf.exists() and (tmp_path / "fig_rp.png").exists()


def test_read_bandwidth_range_leaves_out_fill():
    import a7_figures

    b = pd.DataFrame({"kind": ["stream"] * 5 + ["gemm"], "stream_kind": ["fill", "sum", "sum", "copy", "add", None],
                      "B_rate": [896e9, 838e9, 830e9, 781e9, 817e9, 999e9]})
    assert a7_figures.read_bandwidth_range(b) == (781e9, 838e9)
    assert a7_figures.read_bandwidth_range(b[b["stream_kind"] == "fill"]) is None
