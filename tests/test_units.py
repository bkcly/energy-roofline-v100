"""Unit tests with known answers: roofline math, fit, lock, labeling, counting."""

import time

import numpy as np
import pandas as pd
import pytest
import torch

from eroof import counting, label, roofline
from eroof.marks import EventLog, mark_llm

M = {"P_static": 50.0, "e_tc": 1.5e-12, "e_simt": 0.0, "e_byte": 150e-12, "F_ceil": 100e12,
     "B_ceil": 800e9, "t_op": 5e-6, "power_limit": 300.0, "k_flop": 1e-10, "p_idle": 30.0}


def test_worked_example_from_guide():
    p = roofline.predict(M, flops=3e9, nbytes=3e9)
    assert p["T_s"] == pytest.approx(3.75e-3)
    assert p["P_w"] == pytest.approx(171.2, abs=0.1)
    assert p["E_j"] == pytest.approx(0.642, abs=0.001)
    assert p["bound"] == "memory"


def test_launch_variant_and_cap():
    p = roofline.predict(M, flops=3e9, nbytes=3e9, n_ops=2000, variant="roofline_launch")
    assert p["T_s"] == pytest.approx(0.01)  # 2000 ops x 5 us beats 3.75 ms
    hot = roofline.predict({**M, "e_tc": 1e-9}, flops=1e15, nbytes=1e9)
    assert hot["P_w"] == 300.0


def test_fit_recovers_parameters():
    rng = np.random.default_rng(0)
    rows = []
    for k in range(30):
        kind = ["gemm", "stream", "fma"][k % 3]
        F = rng.uniform(0, 100e12) if kind == "gemm" else 0.0
        S = rng.uniform(0, 14e12) if kind == "fma" else 0.0
        B = rng.uniform(0, 800e9)
        P = 50 + 1.5e-12 * F + 4e-12 * S + 150e-12 * B + rng.normal(0, 0.5)
        rows.append({"kind": kind, "F_tc_rate": F, "F_simt_rate": S, "B_rate": B, "power_w": P,
                     "elapsed_s": 8.0, "flops_tc": F * 8 + 1, "n_ops": 1})
    rows.append({"kind": "launch", "F_tc_rate": 0, "F_simt_rate": 0, "B_rate": 0, "power_w": 60,
                 "elapsed_s": 1.0, "flops_tc": 0, "n_ops": 100000})
    fit = roofline.fit(pd.DataFrame(rows), p_idle=30, power_limit=300)
    assert fit["P_static"] == pytest.approx(50, abs=1)
    assert fit["e_tc"] == pytest.approx(1.5e-12, rel=0.05)
    assert fit["e_byte"] == pytest.approx(150e-12, rel=0.05)
    assert fit["t_op"] == pytest.approx(1e-5)
    assert fit["r2"] > 0.99


def test_lock_detects_edits(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("a,b\n1,2\n")
    path = tmp_path / "lock.json"
    roofline.write_lock(path, {"fit": M}, [f])
    assert roofline.read_lock(path)["content"]["fit"]["P_static"] == 50.0
    path.write_text(path.read_text().replace('"P_static": 50.0', '"P_static": 51.0'))
    with pytest.raises(ValueError):
        roofline.read_lock(path)


def synthetic_session(tmp_path, lag=0.02):
    """Phase A at 100 W on [1, 2), phase B at 200 W on [2, 2.5), 50 W otherwise;
    the sensor reports `lag` seconds late and holds values for 20 ms."""
    t = np.arange(0, 4, 0.01)

    def true_p(x):
        return np.where((x >= 1) & (x < 2), 100.0, np.where((x >= 2) & (x < 2.5), 200.0, 50.0))

    held = np.floor((t - lag) / 0.02) * 0.02
    trace = pd.DataFrame({"t": t, "power_w": true_p(held), "power_inst_w": np.nan, "energy_mj": -1,
                          "util_gpu_pct": 50, "temperature_c": 40})
    ev = pd.DataFrame([
        {"t": 0.5, "phase": "run", "edge": "start", "step": 0, "run_id": "r1", "energy_mj": 0},
        {"t": 1.0, "phase": "A", "edge": "start", "step": 0, "run_id": "r1", "energy_mj": 0},
        {"t": 2.0, "phase": "A", "edge": "end", "step": 0, "run_id": "r1", "energy_mj": 0},
        {"t": 2.0, "phase": "B", "edge": "start", "step": 0, "run_id": "r1", "energy_mj": 0},
        {"t": 2.5, "phase": "B", "edge": "end", "step": 0, "run_id": "r1", "energy_mj": 0},
        {"t": 3.0, "phase": "run", "edge": "end", "step": 0, "run_id": "r1", "energy_mj": 0},
    ])
    return {"dir": tmp_path, "trace": trace, "events": ev, "meta": {}, "runs": pd.DataFrame(), "blocks": pd.DataFrame()}


def test_phase_energy_with_lag(tmp_path):
    s = synthetic_session(tmp_path)
    tab = label.phase_table(s, lag=0.02, col="power_w").set_index("phase")
    assert tab.loc["A", "energy_j"] == pytest.approx(100, rel=0.03)
    assert tab.loc["B", "energy_j"] == pytest.approx(100, rel=0.03)
    lab = label.label_samples(s["trace"], s["events"], lag=0.02)
    assert (lab[(lab.t > 1.2) & (lab.t < 1.9)]["phase"] == "A").all()


def test_count_mm_and_views():
    a, b = torch.randn(64, 32), torch.randn(32, 16)
    m = counting.CountMode()
    m.phase = "x"
    with m:
        a @ b
        a.view(32, 64).t()
    assert m.flops["x"] == 2 * 64 * 32 * 16
    assert m.bytes["x"] == (64 * 32 + 32 * 16 + 64 * 16) * 4
    assert m.n_ops["x"] == 1


def test_llm_marks_and_counts(tiny_llm):
    tok, model = tiny_llm
    enc = tok(["hello there", "a longer prompt here"], return_tensors="pt", padding=True)
    log = EventLog(clock=time.perf_counter)
    hh = mark_llm(log, model)
    model.generate(**enc, max_new_tokens=5, min_new_tokens=5, do_sample=False, pad_token_id=tok.pad_token_id)
    hh.remove()
    ev = log.frame()
    assert (ev[(ev.phase == "prefill") & (ev.edge == "start")].shape[0]) == 1
    assert (ev[(ev.phase == "decode") & (ev.edge == "start")].shape[0]) == 4

    mode = counting.CountMode()
    ps = counting.PhaseSetter(mode)
    hh = mark_llm(ps, model)
    with torch.no_grad(), mode:
        model.generate(**enc, max_new_tokens=5, min_new_tokens=5, do_sample=False, pad_token_id=tok.pad_token_id)
    hh.remove()
    assert ps.calls["prefill"] == 1 and ps.calls["decode"] == 4
    assert mode.flops["prefill"] > 0 and mode.flops["decode"] > 0
    assert mode.bytes["decode"] > 0


def test_pixart_loads_half_precision_text_encoder_only(tiny_pixart, tmp_path):
    """Same file layout as the download: no full-precision text-encoder weights."""
    from eroof.models import load_diffusion

    d = tmp_path / "pixart"
    tiny_pixart.save_pretrained(d)
    te_dir = d / "text_encoder"
    for f in list(te_dir.glob("*.safetensors")) + list(te_dir.glob("*.index.json")):
        f.unlink()
    tiny_pixart.text_encoder.save_pretrained(te_dir, variant="fp16", max_shard_size="100KB")
    assert list(te_dir.glob("model.fp16-*.safetensors")), sorted(p.name for p in te_dir.iterdir())
    assert (te_dir / "model.safetensors.index.fp16.json").exists()
    pipe = load_diffusion("pixart", source=str(d))
    assert type(pipe).__name__ == "PixArtAlphaPipeline"


def test_gpu_node_never_falls_back_to_fake_sensor(monkeypatch):
    """With CUDA present and NVML unusable, the monitor must raise, not fake the power."""
    from eroof import monitor

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(monitor, "cuda_uuid", lambda: "GPU-00000000-0000-0000-0000-000000000000")
    with pytest.raises(Exception):
        monitor.default_backend()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert isinstance(monitor.default_backend(), monitor.FakeBackend)


def test_llm_loader_is_plain_greedy_with_exact_length(tiny_llm, tmp_path):
    """Saved with Qwen's sampling defaults; the loader must replace them, and generate()
    must give exactly L new tokens equal to a hand-written greedy loop."""
    from transformers import GenerationConfig

    from eroof.models import load_llm

    tok, model = tiny_llm
    saved = model.generation_config
    try:
        model.generation_config = GenerationConfig(do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                                                   repetition_penalty=1.1, eos_token_id=[151645, 151643])
        model.save_pretrained(tmp_path / "llm")
        tok.save_pretrained(tmp_path / "llm")
    finally:
        model.generation_config = saved
    tok2, m = load_llm(source=str(tmp_path / "llm"))
    gc = m.generation_config
    assert gc.do_sample is False and gc.repetition_penalty in (None, 1.0) and gc.top_k in (None, 0, 50)
    L = 6
    enc = tok2(["hello there", "a longer prompt here"], return_tensors="pt", padding=True)
    with torch.no_grad():
        out = m.generate(**enc, max_new_tokens=L, min_new_tokens=L)
    assert out.shape[1] == enc.input_ids.shape[1] + L
    one = tok2(["hello there"], return_tensors="pt")
    with torch.no_grad():
        got = m.generate(**one, max_new_tokens=L, min_new_tokens=L)[0, one.input_ids.shape[1]:]
        ids = one.input_ids
        for _ in range(L):
            ids = torch.cat([ids, m(ids).logits[:, -1].argmax(-1, keepdim=True)], 1)
    assert got.tolist() == ids[0, one.input_ids.shape[1]:].tolist()


def test_sd_loads_fp16_files_from_folder(tiny_sd, tmp_path):
    from eroof.models import load_diffusion

    tiny_sd.save_pretrained(tmp_path / "sd", variant="fp16")
    assert list((tmp_path / "sd" / "unet").glob("*.fp16.safetensors"))
    pipe = load_diffusion("sd15", source=str(tmp_path / "sd"))
    assert type(pipe).__name__ == "StableDiffusionPipeline"


def test_session_survives_checkpoints_and_out_of_memory(tmp_path):
    """The old checkpoint read the sample list while the monitor thread appended to it
    and crashed at run 10. Twelve quick runs must pass, the parts must be joined into
    trace.parquet, checkpoint windows must be left out of the gap check, an
    out-of-memory run must be recorded and skipped, and any other error must stop."""
    from eroof import label
    from eroof.monitor import FakeBackend
    from eroof.session import Session

    def oom():
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    with Session(tmp_path / "s", interval_ms=2, backend=FakeBackend()) as s:
        for i in range(12):
            s.run(f"r{i}", {"i": i}, lambda: {"n": 1}, gap_s=0.01)
        row = s.run("big", {"i": 99}, oom, gap_s=0)
        assert row["status"] == "oom"
        with pytest.raises(ValueError):
            s.run("bug", {"i": 100}, lambda: (_ for _ in ()).throw(ValueError("a real bug")), gap_s=0)
    d = tmp_path / "s"
    assert (d / "trace.parquet").exists() and not list(d.glob("trace_part*.parquet"))
    tr = pd.read_parquet(d / "trace.parquet")
    assert tr["t"].is_monotonic_increasing and len(tr) > 100
    runs = pd.read_csv(d / "runs.csv")
    assert len(runs) == 13 and (runs["status"] == "ok").sum() == 12  # the "bug" run stopped the job
    ev = pd.read_parquet(d / "events.parquet")
    assert ((ev["run_id"] == "bug") & (ev["edge"] == "end")).any()  # its end mark was still written
    gaps = __import__("json").loads((d / "monitor_gaps.json").read_text())
    assert gaps["excluded_windows"] >= 1
    s2 = label.load(d)
    assert len(s2["runs"]) == 12 and len(s2["runs_all"]) == 13


def test_offline_lookup_uses_the_download_patterns(monkeypatch):
    """On Almesbar the offline lookup failed: the library compared the partial download
    with the repository's full file list. It must pass the download's own patterns."""
    import huggingface_hub

    from eroof.download import MODELS
    from eroof.models import local_snapshot

    seen = {}

    def fake(repo, **kw):
        seen.update(repo=repo, **kw)
        return "/cache/snapshots/abc"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    for repo in MODELS:
        local_snapshot(repo)
        assert seen["local_files_only"] is True and seen["allow_patterns"] == MODELS[repo]


def test_energy_above_idle(tmp_path):
    """Rest at 30 W, work at 130 W for 1 s, then a gap at 40 W: total 130 J, 100 J above idle."""
    t = np.arange(0, 12, 0.01)
    p = np.select([(t >= 7) & (t < 8), (t >= 9) & (t < 11)], [130.0, 40.0], default=30.0)
    trace = pd.DataFrame({"t": t, "power_w": p, "power_inst_w": np.nan, "energy_mj": -1})
    ev = pd.DataFrame([
        {"t": 0.0, "phase": "idle_start", "edge": "start", "step": 0, "run_id": "", "energy_mj": -1},
        {"t": 6.0, "phase": "idle_start", "edge": "end", "step": 0, "run_id": "", "energy_mj": -1},
        {"t": 7.0, "phase": "A", "edge": "start", "step": 0, "run_id": "r1", "energy_mj": -1},
        {"t": 8.0, "phase": "A", "edge": "end", "step": 0, "run_id": "r1", "energy_mj": -1},
        {"t": 9.0, "phase": "gap", "edge": "start", "step": 0, "run_id": "", "energy_mj": -1},
        {"t": 11.0, "phase": "gap", "edge": "end", "step": 0, "run_id": "", "energy_mj": -1},
    ])
    s = {"dir": tmp_path, "trace": trace, "events": ev, "meta": {}, "runs": pd.DataFrame(), "blocks": pd.DataFrame()}
    assert label.idle_power(s, col="power_w") == {"idle_w": 30.0, "hot_idle_w": 40.0}
    a = label.phase_table(s, lag=0.0, col="power_w").set_index("phase").loc["A"]
    assert a["energy_j"] == pytest.approx(130, rel=0.02)
    assert a["energy_above_idle_j"] == pytest.approx(100, rel=0.03)


def test_nan_images_stop_the_run_before_measuring(tiny_sd):
    """Half precision can overflow into NaN; the counting run (the probe's only GPU run of
    PixArt-alpha before the lock) and the warm request of every diffusion job must stop."""
    from eroof import models, run_count

    pipe = models.prepare_pipe(tiny_sd)
    df = run_count.main(["--model", "sd15", "--name", "finite_ok", "--quick"], loaded=pipe)
    assert len(df) and (df["flop_formula_errors"] == 0).all()

    h = pipe.vae.decoder.register_forward_hook(lambda m, i, o: o * float("nan"))
    try:
        with pytest.raises(RuntimeError, match="non-finite image values"):
            run_count.main(["--model", "sd15", "--name", "finite_bad", "--quick"], loaded=pipe)
    finally:
        h.remove()


def test_llm_texts_only_saves_answers_and_measures_nothing(er_env, tiny_llm):
    """--texts-only: one file per setting with every prompt and answer; no power session."""
    import json

    from eroof import run_llm
    from eroof.paths import runs_dir

    run_llm.main(["--name", "texts", "--quick", "--texts-only"], tok_model=tiny_llm)
    d = runs_dir() / "texts"
    assert not (d / "trace.parquet").exists() and not (d / "events.parquet").exists()
    for b in (1, 2):
        rows = [json.loads(l) for l in (d / "texts" / f"b{b}_L5.jsonl").read_text().splitlines()]
        assert [r["index"] for r in rows] == list(range(b))
        assert all(r["batch"] == b and r["out_len"] == 5 and r["new_tokens"] == 5 for r in rows)
    about = json.loads((d / "texts" / "about.json").read_text())
    assert about["source"].startswith("texts-only") and "git_commit" in about
    with pytest.raises(FileExistsError):
        run_llm.main(["--name", "texts", "--quick", "--texts-only"], tok_model=tiny_llm)


def test_fit_with_power_cap_recovers_parameters():
    """GEMM blocks held at the power limit (as on the V100) must not bend the fit (D26)."""
    rows = []
    for F in (12e12, 23e12, 37e12, 47e12, 61e12, 79e12, 92e12):          # tensor-core blocks
        rows.append({"kind": "gemm", "F_tc_rate": F, "F_simt_rate": 0.0, "B_rate": 7.5e11 * 12e12 / F})
    for S in (0.2e12, 0.8e12, 1.6e12, 3.2e12, 6.5e12, 12.9e12):          # CUDA-core blocks
        rows.append({"kind": "fma", "F_tc_rate": 0.0, "F_simt_rate": S, "B_rate": 8.1e11})
    for B in (7.8e11, 8.0e11, 8.2e11):
        rows.append({"kind": "stream", "F_tc_rate": 0.0, "F_simt_rate": 0.0, "B_rate": B})
    df = pd.DataFrame(rows)
    lin = 40 + 9e-12 * df["F_tc_rate"] + 7e-12 * df["F_simt_rate"] + 110e-12 * df["B_rate"]
    df["power_w"] = np.minimum(lin, 250.0)
    df["elapsed_s"], df["flops_tc"], df["n_ops"] = 8.0, df["F_tc_rate"] * 8 + 1, 1
    fit = roofline.fit(df, p_idle=30, power_limit=250)
    assert fit["P_static"] == pytest.approx(40, abs=1)
    assert fit["e_tc"] == pytest.approx(9e-12, rel=0.05)
    assert fit["e_simt"] == pytest.approx(7e-12, rel=0.05)
    assert fit["e_byte"] == pytest.approx(110e-12, rel=0.05)
    assert fit["r2"] > 0.999 and fit["uncapped_nnls"]["r2"] < fit["r2"]
    assert np.allclose(roofline.block_power(fit, df), df["power_w"], atol=1.0)


def test_count_splits_flops_by_number_type():
    """FP16 matrix work goes to tensor cores, FP32 to CUDA cores (D27); written and small bytes."""
    a16, b16 = torch.randn(64, 32).half(), torch.randn(32, 16).half()
    a32, b32 = torch.randn(64, 32), torch.randn(32, 16)
    m = counting.CountMode()
    m.phase = "x"
    with m:
        a16 @ b16
        a32 @ b32
        a32 + 1.0  # elementwise: bytes only
    one = 2 * 64 * 32 * 16
    assert m.flops_tc["x"] == one and m.flops_simt["x"] == one and m.flops["x"] == 2 * one
    assert m.bytes_out_mm["x"] == 64 * 16 * 2 + 64 * 16 * 4  # outputs of the two matrix multiplies
    assert m.bytes_small["x"] == m.bytes["x"]  # every tensor here is far below 6 MiB
    big = torch.zeros(2 * 1024 * 1024)  # 8 MiB in FP32: above the L2 size
    m2 = counting.CountMode()
    m2.phase = "y"
    with m2:
        big.mul(2.0)
    assert m2.bytes["y"] == 2 * big.numel() * 4 and m2.bytes_small["y"] == 0
    row = {r["phase"]: r for r in m.table()}["x"]
    assert {"flops_tc", "flops_simt", "bytes_out_mm", "bytes_small"} <= set(row)


def test_calibration_plan_d27():
    """The full plan has the D27 blocks, unique names, and FP32 GEMMs booked as CUDA-core FLOPs."""
    from eroof import microbench as mb

    plan = mb.calibration_plan(quick=False)
    names = [mb.block_name(s) for s in plan]
    assert len(names) == len(set(names)) == 37
    for n in ("gemm_K8", "gemm_K12", "gemm_K16", "gemm_K8192", "gemm_M8_K8192", "gemm_M64_K8192",
              "gemm32_M240_K10240", "gemm32_M3840_K10240", "stream_fill", "stream_sum", "fma_K256", "launch"):
        assert n in names, n
    assert not any(s["kind"] == "gemm" and s["M"] in (128, 256) and s["M"] != s["N"] for s in plan)
    log = EventLog(clock=time.perf_counter, sync=lambda: None)
    log.run_id = "t"
    r32 = mb.gemm_block(log, 16, 24, 40, 0.02, dtype="float32")
    assert r32["flops_tc"] == 0 and r32["flops_simt"] == 2 * 16 * 24 * 40 * r32["iters"]
    assert r32["bytes"] == 4 * (16 * 40 + 40 * 24 + 16 * 24) * r32["iters"]
    assert r32["bytes_out_mm"] == 4 * 16 * 24 * r32["iters"] and r32["block_id"] == "gemm32_M16_K40"
    r16 = mb.gemm_block(log, 16, 24, 40, 0.02)  # FP16 on the GPU; FP32 on the Mac, booked by declared type
    assert r16["flops_simt"] == 0 and r16["flops_tc"] == 2 * 16 * 24 * 40 * r16["iters"]
    assert r16["block_id"] == "gemm_M16_K40" and r16["dtype"] == "float16"
    for kind, nb in (("fill", 1), ("sum", 1)):
        r = mb.stream_block(log, kind, 1 << 16, 0.02)
        assert r["bytes"] == nb * (1 << 16) * r["iters"] and r["bytes_out_mm"] == 0
    with pytest.raises(ValueError):
        mb.gemm_block(log, 4, 4, 4, 0.01, dtype="int8")


def test_kernel_check_without_gpu_writes_a_record(er_env):
    from eroof import kernel_check, microbench as mb
    from eroof.paths import runs_dir

    res = kernel_check.main(["--name", "k", "--quick"])
    n_gemm = sum(s["kind"] == "gemm" for s in mb.calibration_plan(quick=True))
    assert len(res["shapes"]) == n_gemm and all(r["status"] == "skipped: no GPU" for r in res["shapes"])
    assert (runs_dir() / "k" / "kernels.json").exists() and "git_commit" in res


def test_gap_rule_sets_aside_scored_runs_only():
    """D27 item 17: a gap over 100 ms sets aside a marked run or a loop, never an unmarked run."""
    th = {"max_gap_ms": 100, "max_frac_gaps_over_2x": 0.01}
    t = np.arange(0, 3.0, 0.01)
    t = t[(t < 0.50) | (t > 0.65)]          # 150 ms without readings inside run A
    t = t[(t < 1.50) | (t > 1.62)]          # 120 ms inside the unmarked run B
    t = t[(t < 2.50) | (t > 2.62)]          # 120 ms inside loop C
    s = {"trace": pd.DataFrame({"t": t}), "meta": {"sampling_interval_ms": 10},
         "runs": pd.DataFrame({"run_id": ["A", "B", "C", "D"], "t_start": [0.1, 1.1, 2.1, 2.7],
                               "t_end": [0.9, 1.9, 2.9, 2.95], "marks": [True, False, False, True],
                               "kind": ["request", "request", "loop", "request"]})}
    g = label.run_gaps(s, th).set_index("run_id")
    assert g.loc["A", "set_aside"] and g.loc["C", "set_aside"]
    assert not g.loc["B", "set_aside"] and not g.loc["B", "scored"] and g.loc["B", "max_gap_ms"] > 100
    assert not g.loc["D", "set_aside"] and g.loc["D", "max_gap_ms"] < 15


def test_cap_rule_shift_and_cuda_core_time():
    """D27 items 6, 9, 12 and 15 with known answers."""
    b = pd.DataFrame({"kind": ["gemm"] * 4, "block_id": ["g1", "g2", "g3", "g4"], "dtype": ["float16"] * 4,
                      "power_w": [240.0, 246.0, 248.0, 200.0], "cap_share": [0.9, 0.8, 0.6, 0.2]})
    c = roofline.cap_level(b, 250.0)
    assert c["P_cap"] == 246.0 and c["n_capped"] == 3 and c["flagged"] == ["g4"]
    m = {**M, "e_simt": 5e-12, "F_simt_ceil": 10e12, "power_limit": 246.0, "power_limit_official": 250.0,
         "anchor_gemm_w": 247.0, "anchor_stream_w": 122.0}
    p = roofline.predict2(m, flops_tc=100e9, flops_simt=10e9, nbytes=1e6)
    assert np.isclose(p["T_s"], 100e9 / 100e12 + 10e9 / 10e12)  # tensor-core and CUDA-core time add up
    with pytest.raises(ValueError):
        roofline.predict2({**m, "F_simt_ceil": 0.0}, 1e9, 1e9, 1e6)
    sh = roofline.anchor_shift(m, anchor_gemm_job=244.0, anchor_stream_job=126.0)
    assert sh["power_limit"] == 243.0 and sh["P_static"] == M["P_static"] + 4.0
    bl = roofline.baselines(m, flops=1e12, t_meas=2.0, util_frac=None)
    assert bl["tdp"] == 500.0 and bl["cap_T"] == 492.0 and bl["flop"] == M["k_flop"] * 1e12


def test_secondary_form_without_written_bytes_gives_zero_price():
    """A calibration without bytes_out_mm (from before D27) must not leave e_out at a start value."""
    rows = []
    for F, S, B in [(0, 0, 8e11), (0, 1e12, 8e11), (0, 1e13, 4e11), (1e13, 0, 7e11), (0, 0, 2e11), (0, 5e12, 8e11)]:
        rows.append({"kind": "fma" if S else ("gemm" if F else "stream"), "block_id": f"b{F}{S}{B}",
                     "F_tc_rate": F, "F_simt_rate": S, "B_rate": B, "flops_tc": F, "elapsed_s": 1.0,
                     "power_w": 40 + 9e-12 * F + 7e-12 * S + 1e-10 * B})
    f = roofline.fit(pd.DataFrame(rows), p_idle=30, power_limit=250, form="secondary")
    assert f["e_out"] == 0.0 and f["uncapped_nnls"]["e_out"] == 0.0 and abs(f["P_static"] - 40) < 1


def test_fma_split_separates_loop_flops_from_fp32_gemm_flops():
    """D28: an FP32 GEMM FLOP and an fma-ladder FLOP have different prices; one shared price
    bends P_static and e_byte, the split recovers all of them."""
    rows = []
    def add(kind, dtype, F, S, B):
        p = 45 + 9e-12 * F + (13e-12 if kind == "gemm" else 7e-12) * S + 100e-12 * B
        rows.append({"kind": kind, "dtype": dtype, "block_id": f"{kind}{dtype}{F}{S}{B}", "F_tc_rate": F,
                     "F_simt_rate": S, "B_rate": B, "power_w": min(p, 250.0), "elapsed_s": 8.0,
                     "flops_tc": F * 8 + 1, "n_ops": 1})
    for F, B in ((6e12, 7.6e11), (12e12, 7.5e11), (24e12, 7.3e11), (47e12, 3.8e11), (90e12, 3e10)):
        add("gemm", "float16", F, 0.0, B)
    for S, B in ((12.9e12, 1.2e11), (13.6e12, 4e10), (14e12, 1.7e10)):
        add("gemm", "float32", 0.0, S, B)
    for S, B in ((0.2e12, 8.1e11), (1.6e12, 8.1e11), (6.5e12, 8.1e11), (13e12, 8.1e11), (14e12, 4.4e11), (14e12, 2.2e11)):
        add("fma", None, 0.0, S, B)
    for B in (7.8e11, 8.4e11, 9e11):
        add("stream", None, 0.0, 0.0, B)
    df = pd.DataFrame(rows)
    f = roofline.fit(df, p_idle=30, power_limit=250, cap_rule="measured")
    assert f["fma_split"] and f["P_static"] == pytest.approx(45, abs=1)
    assert f["e_simt"] == pytest.approx(13e-12, rel=0.03) and f["e_fma"] == pytest.approx(7e-12, rel=0.03)
    assert f["e_byte"] == pytest.approx(100e-12, rel=0.03)
    assert np.allclose(roofline.block_power(f, df), df["power_w"], atol=1.0)
    reg = roofline.fit(df, p_idle=30, power_limit=250, cap_rule="measured", split_fma=False)
    assert not reg["fma_split"] and "e_fma" not in reg and reg["rmse_w"] > 5 * f["rmse_w"]
    # predictions never use e_fma: model phases have no fma-ladder FLOPs
    p = roofline.predict2(f, 1e12, 1e11, 1e9)
    assert p["P_w"] == pytest.approx(roofline.predict2({**f, "e_fma": 1.0}, 1e12, 1e11, 1e9)["P_w"])


def test_kernel_kinds_and_phase_split(tmp_path):
    """A9: matrix tasks are told apart from the rest, and phase time splits into matrix,
    other and idle."""
    import gzip
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent.parent / "analysis"))
    import a9_kernels as a9

    assert a9.kind("volta_fp16_s884gemm_fp16_256x128_ldg8_relu_f2f_tn") == "matrix"
    assert a9.kind("fmha_cutlassF_f16_aligned_32x128_rf_sm70") == "matrix"
    assert a9.kind("void cutlass::Kernel2<cutlass_70_tensorop_f16_s884gemm>") == "matrix"
    assert a9.kind("volta_sgemm_128x128_tn") == "matrix"
    assert a9.kind("void cublasLt::splitKreduce_kernel<32, 16>") == "other"
    assert a9.kind("void at::native::vectorized_elementwise_kernel<4>") == "other"
    ev = [{"cat": "gpu_user_annotation", "name": "phase:denoise:0", "ts": 0, "dur": 100},
          {"cat": "kernel", "name": "volta_sgemm_128x128_tn", "ts": 0, "dur": 60},
          {"cat": "kernel", "name": "elementwise_kernel", "ts": 70, "dur": 20},
          {"cat": "kernel", "name": "elementwise_kernel", "ts": 150, "dur": 20}]  # outside the phase
    p = tmp_path / "batch1_steps4_res512.json.gz"
    with gzip.open(p, "wt") as f:
        json.dump({"traceEvents": ev}, f)
    df = a9.phase_calls(p)
    r = df.iloc[0]
    assert (r["phase"], r["T_ms"], r["matrix_ms"], r["other_ms"], r["idle_ms"]) == ("denoise", 0.1, 0.06, 0.02, 0.02)


def test_loop_phases_use_their_own_job():
    """A short phase takes energy, time and utilization from the loop of the same job, never from another job's loop."""
    import sys
    from pathlib import Path

    import pandas as pd

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
    from a4_tables import measured

    ph = pd.DataFrame([{"model": "qwen", "batch": 1, "out_len": 128.0, "phase": "prefill", "session": s, "gpu_uuid": s,
                        "kind": "request", "marks": True, "run_id": f"{s}_{i}", "energy_per_call_j": 1.0,
                        "energy_above_idle_per_call_j": 0.5, "time_per_call_s": 0.03, "idle_w": 40.0, "util": 0.0,
                        "min_call_s": 0.03} for s in ("a", "b") for i in range(3)])
    runs = pd.DataFrame([{"model": "qwen", "batch": 1, "phase": "prefill", "session": s, "kind": "loop",
                          "energy_per_call_j": e, "energy_above_idle_per_call_j": e / 2, "time_per_call_s": e / 100,
                          "util": u} for s, e, u in (("a", 2.0, 0.9), ("b", 3.0, 0.8))])
    m = measured(ph, runs, {"min_samples_natural": 25}, 0.01).set_index("session")
    assert list(m["source"]) == ["loop", "loop"]
    assert m.loc["a", "E_meas_j"] == 2.0 and m.loc["b", "E_meas_j"] == 3.0
    assert m.loc["a", "util"] == 0.9 and m.loc["b", "util"] == 0.8
