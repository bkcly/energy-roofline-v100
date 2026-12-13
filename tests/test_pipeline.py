"""End to end on a Mac: every job type in quick mode with a fake power sensor,
then analysis steps A1 to A7. Checks that files appear and tables have the
expected rows; numbers from a fake sensor mean nothing."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eroof import marks, monitor, roofline
from eroof.paths import REPO

sys.path.insert(0, str(REPO / "analysis"))

IDLE = {"idle_start", "idle_end", "gap", "idle"}


@pytest.fixture
def fake_sensor(monkeypatch):
    """Fake GPU: 50 W idle, 120 W while any non-idle phase is open."""
    state = {"open": 0}
    orig = marks.EventLog.mark

    def mark(self, phase, edge, step=0, force=False):
        orig(self, phase, edge, step, force)
        if phase not in IDLE and (self.enabled or force):
            state["open"] += 1 if edge == "start" else -1

    monkeypatch.setattr(marks.EventLog, "mark", mark)
    rng = np.random.default_rng(0)
    monkeypatch.setattr(monitor, "default_backend",
                        lambda: monitor.FakeBackend(lambda t: 50 + 70 * (state["open"] > 0) + rng.normal(0, 0.3)))


def test_everything_quick(er_env, fake_sensor, tiny_llm, tiny_sd, tiny_pixart):
    from eroof import run_calibration, run_count, run_diffusion, run_llm
    from eroof.paths import analysis_dir, runs_dir

    run_calibration.main(["--name", "calib", "--quick"])
    run_llm.main(["--name", "llm", "--quick"], tok_model=tiny_llm)
    run_diffusion.main(["--model", "sd15", "--name", "sd", "--quick"], pipe=tiny_sd)
    run_count.main(["--model", "qwen", "--name", "cq", "--quick"], loaded=tiny_llm)
    run_count.main(["--model", "sd15", "--name", "cs", "--quick"], loaded=tiny_sd)
    run_count.main(["--model", "pixart", "--name", "cp", "--quick"], loaded=tiny_pixart)

    R = runs_dir()
    for name in ("calib", "llm", "sd"):
        for f in ("trace.parquet", "events.parquet", "meta.json", "monitor_gaps.json"):
            assert (R / name / f).exists(), (name, f)
    blocks = pd.read_csv(R / "calib" / "blocks.csv")
    assert {"gemm", "stream", "launch", "square", "drift"} <= set(blocks["kind"])
    assert {"gemm32_M16_K640", "gemm_M8_K512", "stream_fill", "stream_sum"} <= set(blocks["block_id"])
    rounds = blocks[blocks["kind"].isin(["gemm", "stream", "fma", "launch"])]
    assert (rounds.groupby("block_id")["rep"].apply(lambda r: sorted(r) == [0, 1])).all()  # two quick rounds
    runs = pd.read_csv(R / "llm" / "runs.csv")
    assert set(runs["kind"]) == {"request", "loop"} and (~runs["marks"]).any()
    sd_runs = pd.read_csv(R / "sd" / "runs.csv")
    sd_req = sd_runs[(sd_runs["kind"] == "request") & (sd_runs["status"] == "ok")]
    # every run's images and prompts are kept (D27), marked or not
    assert {d.name for d in (R / "sd" / "images").iterdir()} == set(sd_req["run_id"])
    assert all(len(list((R / "sd" / "images" / r).glob("*.png"))) == b
               and len(list((R / "sd" / "images" / r).glob("*.txt"))) == b
               for r, b in zip(sd_req["run_id"], sd_req["batch"]))
    # prompts and answers of every run, marked or not, one JSON line per prompt (quick: 5 tokens)
    import json
    llm_req = runs[(runs["kind"] == "request") & (runs["status"] == "ok")]
    assert {f.stem for f in (R / "llm" / "texts").glob("*.jsonl")} == set(llm_req["run_id"])
    for rid, b in zip(llm_req["run_id"], llm_req["batch"]):
        rows = [json.loads(l) for l in (R / "llm" / "texts" / f"{rid}.jsonl").read_text().splitlines()]
        assert len(rows) == b and all(r["new_tokens"] == 5 and r["prompt"] and r["run_id"] == rid for r in rows)
    cp = pd.read_csv(R / "cp" / "counts.csv")
    assert {"text_encoder", "denoise", "vae_decode"} <= set(cp["phase"])
    assert cp.loc[cp.phase == "denoise", "calls"].iloc[0] == 2

    import a1_sensor, a2_fit_lock, a3_predict, a4_tables, a5_score, a6_spectra, a7_figures

    a1_sensor.main(["--calib", str(R / "calib")])
    sensor = json.loads((analysis_dir() / "sensor.json").read_text())
    assert "power_w" in sensor
    a2_fit_lock.main(["--calib", str(R / "calib"), "--boot", "5"])  # no --lock: tests never write into lock/
    fit = json.loads((analysis_dir() / "roofline_fit.json").read_text())
    lock = er_env / "roofline_test.json"
    roofline.write_lock(lock, {"fit": fit, "rules": {}}, [analysis_dir() / "blocks_with_power.csv"])
    a3_predict.main(["--counts", str(R / "cq"), str(R / "cs"), "--lock", str(lock), "--tag", "seen"])
    pred = pd.read_csv(analysis_dir() / "predictions_seen.csv")
    assert {"prefill", "decode", "denoise"} <= set(pred["phase"])
    a4_tables.main(["--sessions", str(R / "llm"), str(R / "sd"), "--tag", "seen"])
    meas = pd.read_csv(analysis_dir() / "measured_seen.csv")
    assert {"prefill", "decode", "text_encoder", "denoise", "vae_decode"} <= set(meas["phase"])
    a5_score.main(["--tag", "seen", "--lock", str(lock)])
    scored = pd.read_csv(analysis_dir() / "scored_seen.csv")
    assert len(scored) > 0 and scored["roofline_E_j"].notna().all()
    a6_spectra.main(["--sessions", str(R / "sd")])
    a7_figures.main(["--llm", str(R / "llm"), "--llm-run", runs.loc[runs.kind == "request", "run_id"].iloc[0],
                     "--tags", "seen", "--no-copy"])
    assert (analysis_dir() / "figures" / "fig_timeline.pdf").exists()
    assert (analysis_dir() / "figures" / "fig_roofline_phases.pdf").exists()


def test_profile_traces(er_env, tiny_llm, tiny_sd, tiny_pixart):
    """D29: one profiled request per setting, every phase call a named range in the trace."""
    import gzip

    from eroof import run_profile
    from eroof.paths import runs_dir

    want = {"qwen": ["prefill", "decode"], "sd15": ["text_encoder", "denoise", "vae_decode"],
            "pixart": ["text_encoder", "denoise", "vae_decode"]}
    for model, loaded in (("qwen", tiny_llm), ("sd15", tiny_sd), ("pixart", tiny_pixart)):
        rows = run_profile.main(["--model", model, "--name", f"p_{model}", "--quick"], loaded=loaded)
        d = runs_dir() / f"p_{model}"
        assert (d / "meta.json").exists() and (d / "summary.json").exists()
        for r in rows:
            trace = json.load(gzip.open(d / f"{r['setting']}.json.gz"))
            names = {e.get("name") for e in trace["traceEvents"]}
            for ph in want[model]:
                assert f"phase:{ph}:0" in names, (model, ph)
                assert r["phase_calls"][ph] >= 1
            assert (d / f"{r['setting']}_top_ops.txt").read_text().strip()
        with pytest.raises(FileExistsError):
            run_profile.main(["--model", model, "--name", f"p_{model}", "--quick"], loaded=loaded)


def test_llm_marks_rerun_options(er_env, fake_sensor, tiny_llm):
    """D30: only the chosen settings, with N unmarked runs each, shuffled with the marked ones."""
    from eroof import run_llm
    from eroof.paths import runs_dir

    run_llm.main(["--name", "lm", "--quick", "--batches", "2", "--nomark-repeats", "3", "--no-loops"],
                 tok_model=tiny_llm)
    r = pd.read_csv(runs_dir() / "lm" / "runs.csv")
    assert set(r["batch"]) == {2} and (r["kind"] == "request").all()
    assert (~r["marks"]).sum() == 3 and r["marks"].sum() == 1  # quick config: 1 marked repeat
    assert (r["status"] == "ok").all()
    with pytest.raises(SystemExit):
        run_llm.main(["--name", "lm2", "--quick", "--batches", "7"], tok_model=tiny_llm)

    import a4_tables
    from eroof.paths import analysis_dir

    a4_tables.main(["--sessions", str(runs_dir() / "lm"), "--tag", "marks"])  # a session with no loops
    chk = json.loads((analysis_dir() / "checks_marks.json").read_text())["lm"]
    assert len(chk["marks_overhead"]) == 1 and (analysis_dir() / "measured_marks.csv").exists()
