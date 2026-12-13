"""LLM sweep: Qwen2.5-1.5B-Instruct, batch x output length, with phase marks.

  python -m eroof.run_llm --name llm_<jobid>          # full sweep (about 1 h on a V100)
  python -m eroof.run_llm --name test --quick         # minutes; also runs on a Mac CPU
  python -m eroof.run_llm --name llm_texts_<jobid> --texts-only   # answers only, no power
  python -m eroof.run_llm --name llm_marks_<jobid> --batches 1 16 --nomark-repeats 5 --no-loops   # marks-check rerun

Each request generates exactly out_len tokens per prompt (EOS ignored, greedy),
so energy per token is comparable across settings; answers can therefore stop
mid-sentence or run past their natural end. The prompts and answers of every run
(every repeat, marked or not) are saved in texts/<run_id>.jsonl, decoded after the
measured run. --texts-only writes the answers for every setting without any measurement.

After the requests, a prefill loop per batch size repeats prefill alone for
``loop_s`` seconds, because a single prefill is too short for the 20 ms sensor.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch

from . import models, prompts
from .marks import mark_llm
from .meta import _revision
from .paths import runs_dir
from .session import Session, make_plan, run_id_of


def chat_inputs(tok, texts: list[str], max_input_tokens: int, device):
    msgs = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
                                    add_generation_prompt=True) for t in texts]
    return tok(msgs, return_tensors="pt", padding=True, truncation=True,
               max_length=max_input_tokens).to(device)


def wikitext_perplexity(tok, model, n_windows: int = 40, window: int = 1024) -> float:
    """Quality sanity check: FP16 Qwen on WikiText-103 test. Returns NaN if the
    dataset was not downloaded."""
    try:
        import pandas as pd
        from huggingface_hub import snapshot_download

        from .download import DATASETS

        d = snapshot_download("Salesforce/wikitext", repo_type="dataset", local_files_only=True,
                              allow_patterns=DATASETS["Salesforce/wikitext"])
        text = "\n".join(pd.concat([pd.read_parquet(p) for p in
                                    sorted(__import__("pathlib").Path(d).rglob("test-*.parquet"))])["text"])
    except Exception as e:
        print(f"[ppl] skipped: {e}")
        return float("nan")
    ids = tok(text, return_tensors="pt").input_ids[0]
    nll, count = 0.0, 0
    with torch.no_grad():
        for i in range(n_windows):
            chunk = ids[i * window:(i + 1) * window].unsqueeze(0).to(model.device)
            if chunk.shape[1] < 2:
                break
            out = model(chunk, labels=chunk)
            nll += out.loss.item() * (chunk.shape[1] - 1)
            count += chunk.shape[1] - 1
    return math.exp(nll / max(count, 1))


def save_answers(tok, out, enc, texts: list[str], path, batch: int, out_len: int,
                 extra: dict | None = None) -> None:
    """Prompts and the model's answers for one request, one JSON line per prompt.
    ``extra`` (run id, repeat, marks) is copied into every line."""
    n_in = enc.input_ids.shape[1]
    answers = tok.batch_decode(out[:, n_in:], skip_special_tokens=True)
    lines = [json.dumps({**(extra or {}), "batch": batch, "out_len": out_len, "index": i, "prompt": t,
                         "answer": a, "new_tokens": int(out.shape[1] - n_in)}, ensure_ascii=False)
             for i, (t, a) in enumerate(zip(texts, answers))]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv=None, tok_model=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-loops", action="store_true")
    ap.add_argument("--ppl", action="store_true", help="WikiText perplexity at the end")
    ap.add_argument("--texts-only", action="store_true",
                    help="save the answers of every setting (same prompts and settings), measure nothing")
    ap.add_argument("--batches", type=int, nargs="+", help="only these batch sizes (marks-check rerun)")
    ap.add_argument("--out-lens", type=int, nargs="+", help="only these output lengths (marks-check rerun)")
    ap.add_argument("--nomark-repeats", type=int, help="unmarked runs per setting, instead of the config (marks-check rerun)")
    a = ap.parse_args(argv)

    cfg = models.sweep_config()
    q = cfg["quick"] if a.quick else cfg
    settings = [st for st in models.settings_for("qwen", cfg, a.quick)
                if (not a.batches or st["batch"] in a.batches) and (not a.out_lens or st["out_len"] in a.out_lens)]
    if not settings:
        raise SystemExit("no setting matches --batches / --out-lens")
    nomark = q["nomark_repeats"] if a.nomark_repeats is None else a.nomark_repeats
    plan = make_plan(settings, q["repeats"], cfg["seed"], nomark)
    tok, model = tok_model or models.load_llm()
    pool = prompts.llm_prompts()
    dev = model.device
    # every repeat uses the same prompts, so counts (run_count) and measurements see the same input
    texts = {b: prompts.take(pool, b, 0) for b in sorted({p["batch"] for p in settings})}
    inputs = {b: chat_inputs(tok, t, cfg["llm_max_input_tokens"], dev) for b, t in texts.items()}
    with torch.no_grad():  # FP16 sanity, every batch size: greedy decoding would hide NaN or inf
        for b, enc in inputs.items():
            if not torch.isfinite(model(**enc, logits_to_keep=1).logits).all():
                raise RuntimeError(f"non-finite logits at batch {b}; stopping before measuring")

    out_dir = runs_dir() / a.name
    if a.texts_only:
        if (out_dir / "texts").exists():
            raise FileExistsError(f"{out_dir / 'texts'} already exists")
        for st in settings:
            b, L = st["batch"], st["out_len"]
            with torch.no_grad():
                o = model.generate(**inputs[b], max_new_tokens=L, min_new_tokens=L)  # as in the sweep
            save_answers(tok, o, inputs[b], texts[b], out_dir / "texts" / f"b{b}_L{L}.jsonl", b, L)
            print(f"[texts] batch {b}, {L} tokens: saved", flush=True)
        (out_dir / "texts" / "about.json").write_text(json.dumps(
            {"model": models.MODEL_IDS["qwen"], "source": "texts-only run, no measurement",
             "decoding": "greedy, exactly out_len new tokens", **_revision()}, indent=2))
        return

    with Session(out_dir, cfg["interval_ms"],
                 settings={"model": models.MODEL_IDS["qwen"], "plan": plan, "quick": a.quick}) as s:
        s.standard_start(q["idle_start_s"], q["warmup_s"], anchor=not a.quick)
        # one unrecorded request per batch size: one-time start-up costs stay out of the runs
        with s.log.span("warm_request", force=True), torch.no_grad():
            for enc in inputs.values():
                model.generate(**enc, max_new_tokens=16, min_new_tokens=16)
        hh = mark_llm(s.log, model)
        for i, p in enumerate(plan):
            b, L = p["batch"], p["out_len"]
            enc = inputs[b]
            held = {}

            def request():
                hh.reset()
                with torch.no_grad():
                    held["out"] = model.generate(**enc, max_new_tokens=L, min_new_tokens=L)  # greedy, exactly L
                return {"in_tokens": int(enc.input_ids.shape[1]), "out_tokens_total": b * L}

            rid = run_id_of(p, ["batch", "out_len"])
            row = s.run(rid, {"model": "qwen", "kind": "request", "batch": b,
                        "out_len": L, "rep": p["rep"]}, request, marks=p["marks"], gap_s=q["gap_s"])
            if row["status"] == "ok":  # every run; decoded outside the measured run
                save_answers(tok, held["out"], enc, texts[b], out_dir / "texts" / f"{rid}.jsonl", b, L,
                             extra={"run_id": rid, "rep": p["rep"], "marks": p["marks"]})

        if not a.no_loops:
            for b, enc in inputs.items():

                def loop(enc=enc):
                    n, t_end = 0, time.perf_counter() + q["loop_s"]
                    with torch.no_grad():
                        while time.perf_counter() < t_end:
                            # same work as generate()'s prefill: scores for the last position only
                            model(**enc, use_cache=False, logits_to_keep=1)
                            n += 1
                    return {"n_calls": n, "in_tokens": int(enc.input_ids.shape[1])}

                s.run(f"loop_prefill_batch{b}", {"model": "qwen", "kind": "loop", "phase": "prefill",
                      "batch": b}, loop, marks=False, gap_s=q["gap_s"])
        hh.remove()
        s.standard_end(q["idle_end_s"])
        if a.ppl:
            ppl = wikitext_perplexity(tok, model)
            s.meta["quality_wikitext_ppl"] = ppl
            s._write_json("meta.json", s.meta)
            print(f"[ppl] WikiText-103 perplexity (FP16): {ppl:.2f}")


if __name__ == "__main__":
    main()
