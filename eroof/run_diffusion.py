"""Diffusion sweep: Stable Diffusion v1.5 (U-Net) or PixArt-alpha (diffusion transformer).

  python -m eroof.run_diffusion --model sd15 --name sd15_<jobid>_b0 --batch-index 0
  python -m eroof.run_diffusion --model pixart --name pixart_<jobid>   # only after the lock
  python -m eroof.run_diffusion --model sd15 --name test --quick

--batch-index i keeps only the i-th batch size (one array task per batch size).
Phases: text_encoder, denoise (one mark per step), vae_decode. After the
requests, loops repeat the text encoder and the VAE decode alone for loop_s
seconds, because single calls are too short for the sensor. The images of every
run (every repeat, marked or not) are saved with their prompts in images/<run_id>/,
after the measured run, for the CLIP-score check.
"""

from __future__ import annotations

import argparse
import time

import torch

from . import models, prompts
from .marks import mark_diffusion_pipeline
from .paths import runs_dir
from .session import Session, make_plan, run_id_of


def main(argv=None, pipe=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["sd15", "pixart"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--batch-index", type=int, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-loops", action="store_true")
    ap.add_argument("--no-anchor", action="store_true")
    a = ap.parse_args(argv)

    cfg = models.sweep_config()
    q = cfg["quick"] if a.quick else cfg
    settings = models.settings_for(a.model, cfg, a.quick)
    if a.batch_index is not None:
        batches = sorted({s["batch"] for s in settings})
        settings = [s for s in settings if s["batch"] == batches[a.batch_index]]
    plan = make_plan(settings, q["repeats"], cfg["seed"], q["nomark_repeats"])
    pipe = pipe or models.load_diffusion(a.model)
    pool = prompts.image_prompts()
    out = runs_dir() / a.name

    info = {"model": models.MODEL_IDS[a.model], "plan": plan, "quick": a.quick,
            "scheduler": type(pipe.scheduler).__name__, "pipeline": type(pipe).__name__,
            "default_guidance_scale": __import__("inspect").signature(pipe.__call__).parameters["guidance_scale"].default}
    with Session(out, cfg["interval_ms"], settings=info) as s:
        s.standard_start(q["idle_start_s"], q["warmup_s"], anchor=not (a.quick or a.no_anchor))
        # one unrecorded 2-step request per (batch, resolution): one-time start-up costs stay out,
        # and the images are checked for NaN before anything is measured
        with s.log.span("warm_request", force=True):
            for b, res in sorted({(p["batch"], p["res"]) for p in settings}):
                try:
                    with torch.no_grad():
                        warm = pipe(**models.pipe_kwargs(pipe, prompts.take(pool, b, 0), 2, res, seed=0,
                                                         output_type="np"))
                    models.check_finite_images(warm, f"batch {b} at {res}px")
                except Exception as e:  # noqa: BLE001
                    if type(e).__name__ != "OutOfMemoryError" and "out of memory" not in str(e).lower():
                        raise
                    print(f"[warm] batch {b} at {res}px: out of GPU memory", flush=True)
                    torch.cuda.empty_cache()
        marks = mark_diffusion_pipeline(s.log, pipe)
        hooks = [m for m in marks if hasattr(m, "reset")]
        for p in plan:
            b, steps, res = p["batch"], p["steps"], p["res"]
            # every repeat uses the same prompts (as the counts do); only the noise seed changes
            texts = prompts.take(pool, b, 0)
            kw = models.pipe_kwargs(pipe, texts, steps, res, seed=cfg["seed"] + p["rep"])
            held = {}

            def request():
                for h in hooks:
                    h.reset()
                with torch.no_grad():
                    held["images"] = pipe(**kw).images
                return {"images": b}

            rid = run_id_of(p, ["batch", "steps", "res"])
            row = s.run(rid, {"model": a.model, "kind": "request",
                        "batch": b, "steps": steps, "res": res, "rep": p["rep"]}, request,
                        marks=p["marks"], gap_s=q["gap_s"])
            if row["status"] == "ok":  # every run; saved outside the measured run
                d = out / "images" / rid
                d.mkdir(parents=True, exist_ok=True)
                for i, (im, t) in enumerate(zip(held["images"], texts)):
                    im.save(d / f"{i:03d}.png")
                    (d / f"{i:03d}.txt").write_text(t)

        if not a.no_loops:
            for b, res in sorted({(p["batch"], p["res"]) for p in settings}):
                te = models.text_encoder_inputs(pipe, prompts.take(pool, b, 0))
                # the pipeline divides by the scaling factor outside vae.decode, so do it once here
                z = torch.randn(models.latent_shape(pipe, b, res), device=pipe.device,
                                dtype=pipe.vae.dtype) / pipe.vae.config.scaling_factor

                def loop_te(te=te):
                    n, t_end = 0, time.perf_counter() + q["loop_s"]
                    with torch.no_grad():
                        while time.perf_counter() < t_end:
                            pipe.text_encoder(**te)
                            n += 1
                    return {"n_calls": n}

                def loop_vae(z=z):
                    n, t_end = 0, time.perf_counter() + q["loop_s"]
                    with torch.no_grad():
                        while time.perf_counter() < t_end:
                            pipe.vae.decode(z, return_dict=False)
                            n += 1
                    return {"n_calls": n}

                s.run(f"loop_text_encoder_batch{b}_res{res}", {"model": a.model, "kind": "loop",
                      "phase": "text_encoder", "batch": b, "res": res}, loop_te, marks=False, gap_s=q["gap_s"])
                s.run(f"loop_vae_decode_batch{b}_res{res}", {"model": a.model, "kind": "loop",
                      "phase": "vae_decode", "batch": b, "res": res}, loop_vae, marks=False, gap_s=q["gap_s"])
        s.standard_end(q["idle_end_s"])


if __name__ == "__main__":
    main()
