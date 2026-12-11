"""The three models and the sweep settings.

All loading is offline (local_files_only): the models are downloaded once on
the login node into $HF_HOME, and compute nodes never touch the internet.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import torch
import yaml

from .paths import config_path

MODEL_IDS = {
    "qwen": "Qwen/Qwen2.5-1.5B-Instruct",
    "sd15": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "pixart": "PixArt-alpha/PixArt-XL-2-512x512",
}


def sweep_config(path: Path | None = None) -> dict:
    """configs/sweep.yaml, or the file named by $ER_SWEEP (tests use a tiny one)."""
    import os

    return yaml.safe_load(Path(path or os.environ.get("ER_SWEEP") or config_path("sweep.yaml")).read_text())


def settings_for(model: str, cfg: dict, quick: bool = False) -> list[dict]:
    block = cfg["quick"][model] if quick else cfg[model]
    keys = ["batch", "out_len"] if model == "qwen" else ["batch", "steps", "res"]
    return [dict(zip(keys, vals)) for vals in itertools.product(*(block[k] for k in keys))]


def device_dtype():
    if torch.cuda.is_available():
        return "cuda", torch.float16  # V100 has no BF16
    return "cpu", torch.float32


def local_snapshot(repo: str) -> str:
    """Folder of the downloaded copy in $HF_HOME (never the internet). Every model is loaded
    from such a folder, the same code path the Mac tests exercise."""
    from huggingface_hub import snapshot_download

    from .download import MODELS

    # Same file patterns as the download: the library compares the cached copy with the
    # repository's full file list, and only these files were fetched on purpose.
    return snapshot_download(repo, local_files_only=True, allow_patterns=MODELS[repo])


def load_llm(source: str | None = None):
    """source: a local folder instead of the downloaded copy (tests).

    The model's own generation settings are replaced by plain greedy decoding. Qwen ships
    do_sample=True, temperature 0.7, top_p 0.8, top_k 20 and repetition_penalty 1.1; the
    penalty would stay active even with do_sample=False. With these settings, generate()
    produces exactly max_new_tokens tokens when called with min_new_tokens equal to it."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    dev, dt = device_dtype()
    src = source or local_snapshot(MODEL_IDS["qwen"])
    tok = AutoTokenizer.from_pretrained(src)
    tok.padding_side = "left"
    tok.truncation_side = "left"  # a too-long prompt loses its start, never the assistant header
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(src, dtype=dt, attn_implementation="sdpa").to(dev).eval()
    model.generation_config = GenerationConfig(do_sample=False, num_beams=1, pad_token_id=tok.pad_token_id,
                                               eos_token_id=tok.eos_token_id)
    return tok, model


def load_diffusion(model: str, local_only: bool = True, source: str | None = None):
    """source: a local folder instead of the downloaded copy (tests)."""
    from diffusers import PixArtAlphaPipeline, StableDiffusionPipeline

    dev, dt = device_dtype()
    src = source or local_snapshot(MODEL_IDS[model])
    if model == "sd15":
        # only the fp16 files are downloaded, so always ask for that variant
        pipe = StableDiffusionPipeline.from_pretrained(
            src, torch_dtype=dt, variant="fp16", safety_checker=None, requires_safety_checker=False,
            local_files_only=local_only)
    elif model == "pixart":
        from transformers import T5EncoderModel

        # Only the half-precision T5 shards are downloaded (9.5 GB instead of 19 GB),
        # so the text encoder is loaded on its own with variant="fp16".
        te = T5EncoderModel.from_pretrained(src, subfolder="text_encoder", variant="fp16", dtype=dt,
                                            local_files_only=local_only)
        pipe = PixArtAlphaPipeline.from_pretrained(src, text_encoder=te, torch_dtype=dt,
                                                   local_files_only=local_only)
    else:
        raise ValueError(model)
    return prepare_pipe(pipe.to(dev))


def prepare_pipe(pipe):
    """Settings applied to every diffusion pipeline."""
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_slicing()  # decode one image at a time, avoids running out of memory at batch 16
    return pipe


def pipe_kwargs(pipe, prompts: list[str], steps: int, res: int, seed: int,
                output_type: str = "pil") -> dict:
    # "np" runs the same GPU operations as "pil" (only the CPU-side picture conversion differs)
    # and keeps NaN visible for check_finite_images
    dev = pipe.device
    g = torch.Generator(device=dev).manual_seed(seed)
    kw = dict(prompt=prompts, num_inference_steps=steps, height=res, width=res, generator=g,
              output_type=output_type)
    if type(pipe).__name__.startswith("PixArt"):
        kw["clean_caption"] = False  # needs extra packages, and changes nothing for COCO captions
        kw["use_resolution_binning"] = False  # we only run square 512 px, which binning leaves unchanged
    return kw


def check_finite_images(out, what: str) -> None:
    """Stop before measuring if half precision produced NaN or inf (pipeline output_type="np")."""
    import numpy as np

    if not np.isfinite(np.asarray(out.images)).all():
        raise RuntimeError(f"non-finite image values ({what}); stopping before measuring")


def text_encoder_inputs(pipe, prompts: list[str]):
    """Token ids the way each pipeline builds them (77 for CLIP, 120 for PixArt's T5)."""
    max_len = 120 if type(pipe).__name__.startswith("PixArt") else pipe.tokenizer.model_max_length
    enc = pipe.tokenizer(prompts, padding="max_length", max_length=max_len, truncation=True,
                         return_tensors="pt")
    kw = {"input_ids": enc.input_ids.to(pipe.device)}
    if type(pipe).__name__.startswith("PixArt"):
        kw["attention_mask"] = enc.attention_mask.to(pipe.device)
    return kw


def latent_shape(pipe, batch: int, res: int):
    ch = pipe.vae.config.latent_channels
    f = 2 ** (len(pipe.vae.config.block_out_channels) - 1)
    return (batch, ch, res // f, res // f)
