"""Shared fixtures. Every test gets its own $ER_DATA and a tiny sweep config, so
nothing touches real data and everything runs on a Mac CPU in seconds."""

import os
from pathlib import Path

import pytest
import yaml

from eroof.paths import config_path

TINY = {
    "quick": {"repeats": 1, "nomark_repeats": 1, "gap_s": 0.1, "idle_start_s": 0.2, "warmup_s": 0.2,
              "idle_end_s": 0.2, "loop_s": 0.3,
              "qwen": {"batch": [1, 2], "out_len": [5]},
              "sd15": {"batch": [1], "steps": [3], "res": [32]},
              "pixart": {"batch": [1], "steps": [3], "res": [32]}},
    "calibration": {"repeats": 1, "gap_s": 0.1, "square_periods_s": [0.05, 0.2],
                    "square_periods_quick": [0.05, 0.2], "square_seconds": 1.0},
}


@pytest.fixture
def er_env(tmp_path, monkeypatch):
    cfg = yaml.safe_load(config_path("sweep.yaml").read_text())
    cfg.update({k: v for k, v in TINY.items() if k != "quick"})
    cfg["quick"] = TINY["quick"]
    p = tmp_path / "sweep_test.yaml"
    p.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("ER_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("ER_SWEEP", str(p))
    # the real gap thresholds (D17, D27 item 17) are for a GPU; on a Mac CPU the tiny models hold
    # Python's lock and the sampler misses readings, so the end-to-end test relaxes them only
    th = yaml.safe_load(config_path("checks.yaml").read_text())
    th.update({"max_gap_ms": 1e6, "max_frac_gaps_over_2x": 1.0})
    c = tmp_path / "checks_test.yaml"
    c.write_text(yaml.safe_dump(th))
    monkeypatch.setenv("ER_CHECKS", str(c))
    monkeypatch.setenv("ER_ALLOW_FALLBACK_PROMPTS", "1")
    return tmp_path


@pytest.fixture(autouse=True)
def no_data_folder_needed(tmp_path, monkeypatch):
    """The tests run on a fresh clone: without the prompt files, use an empty data folder and the built-in prompts."""
    if "ER_DATA" not in os.environ and not (Path.home() / "cosc738-data/prompts/image_prompts.jsonl").exists():
        monkeypatch.setenv("ER_DATA", str(tmp_path / "data"))
        monkeypatch.setenv("ER_ALLOW_FALLBACK_PROMPTS", "1")


@pytest.fixture(scope="session")
def tiny_llm():
    """Random-weight Qwen2 with 2 layers and the real Qwen tokenizer (tokenizer files only, ~10 MB)."""
    import torch
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    tok.padding_side = "left"
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    torch.manual_seed(0)
    return tok, Qwen2ForCausalLM(cfg).eval()


@pytest.fixture(scope="session")
def tiny_sd():
    from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

    import torch

    torch.manual_seed(0)
    unet = UNet2DConditionModel(block_out_channels=(4, 8), layers_per_block=1, sample_size=32, in_channels=4,
                                out_channels=4, down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
                                up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"), cross_attention_dim=32,
                                norm_num_groups=2)
    vae = AutoencoderKL(block_out_channels=[4, 8], in_channels=3, out_channels=3,
                        down_block_types=["DownEncoderBlock2D", "DownEncoderBlock2D"],
                        up_block_types=["UpDecoderBlock2D", "UpDecoderBlock2D"], latent_channels=4,
                        norm_num_groups=2)
    te = CLIPTextModel(CLIPTextConfig(bos_token_id=0, eos_token_id=2, hidden_size=32, intermediate_size=64,
                                      layer_norm_eps=1e-5, num_attention_heads=4, num_hidden_layers=2,
                                      pad_token_id=1, vocab_size=1000))
    tok = CLIPTokenizer.from_pretrained("hf-internal-testing/tiny-random-clip")
    sched = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                          clip_sample=False, set_alpha_to_one=False)
    pipe = StableDiffusionPipeline(unet=unet, vae=vae, text_encoder=te, tokenizer=tok, scheduler=sched,
                                   safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    from eroof.models import prepare_pipe

    return prepare_pipe(pipe)


@pytest.fixture(scope="session")
def tiny_pixart():
    from diffusers import AutoencoderKL, DDIMScheduler, PixArtAlphaPipeline, PixArtTransformer2DModel
    from transformers import AutoTokenizer, T5EncoderModel

    import torch

    torch.manual_seed(0)
    tr = PixArtTransformer2DModel(sample_size=8, num_layers=2, patch_size=2, attention_head_dim=8,
                                  num_attention_heads=3, caption_channels=32, in_channels=4,
                                  cross_attention_dim=24, out_channels=8, attention_bias=True,
                                  activation_fn="gelu-approximate", num_embeds_ada_norm=1000,
                                  norm_type="ada_norm_single", norm_elementwise_affine=False, norm_eps=1e-6)
    te = T5EncoderModel.from_pretrained("hf-internal-testing/tiny-random-t5")
    tok = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-t5")
    pipe = PixArtAlphaPipeline(transformer=tr, vae=AutoencoderKL(), scheduler=DDIMScheduler(),
                               text_encoder=te, tokenizer=tok)
    from eroof.models import prepare_pipe

    return prepare_pipe(pipe)
