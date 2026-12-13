"""Step A8 (laptop): CLIP score of the saved images, a sanity check that FP16 and
the sweep settings did not break the outputs. Not a quality study.

  python analysis/a8_clip.py --sessions $ER_DATA/runs/sd15_* $ER_DATA/runs/pixart_*

Downloads openai/clip-vit-base-patch32 (about 600 MB) the first time.
Score = 100 x cosine between the image and its own caption. Control = the mean score of
the same image against every other caption used in the same session group: if the images
follow their captions, the score is clearly above the control.
Writes analysis/clip_scores.csv (one row per image) and prints a summary per model,
resolution and step count.
"""

import argparse
import re
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from eroof.paths import analysis_dir

CLIP = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
RUN = re.compile(r"b(?:atch)?(\d+)_s(?:teps)?(\d+)_r(?:es)?(\d+)(?:_.+)?")  # the first job used the short form


def find_images(sessions: list[str]) -> pd.DataFrame:
    rows = []
    for d in map(Path, sessions):
        for png in sorted((d / "images").glob("*/*.png")):
            m = RUN.match(png.parent.name)
            if not m:
                raise ValueError(f"unexpected run folder: {png.parent.name}")
            rows.append({"session": d.name, "model": d.name.split("_")[0], "batch": int(m[1]), "steps": int(m[2]),
                         "res": int(m[3]), "run_id": png.parent.name, "image": png.name, "path": png,
                         "caption": png.with_suffix(".txt").read_text().strip()})
    return pd.DataFrame(rows)


def unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True)


def scores(img: torch.Tensor, txt: torch.Tensor, own: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """img (n, d) and txt (m, d) unit vectors; own[i] = caption of image i. Returns the score against the own
    caption, the mean score against all other captions, and whether the own caption scores highest."""
    s = 100 * img @ txt.T
    i = torch.arange(len(img))
    mine = s[i, own]
    other = (s.sum(1) - mine) / (s.shape[1] - 1)
    return mine, other, s.argmax(1) == torch.tensor(own)


def main(argv=None):
    from transformers import CLIPModel, CLIPProcessor

    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument("--chunk", type=int, default=16)
    a = ap.parse_args(argv)
    df = find_images(a.sessions)
    caps = sorted(df["caption"].unique())
    print(f"{len(df)} images, {len(caps)} different captions")
    model = CLIPModel.from_pretrained(CLIP, revision=REVISION).eval()
    proc = CLIPProcessor.from_pretrained(CLIP, revision=REVISION)
    img, txt = [], []
    with torch.no_grad():
        for i in range(0, len(df), a.chunk):
            ims = [Image.open(p).convert("RGB") for p in df["path"][i:i + a.chunk]]
            v = model.vision_model(**proc(images=ims, return_tensors="pt")).pooler_output
            img.append(unit(model.visual_projection(v)))
        for i in range(0, len(caps), a.chunk):
            t = model.text_model(**proc(text=caps[i:i + a.chunk], return_tensors="pt", padding=True,
                                        truncation=True)).pooler_output
            txt.append(unit(model.text_projection(t)))
    img, txt = torch.cat(img), torch.cat(txt)
    out = []
    for _, g in df.groupby("model"):  # the control uses the captions of the same model's images
        mine = sorted(g["caption"].unique())
        at = [caps.index(c) for c in mine]
        s, c, best = scores(img[g.index.to_numpy()], txt[at], [mine.index(x) for x in g["caption"]])
        out.append(g.assign(clip_score=s.numpy(), clip_control=c.numpy(), own_caption_best=best.numpy()))
    df = pd.concat(out).sort_index().drop(columns="path")
    df.to_csv(analysis_dir() / "clip_scores.csv", index=False)
    print(df.groupby(["model", "res", "steps"]).agg(
        n=("clip_score", "size"), captions=("caption", "nunique"), score=("clip_score", "mean"),
        lowest=("clip_score", "min"), control=("clip_control", "mean"), highest_control=("clip_control", "max"),
        own_best=("own_caption_best", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
