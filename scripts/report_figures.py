"""Figures for the report: dataset samples (stage 1 and 2) and an example episode from run 13.

    python scripts/report_figures.py   # writes report/figures/*.png
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
RUN13 = ROOT / "results/stage2/13_limit5_table/stage2_limit5_table_seed0"


def stage2_samples() -> None:
    meta = {m["image_id"]: m for m in json.loads((ROOT / "data/stage2/metadata.json").read_text())}
    ids = ["car_01", "bike_05", "house_02", "flower_04", "animal_03"]
    fig, axes = plt.subplots(1, 5, figsize=(12.5, 3.1))
    for ax, i in zip(axes, ids):
        ax.imshow(Image.open(ROOT / "data/stage2" / meta[i]["file"]))
        ax.set_title(meta[i]["category"], fontsize=12)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "stage2_dataset_samples.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def stage1_samples() -> None:
    meta = json.loads((ROOT / "data/stage1/metadata.json").read_text())[:5]
    fig, axes = plt.subplots(1, 5, figsize=(12.5, 3.3))
    for ax, m in zip(axes, meta):
        ax.imshow(Image.open(ROOT / "data/stage1/images" / f"{m['image_id']}.png"))
        o = m["objects"][0]
        ax.set_title(f"{o['size']} {o['colour']} {o['shape']}\n{o['position']}", fontsize=10)
        ax.set_xticks([]), ax.set_yticks([])  # keep the frame: the images have a white background
    fig.tight_layout()
    fig.savefig(OUT / "stage1_dataset_samples.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def episode_example() -> None:
    episodes = [json.loads(line) for line in (RUN13 / "episodes.jsonl").open()]
    rows = [episodes[0], episodes[1]]  # one success, one failure
    fig, axes = plt.subplots(len(rows), 3, figsize=(12, 4.2 * len(rows)), gridspec_kw={"width_ratios": [1, 1.25, 1]})
    for r, e in enumerate(rows):
        src = Image.open(ROOT / "data/stage2/images" / f"{e['image_id']}.jpg")
        recon_name = Path(e["rx"]["reconstruction_path"]).with_suffix(".jpg").name
        recon = Image.open(next((RUN13 / "images").rglob(recon_name)))
        axes[r, 0].imshow(src)
        axes[r, 0].set_title("Source photo (seen by Tx)", fontsize=11)
        axes[r, 2].imshow(recon)
        ok = "success" if e["metrics"]["success"] else "failure"
        axes[r, 2].set_title(f"Reconstruction: rank {e['metrics']['similarity_rank']} of 40 ({ok})", fontsize=11)
        for c in (0, 2):
            axes[r, c].axis("off")
        wrap = lambda s, w=44: "\n".join(textwrap.wrap(s, w))
        text = (f"Tx message:\n\"{wrap(e['tx']['message'])}\"\n\n"
                f"Received by Rx (first 5 tokens):\n\"{wrap(e['channel']['received_message'])}\"\n\n"
                f"Rx prompt to the image generator:\n\"{wrap(e['rx']['reconstruction'])}\"")
        axes[r, 1].text(0.02, 0.5, text, va="center", ha="left", fontsize=10.5, family="DejaVu Sans")
        axes[r, 1].axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "episode_example_run13.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    stage2_samples()
    stage1_samples()
    episode_example()
    print("written to", OUT)
