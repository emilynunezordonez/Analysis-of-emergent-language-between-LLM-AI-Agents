"""Draw report figures as PNG files from report/results_metrics.xlsx.

The workbook must have cached values (run the xlsx recalc after building it).
The PNGs are written to report/figures/ and embedded in the workbook by
scripts/build_results_workbook.py, next to the native Excel charts.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl

BOOK = Path("report/results_metrics.xlsx")
OUT = Path("report/figures")
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
H_MIN = np.log2(40)
# Label positions for the scatter (x factor, y shift in points of success, alignment).
OFFSETS = {"07": (1.08, 0.8, "left"), "08": (1.08, -1.0, "left"), "13": (1.08, 1.2, "left"), "14": (1.08, -1.6, "left"),
           "15": (0.92, 0.4, "right"), "02": (1.08, 1.6, "left"), "11": (1.0, -3.0, "center"), "12": (0.92, 0.5, "right"),
           "10": (1.08, 0, "left"), "09": (1.08, 0, "left")}


def style(ax, title: str) -> None:
    ax.set_title(title, fontsize=10, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.yaxis.label.set_color(INK)
    ax.xaxis.label.set_color(INK)
    ax.grid(True, axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print(OUT / name)


def rows(ws, first: int, cols: list[int]) -> list[list]:
    out = []
    r = first
    while ws.cell(r, 1).value not in (None, ""):
        out.append([ws.cell(r, c).value for c in cols])
        r += 1
    return out


def s1_success_by_pass(wb) -> None:
    data = rows(wb["S1 Rounds"], 5, [1, 3, 4])
    ids = list(dict.fromkeys(d[0] for d in data))
    val = {(d[0], d[1]): d[2] * 100 for d in data}
    x = np.arange(len(ids))
    w = 0.36
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for k, p in enumerate((1, 2)):
        v = [val[(i, p)] for i in ids]
        bars = ax.bar(x + (k - 0.5) * (w + 0.02), v, w, color=SERIES[k], label=f"Pass {p}")
        for b, y in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, y + 0.8, f"{y:.1f}%", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, ids)
    ax.set_ylabel("Success (all four attributes, %)")
    ax.set_ylim(0, 50)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    style(ax, "Stage 1: success by pass")
    save(fig, "s1_success_by_pass.png")


def s2_entropy(wb) -> None:
    ws = wb["S2 Entropy"]
    data = [d for d in rows(ws, 6, [1, 16, 17, 21]) if d[0] != "Cap" and isinstance(d[2], (int, float))]
    runs = [d[0] for d in data]
    x = np.arange(len(runs))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(x - w / 2 - 0.01, [d[1] for d in data], w, color=SERIES[0], label="Agents")
    ax.bar(x + w / 2 + 0.01, [d[2] for d in data], w, color=SERIES[1], label="General English")
    ax.axhline(H_MIN, color=MUTED, linestyle="--", linewidth=1)
    ax.text(len(runs) - 0.5, H_MIN * 0.62, f"$H_{{min}}$ = {H_MIN:.2f} bits", ha="right", va="center", fontsize=8, color=INK,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_yscale("log")
    ax.set_ylim(1, 1000)
    ax.set_xticks(x, runs)
    ax.set_xlabel("Run")
    ax.set_ylabel("Bits per message (log scale)")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=8)
    style(ax, "Stage 2: bits per message (log scale)")
    save(fig, "s2_bits_message.png")

    groups = [("None", ["02"]), ("Token cost", ["09", "10", "11", "12"]), ("5-token limit", ["07", "08", "13", "14", "15"])]
    by_run = {d[0]: d for d in data}
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, (name, rs) in enumerate(groups):
        xs = [by_run[r][1] for r in rs]
        ys = [by_run[r][3] * 100 for r in rs]
        ax.scatter(xs, ys, s=60, color=SERIES[k], edgecolor="white", linewidth=1.5, label=name, zorder=3)
        for r, xv, yv in zip(rs, xs, ys):
            fx, dy, ha = OFFSETS.get(r, (1.08, 0, "left"))
            ax.text(xv * fx, yv + dy, r, fontsize=8, color=INK, ha=ha, va="center")
    ax.set_xscale("log")
    ax.set_xlim(10, 1000)
    ax.set_ylim(0, 80)
    ax.set_xlabel("Bits per message (log scale)")
    ax.set_ylabel("Success (DINOv2 rank 1, %)")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    style(ax, "Stage 2: bits per message vs success")
    ax.grid(True, axis="x", color=GRID, linewidth=0.7)
    save(fig, "s2_bits_vs_success.png")


def s2_zipf(wb) -> None:
    ws = wb["S2 Zipf"]
    names = [ws.cell(4, c).value for c in range(2, 7)]
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, name in enumerate(names):
        pts = []
        r = 5
        while ws.cell(r, 1).value is not None:
            v = ws.cell(r, k + 2).value
            if v:
                pts.append((ws.cell(r, 1).value, v))
            r += 1
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=SERIES[k], linewidth=2, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Rank (log scale)")
    ax.set_ylabel("Relative frequency (log scale)")
    ax.legend(frameon=False, fontsize=8)
    style(ax, "Stage 2: word rank-frequency (Zipf)")
    save(fig, "s2_zipf.png")


def s2_rounds(wb, col: int, scale: float, ylim: tuple[float, float] | None, ylabel: str, title: str, name: str) -> None:
    data = rows(wb["S2 Rounds"], 5, [1, 2, 3, col])
    runs = list(dict.fromkeys(d[0] for d in data))
    label = {d[0]: d[1] for d in data}
    fig, ax = plt.subplots(figsize=(6, 4.6))
    for k, run in enumerate(runs):
        pts = [(d[2], d[3] * scale) for d in data if d[0] == run]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=SERIES[k], linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", label=f"Run {run}: {label[run]}")
    ax.set_xticks([1, 2, 3, 4])
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel("Pass")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    style(ax, title)
    save(fig, name)


def grouped_bars(ws, first: int, id_col: int, cols: list[int], labels: list[str], scale: float, ylabel: str, title: str,
                 name: str, skip: tuple[str, ...] = (), ref: tuple[float, str] | None = None, ylim: tuple[float, float] | None = None,
                 colours: list[str] | None = None, width: float = 7) -> None:
    data = [d for d in rows(ws, first, [id_col] + cols) if str(d[0]) not in skip and isinstance(d[1], (int, float))]
    ids = [str(d[0]) for d in data]
    x = np.arange(len(ids))
    n = len(cols)
    w = 0.8 / n
    fig, ax = plt.subplots(figsize=(width, 3.8))
    for k in range(n):
        vals = [(d[k + 1] or 0) * scale for d in data]
        ax.bar(x + (k - (n - 1) / 2) * w, vals, w * 0.94, color=(colours or SERIES)[k], label=labels[k])
    if ref:
        ax.axhline(ref[0], color=MUTED, linestyle="--", linewidth=1, label=ref[1])
    ax.set_xticks(x, ids)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    if n > 1 or ref:
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=min(n + bool(ref), 5))
    style(ax, title)
    save(fig, name)


def main() -> None:
    wb = openpyxl.load_workbook(BOOK, data_only=True)
    OUT.mkdir(parents=True, exist_ok=True)
    s1_success_by_pass(wb)
    s2_entropy(wb)
    s2_zipf(wb)
    s2_rounds(wb, 6, 1, (6, 7.6), "Bits per word (N = 200)", "Stage 2: entropy per word per pass", "s2_rounds_entropy.png")
    s2_rounds(wb, 4, 100, (0, 80), "Success (%)", "Stage 2: success per pass", "s2_rounds_success.png")
    s2_rounds(wb, 8, 1, (0, 600), "Different words per pass (mean over seeds)", "Stage 2: active vocabulary per pass", "s2_rounds_vocab.png")
    grouped_bars(wb["S1 Performance"], 5, 1, [7, 8, 9, 10, 6], ["Shape", "Colour", "Position", "Size", "Success"], 100,
                 "Accuracy (%)", "Stage 1: accuracy per attribute", "s1_accuracy.png", ylim=(0, 100),
                 colours=[SERIES[0], SERIES[1], SERIES[2], SERIES[3], SERIES[6]])
    grouped_bars(wb["S1 Language"], 6, 1, [8, 9], ["Agents", "General English"], 1, "Bits per token (N = 300)",
                 "Stage 1: entropy per token", "s1_entropy_token.png", skip=("T", "Template"), ref=(4.43, "Same-content template"), ylim=(0, 9))
    grouped_bars(wb["S1 Language"], 6, 1, [11, 12], ["Agents", "General English"], 1, "Bits per message",
                 "Stage 1: bits per message", "s1_bits_message.png", skip=("T", "Template"), ref=(np.log2(180), "$H_{min}$ = 7.49 bits"))
    grouped_bars(wb["S2 Performance"], 6, 1, [7], ["Success"], 100, "Success (DINOv2 rank 1, %)", "Stage 2: success per run",
                 "s2_success.png", ref=(2.5, "Chance (2.5%)"), ylim=(0, 80))
    grouped_bars(wb["S2 Entropy"], 6, 1, [5, 6], ["Agents", "General English"], 1, "Bits per word (N = 400)",
                 "Stage 2: entropy per word", "s2_entropy_word.png", skip=("Cap",), ref=(7.20, "Same-content captions"), ylim=(0, 9))
    grouped_bars(wb["S2 Entropy"], 6, 1, [9, 10], ["Agents", "General English"], 1, "Bits per token (N = 500)",
                 "Stage 2: entropy per token", "s2_entropy_token.png", skip=("Cap",), ref=(7.71, "Same-content captions"), ylim=(0, 9))
    grouped_bars(wb["S2 Compression"], 5, 1, [5, 6], ["Agents", "General English"], 1, "lzma bits per character",
                 "Stage 2: compressed size (lzma)", "s2_compression.png", skip=("Cap",))
    grouped_bars(wb["S2 Symbols"], 5, 1, [3, 5], ["With emoji", "With Chinese"], 1, "Messages", "Stage 2: messages with emoji or Chinese",
                 "s2_symbols.png", colours=[SERIES[3], SERIES[4]])


if __name__ == "__main__":
    main()
