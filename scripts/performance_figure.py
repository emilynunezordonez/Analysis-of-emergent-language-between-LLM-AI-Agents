"""Bar chart of success per stage-2 run, coloured by the kind of channel pressure.

Reads results/stage2/info_theory/runs.csv (made by emergent.analysis.stage2_info)
and writes report/figures/info_success.png.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from emergent.analysis.stage2_info import INK, INK_2, SERIES, _style

PRESSURE = {"02": "No pressure", "09": "Token cost", "10": "Token cost", "11": "Token cost", "12": "Token cost",
            "07": "5-token limit", "08": "5-token limit", "13": "5-token limit", "14": "5-token limit", "15": "5-token limit"}
COLOURS = {"No pressure": SERIES[0], "Token cost": SERIES[1], "5-token limit": SERIES[2]}


def main() -> None:
    rows = [r for r in csv.DictReader(open("results/stage2/info_theory/runs.csv", encoding="utf-8")) if r["kind"] == "agents" and r["field"] == "received"]
    _style(plt)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    seen = set()
    for x, r in enumerate(rows):
        kind = PRESSURE[r["run"]]
        value = float(r["success"])
        ax.bar(x, value, 0.7, color=COLOURS[kind], label=None if kind in seen else kind)
        seen.add(kind)
        ax.text(x, value + 0.012, f"{value:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.axhline(1 / 40, color=INK_2, lw=1, ls="--", label="Chance (1/40)")
    ax.set_xticks(range(len(rows)), [r["run"] for r in rows])
    ax.set_xlabel("Run")
    ax.set_ylabel("Success (DINOv2 rank 1)")
    ax.set_ylim(0, 0.85)
    ax.set_title("Task success per run")
    ax.legend(loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    out = Path("report/figures/info_success.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(out)


if __name__ == "__main__":
    main()
