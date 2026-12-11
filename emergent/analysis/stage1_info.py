"""Information-theoretic analysis of the stage-1 runs (single synthetic shapes).

Same measures as ``stage2_info``, adapted to stage 1:

* Rx rebuilds four attributes (3 shapes x 4 colours x 5 positions x 3 sizes =
  180 combinations), so the information a message must carry is
  H_min = log2 180 = 7.49 bits.
* English baselines: the project's fixed English template for the same 30
  images ("There are 1 object: large yellow square located in the lower-right."),
  and passages of *Alice* matched in number of messages and words per message.
* Performance: exact success (all four attributes) and accuracy per attribute.

Runs: 04 (four conditions, 1 pass), 05, 06 and 07 (2 passes each).

Usage::

    python -m emergent.analysis.stage1_info --tokenizer path/to/tokenizer.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from transmitter.communication import natural_language
from transmitter.dataset.loader import load_dataset

from .descriptive import words
from .stage2_info import INK, INK_2, SERIES, SURFACE, QwenTokenizer, _f, _style, alice_windows, alice_words, language_row, message, message_entropy, write_csv

H_MIN = math.log2(3 * 4 * 5 * 3)
RESULTS = Path("results/stage1")
N_WORDS = 300
N_TOKENS = 300
ATTRIBUTES = ("shape", "colour", "position", "size")

# (folder, condition id, short id, label)
GROUPS: list[tuple[str, str, str, str]] = [
    ("04_full_run_v2", "llm_free__budget-inf__fb-none__mem-none", "B", "Baseline (no feedback, no notes)"),
    ("04_full_run_v2", "llm_free__budget-inf__fb-scores_only__mem-per_run", "S", "Scores + headed notes"),
    ("04_full_run_v2", "llm_free__budget-inf__fb-diagnostic__mem-none", "C", "Diagnostic coach"),
    ("04_full_run_v2", "llm_free__budget-inf__fb-diagnostic__mem-per_run", "CN", "Diagnostic coach + headed notes"),
    ("05_outcome_images", "", "O", "Outcome images + headed notes"),
    ("06_outcome_reflect5", "", "R5", "Outcome images + reflect every 5"),
    ("07_outcome_reflect5_freenotes", "", "F", "Outcome images + reflect 5 + free notes"),
]
PERCEPTION = {"success": 19 / 30, "position": 27 / 30, "size": 22 / 30}


def load(folder: str, condition: str) -> list[dict[str, Any]]:
    episodes = []
    for path in sorted((RESULTS / folder).glob("*/episodes.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    e = json.loads(line)
                    if not condition or e["condition_id"] == condition:
                        episodes.append(e)
    return episodes


def performance(episodes: list[dict[str, Any]]) -> dict[str, float]:
    m = [e["metrics"] for e in episodes]
    row = {"success": statistics.fmean(float(bool(x["success"])) for x in m), "n_success": sum(bool(x["success"]) for x in m),
           "attribute_score": statistics.fmean(float(x["attribute_score"] or 0) for x in m),
           "rx_valid_rate": statistics.fmean(float(bool(e["rx"].get("valid"))) for e in episodes)}
    for attribute in ATTRIBUTES:
        row[f"{attribute}_accuracy"] = statistics.fmean(float(x[f"{attribute}_accuracy"] or 0) for x in m)
    return row


def template_messages() -> list[str]:
    return [natural_language.encode(attributes) for _, attributes in load_dataset("data/stage1")]


def analyse(n_boot: int, tokenizer: QwenTokenizer | None) -> tuple[list[dict], list[dict]]:
    rows, round_rows = [], []
    raw_alice = alice_words()
    for index, (folder, condition, gid, label) in enumerate(GROUPS):
        episodes = load(folder, condition)
        texts, ids = zip(*(message(e, "received") for e in episodes))
        row = {"group": gid, "label": label, "folder": folder, "kind": "agents", "n": len(episodes), "n_rounds": 1 + max(e["round"] for e in episodes)}
        row.update(language_row(texts, ids, n_boot, N_WORDS, N_TOKENS))
        row.update(message_entropy(episodes, "received"))
        row.update(performance(episodes))
        rows.append(row)
        alice = alice_windows(raw_alice, [len(words(t)) for t in texts], seed=100 + index)
        arow = {"group": gid, "label": f"English (Alice) matched to {gid}", "folder": "", "kind": "alice_matched", "n": len(alice)}
        arow.update(language_row(alice, [tokenizer.encode(t) for t in alice] if tokenizer else None, n_boot, N_WORDS, N_TOKENS))
        rows.append(arow)
        if row["n_rounds"] > 1:
            for r in range(row["n_rounds"]):
                members = [e for e in episodes if e["round"] == r]
                t, i = zip(*(message(e, "received") for e in members))
                rr = {"group": gid, "label": label, "round": r + 1}
                rr.update(language_row(t, i, max(n_boot // 5, 100), 200, 200))
                rr["active_vocab_per_seed"] = statistics.fmean(len({w for e in members if e["seed"] == s for w in words(message(e, "received")[0])}) for s in sorted({e["seed"] for e in members}))
                rr.update(performance(members))
                round_rows.append(rr)
    template = template_messages()
    trow = {"group": "template", "label": "English template (same 30 images)", "folder": "", "kind": "template", "n": len(template)}
    trow.update(language_row(template, [tokenizer.encode(t) for t in template] if tokenizer else None, n_boot, N_WORDS, N_TOKENS))
    rows.append(trow)
    return rows, round_rows


def write_markdown(rows: list[dict], round_rows: list[dict], path: Path) -> None:
    agents = [r for r in rows if r["kind"] == "agents"]
    alice = {r["group"]: r for r in rows if r["kind"] == "alice_matched"}
    tpl = next(r for r in rows if r["kind"] == "template")
    lines = [
        "# Stage 1: information-theoretic analysis",
        "",
        f"Generated by `python -m emergent.analysis.stage1_info`. H_min = log2 180 = {H_MIN:.2f} bits (3 shapes x 4 colours x 5 positions x 3 sizes).",
        f"Entropies at fixed sample size: {N_WORDS} words / {N_TOKENS} tokens (Miller-Madow, mean of 300 draws). The template (30 messages, 330 words, 440 tokens) is sampled the same way.",
        "Perception ceiling (Tx alone fills a JSON form): 19/30 = 0.63 exact; position 27/30, size 22/30.",
        "",
        "## Task performance",
        "",
        "| Id | Condition | n | Success | Shape | Colour | Position | Size | Attribute score |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in agents:
        lines.append(f"| {r['group']} | {r['label']} | {r['n']} | {_f(r['success'],3)} ({r['n_success']}) | {_f(r['shape_accuracy'])} | {_f(r['colour_accuracy'])} | {_f(r['position_accuracy'])} | {_f(r['size_accuracy'])} | {_f(r['attribute_score'])} |")
    lines += ["", "## Language", "",
              "| Id | Words/msg | Tokens/msg | H/word | English H/word | H/token | English H/token | Bits/msg (token) | English bits/msg | Vocab | lzma bits/char | English lzma | H(m) per pass |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in agents:
        a = alice[r["group"]]
        lines.append(f"| {r['group']} | {_f(r['mean_words'],1)} | {_f(r['mean_tokens'],1)} | {_f(r['H_word_rarefied'])} | {_f(a['H_word_rarefied'])} | {_f(r.get('H_token_rarefied'))} | {_f(a.get('H_token_rarefied'))} | "
                     f"{_f(r.get('bits_per_message_token'),1)} | {_f(a.get('bits_per_message_token'),1)} | {r['vocab_size_words']} | {_f(r['lzma_bits_per_char_net'])} | {_f(a['lzma_bits_per_char_net'])} | {_f(r['H_message'])} |")
    lines.append(f"| template | {_f(tpl['mean_words'],1)} | {_f(tpl.get('mean_tokens'),1)} | {_f(tpl['H_word_rarefied'])} | – | {_f(tpl.get('H_token_rarefied'))} | – | {_f(tpl.get('bits_per_message_token'),1)} | – | {tpl['vocab_size_words']} | {_f(tpl['lzma_bits_per_char_net'])} | – | – |")
    lines += ["", "## Per round", "", "| Id | Round | Success | Words/msg | H/word (N=200) | Active vocab (per seed) |", "|---|---|---|---|---|---|"]
    for r in round_rows:
        lines.append(f"| {r['group']} | {r['round']} | {_f(r['success'],3)} | {_f(r['mean_words'],1)} | {_f(r['H_word_rarefied'])} | {_f(r['active_vocab_per_seed'],1)} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(rows: list[dict], out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    agents = [r for r in rows if r["kind"] == "agents"]
    alice = {r["group"]: r for r in rows if r["kind"] == "alice_matched"}
    tpl = next(r for r in rows if r["kind"] == "template")
    xs = list(range(len(agents)))
    names = [r["group"] for r in agents]
    paths = []

    # Accuracy per attribute and exact success.
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.16
    for k, attribute in enumerate(ATTRIBUTES):
        ax.bar([x + (k - 2) * (w + 0.01) for x in xs], [r[f"{attribute}_accuracy"] for r in agents], w, color=SERIES[k], label=attribute.capitalize())
    ax.bar([x + 2 * (w + 0.01) for x in xs], [r["success"] for r in agents], w, color=SERIES[6], label="Exact (all four)")
    ax.axhline(PERCEPTION["success"], color=INK, lw=1.2, ls=":", label="Perception ceiling (exact)")
    ax.set_xticks(xs, names)
    ax.set_xlabel("Condition")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.18)
    ax.set_title("Stage 1: accuracy per attribute")
    ax.legend(ncol=3, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    paths.append(out / "stage1_accuracy.png")
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)

    # Entropy per token and bits per message vs English.
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    key = "H_token_rarefied" if "H_token_rarefied" in alice[names[0]] else "H_word_rarefied"
    unit = "token" if key == "H_token_rarefied" else "word"
    ax = axes[0]
    w = 0.38
    h = [r[key] for r in agents]
    ha = [alice[n][key] for n in names]
    ax.bar([x - w / 2 - 0.01 for x in xs], h, w, color=SERIES[0], label="Agents", yerr=[[r[key] - r[key + "_lo"] for r in agents], [r[key + "_hi"] - r[key] for r in agents]], error_kw={"ecolor": INK_2, "lw": 1})
    ax.bar([x + w / 2 + 0.01 for x in xs], ha, w, color=SERIES[1], label="English (Alice, matched)", yerr=[[alice[n][key] - alice[n][key + "_lo"] for n in names], [alice[n][key + "_hi"] - alice[n][key] for n in names]], error_kw={"ecolor": INK_2, "lw": 1})
    ax.axhline(tpl[key], color=SERIES[2], lw=2, ls="--", label="English template")
    ax.set_xticks(xs, names)
    ax.set_xlabel("Condition")
    ax.set_ylabel(f"Bits per {unit} (N = {N_TOKENS if unit == 'token' else N_WORDS})")
    ax.set_title(f"Entropy per {unit}")
    ax.set_ylim(0, max(h + ha) * 1.22)
    ax.legend(ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    ax = axes[1]
    bkey = "bits_per_message_token" if unit == "token" else "bits_per_message_word"
    b = [r[bkey] for r in agents]
    ba = [alice[n][bkey] for n in names]
    ax.bar([x - w / 2 - 0.01 for x in xs], b, w, color=SERIES[0], label="Agents")
    ax.bar([x + w / 2 + 0.01 for x in xs], ba, w, color=SERIES[1], label="English (Alice, matched)")
    ax.axhline(tpl[bkey], color=SERIES[2], lw=2, ls="--", label="English template")
    ax.axhline(H_MIN, color=INK, lw=1.2, ls=":", label=f"H_min = log2 180 = {H_MIN:.2f}")
    ax.set_xticks(xs, names)
    ax.set_xlabel("Condition")
    ax.set_ylabel("Bits per message (unigram estimate)")
    ax.set_title("Information per message")
    ax.set_ylim(0, max(b + ba) * 1.35)
    ax.legend(ncol=2, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    paths.append(out / "stage1_entropy_bits.png")
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=RESULTS / "info_theory")
    parser.add_argument("--figures", type=Path, default=Path("report/figures"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--tokenizer", type=Path, default=None)
    args = parser.parse_args(argv)
    tokenizer = QwenTokenizer(args.tokenizer) if args.tokenizer else None
    rows, round_rows = analyse(args.bootstrap, tokenizer)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.out / "runs.csv")
    write_csv(round_rows, args.out / "rounds.csv")
    write_markdown(rows, round_rows, args.out / "README.md")
    for path in plot(rows, args.figures):
        print(path)
    print(args.out / "README.md")


if __name__ == "__main__":
    main()
