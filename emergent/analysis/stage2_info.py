"""Information-theoretic analysis of the stage-2 runs (research question 1).

For each run (and each round of the multi-round runs) this computes, on the
messages that crossed the channel (``received``) and on what Tx wrote (``sent``):

* Shannon entropy per symbol, at three levels: Qwen tokens (logged ids), words
  and characters. Miller-Madow estimate with a 95% bootstrap CI (whole messages
  resampled), plus the first-order conditional entropy H(X_t | X_{t-1}).
* Entropy per word at a fixed sample size (rarefaction), so corpora of
  different sizes can be compared: the plug-in and Miller-Madow estimates both
  grow with the sample.
* Estimated information per message (unigram bound: H per symbol x mean length),
  compared with H_min = log2(40), the bits needed to single out one of the
  40 photos (Kharitonov et al., 2020).
* H(m): the entropy of whole messages within one pass over the 40 photos
  (seed x round), against the same H_min.
* Active vocabulary (distinct words) per round (Mordatch & Abbeel, 2018).
* Redundancy (1 - H / log2 K), compression (gzip, zlib, bz2, lzma) and
  Zipf rank-frequency slopes.
* Task performance: success (DINOv2 rank 1), task score, mean rank, right category.

English baselines:

* ``captions``: the 40 hand-written captions of the same photos (same content).
* ``alice``: windows of *Alice's Adventures in Wonderland*, one per agent
  message, with the same number of words as that message (built per run, so
  sample size and length match).
* Run 02 (no limit, no cost, no feedback) is the model's own default English.

Word and character levels need no tokenizer. Token-level baselines need the
Qwen tokenizer file (``--tokenizer path/to/tokenizer.json``, read with the
``tokenizers`` package); without it, token-level rows are computed for the
agents only.

Usage::

    python -m emergent.analysis.stage2_info --out results/stage2/info_theory --figures report/figures
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

from .descriptive import words
from .estimators import miller_madow_entropy, plugin_entropy, unigram_counts
from .measures import describe

H_MIN = math.log2(40)
QWEN_VOCAB = 151665
RESULTS = Path("results/stage2")

# folder, short id, label used in tables and figures
RUNS: list[tuple[str, str, str]] = [
    ("02_baseline", "02", "Baseline (no pressure)"),
    ("07_limit5_control", "07", "Limit 5"),
    ("08_limit5_notes", "08", "Limit 5 + notes"),
    ("09_cost_control", "09", "Cost"),
    ("10_cost_notes", "10", "Cost + notes"),
    ("11_cost_table_notes", "11", "Cost + table + notes"),
    ("12_cost_table", "12", "Cost + table (partial)"),
    ("13_limit5_table", "13", "Limit 5 + table + notes"),
    ("14_limit5_table_reason", "14", "13 + private reasoning"),
    ("15_limit5_table_partner", "15", "13 + receiver's prompt"),
]
ROUND_RUNS = ("10", "11", "13", "14", "15")

# Categorical palette (fixed order), surface and ink.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

RAREFY_WORDS = 400
RAREFY_TOKENS = 500
RAREFY_DRAWS = 300


# ----------------------------------------------------------------------------- data


def load_run(folder: str) -> list[dict[str, Any]]:
    episodes = []
    for path in sorted((RESULTS / folder).glob("*/episodes.jsonl")):
        with path.open(encoding="utf-8") as handle:
            episodes.extend(json.loads(line) for line in handle if line.strip())
    return episodes


def message(episode: dict[str, Any], field: str) -> tuple[str, list[int]]:
    if field == "sent":
        return episode["tx"]["message"] or "", list(episode["tx"]["token_ids"] or [])
    return episode["channel"]["received_message"] or "", list(episode["channel"]["received_token_ids"] or [])


def normalise(text: str) -> str:
    return " ".join(words(text))


# ------------------------------------------------------------------------ measures


def rarefied_entropy(sequences: Sequence[Sequence[Any]], n_symbols: int, draws: int = RAREFY_DRAWS, seed: int = 0) -> tuple[float, float, float]:
    """Mean Miller-Madow entropy over random samples of exactly ``n_symbols`` symbols.

    Whole messages are drawn in random order (without replacement) until the
    sample holds ``n_symbols`` symbols; the last message is cut. Returns
    (mean, 2.5th percentile, 97.5th percentile) over the draws, or NaN when the
    corpus is smaller than ``n_symbols``.
    """
    total = sum(len(s) for s in sequences)
    if total < n_symbols:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    order = list(range(len(sequences)))
    values = []
    for _ in range(draws):
        rng.shuffle(order)
        sample: list[Any] = []
        for index in order:
            sample.extend(sequences[index])
            if len(sample) >= n_symbols:
                break
        values.append(miller_madow_entropy(Counter(sample[:n_symbols])))
    values.sort()
    return statistics.fmean(values), values[int(0.025 * (draws - 1))], values[int(math.ceil(0.975 * (draws - 1)))]


def zipf_slope(sequences: Sequence[Sequence[Any]], max_rank: int = 100) -> float:
    """Least-squares slope of log10 frequency on log10 rank (ranks 1..max_rank, frequency >= 2)."""
    freqs = [c for _, c in unigram_counts(sequences).most_common(max_rank) if c >= 2]
    if len(freqs) < 5:
        return float("nan")
    xs = [math.log10(r) for r in range(1, len(freqs) + 1)]
    ys = [math.log10(f) for f in freqs]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def message_entropy(episodes: list[dict[str, Any]], field: str) -> dict[str, float]:
    """H(m) of whole messages within each seed x round (one pass over the 40 photos)."""
    groups: dict[tuple[int, int], list[str]] = defaultdict(list)
    for e in episodes:
        groups[(e["seed"], e["round"])].append(normalise(message(e, field)[0]))
    values = [plugin_entropy(Counter(msgs)) for msgs in groups.values()]
    distinct = [len(set(msgs)) / len(msgs) for msgs in groups.values()]
    # Messages reused for photos of different categories (ambiguous by construction).
    return {"H_message": statistics.fmean(values), "H_message_min": min(values), "distinct_message_rate": statistics.fmean(distinct), "n_passes": len(values)}


def language_row(texts: Sequence[str], token_ids: Sequence[Sequence[int]] | None, n_boot: int, n_words: int = RAREFY_WORDS, n_tokens: int = RAREFY_TOKENS) -> dict[str, Any]:
    """Word-, character- and (optionally) token-level measures for one corpus."""
    word_seqs = [words(t) for t in texts]
    base = describe(list(texts), word_seqs, None, n_boot)
    row: dict[str, Any] = {}
    rename = {"token": "word", "tokens": "words"}
    for key, value in base.items():
        new = key
        for old, repl in rename.items():
            new = re.sub(rf"(?<![a-z]){old}(?![a-z])", repl, new)
        row[new] = value
    row["vocab_size_words"] = row.pop("vocab_size")
    row["H_word_rarefied"], row["H_word_rarefied_lo"], row["H_word_rarefied_hi"] = rarefied_entropy(word_seqs, n_words)
    row["bits_per_message_word"] = row["H_word_mm"] * row["mean_words"]
    row["zipf_slope_word"] = zipf_slope(word_seqs)
    row["mean_chars"] = statistics.fmean(len(t) for t in texts) if texts else float("nan")
    if token_ids is not None:
        tok = describe(list(texts), [list(t) for t in token_ids], QWEN_VOCAB, n_boot)
        for key in ("mean_tokens", "median_tokens", "vocab_size", "type_token_ratio", "H_token_plugin", "H_token_mm", "H_token_mm_boot_bc", "H_token_mm_ci_low", "H_token_mm_ci_high",
                    "H_token_cond_mm", "redundancy_token_observed", "redundancy_token_full_vocab", "est_bits_per_message_unigram"):
            row[key if key.startswith("H_token") or key.startswith("redundancy_token") else f"token_{key}" if not key.endswith("tokens") else key] = tok[key]
        row["H_token_rarefied"], row["H_token_rarefied_lo"], row["H_token_rarefied_hi"] = rarefied_entropy(token_ids, n_tokens)
        row["bits_per_message_token"] = tok["est_bits_per_message_unigram"]
    return row


def performance(episodes: list[dict[str, Any]]) -> dict[str, float]:
    m = [e["metrics"] for e in episodes]
    return {
        "success": statistics.fmean(float(x["success"]) for x in m),
        "task_score": statistics.fmean(float(x["task_score"]) for x in m),
        "mean_rank": statistics.fmean(float(x["similarity_rank"]) for x in m),
        "category_accuracy": statistics.fmean(float(x["category_accuracy"]) for x in m),
        "truncated_rate": statistics.fmean(float(e["channel"]["truncated"]) for e in episodes),
        "sent_mean_tokens": statistics.fmean(float(e["tx"]["token_count"]) for e in episodes),
        "sent_median_tokens": statistics.median(float(e["tx"]["token_count"]) for e in episodes),
    }


# ------------------------------------------------------------------------ baselines


class QwenTokenizer:
    def __init__(self, path: Path):
        from tokenizers import Tokenizer  # optional dependency

        self._tok = Tokenizer.from_file(str(path))

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids


def alice_words(path: Path = Path("data/reference/carroll-alice.txt")) -> list[str]:
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"^\[.*?\]\s*", "", text)  # title line
    text = re.sub(r"CHAPTER [IVXLC]+\.[^\n]*", " ", text)  # chapter headings
    return re.sub(r"\s+", " ", text).split(" ")


def alice_windows(raw_words: list[str], lengths: Sequence[int], seed: int) -> list[str]:
    """One window of running text per target length (in words, as ``words()`` counts them)."""
    rng = random.Random(seed)
    out = []
    for n in lengths:
        n = max(1, n)
        while True:
            start = rng.randrange(0, len(raw_words) - 4 * n - 1)
            window, count = [], 0
            for token in raw_words[start:]:
                window.append(token)
                count += len(words(token))
                if count >= n:
                    break
            if count == n:
                out.append(" ".join(window))
                break
    return out


def captions() -> list[str]:
    return [item["caption"] for item in json.loads(Path("data/stage2/metadata.json").read_text(encoding="utf-8"))]


# ------------------------------------------------------------------------ analysis


def analyse(n_boot: int, tokenizer: QwenTokenizer | None) -> tuple[list[dict], list[dict], dict[str, Any]]:
    runs_rows, round_rows = [], []
    corpora: dict[str, list[list[str]]] = {}
    raw_alice = alice_words()
    for folder, rid, label in RUNS:
        episodes = load_run(folder)
        if not episodes:
            continue
        seeds = sorted({e["seed"] for e in episodes})
        for field in ("received", "sent"):
            texts, ids = zip(*(message(e, field) for e in episodes))
            row = {"run": rid, "label": label, "field": field, "kind": "agents", "n_seeds": len(seeds), "n_rounds": 1 + max(e["round"] for e in episodes)}
            row.update(language_row(texts, ids, n_boot))
            row.update(message_entropy(episodes, field))
            row.update(performance(episodes))
            runs_rows.append(row)
            if field == "received":
                corpora[rid] = [words(t) for t in texts]
                # English matched to this run: same number of messages, same word lengths.
                lengths = [len(words(t)) for t in texts]
                alice = alice_windows(raw_alice, lengths, seed=int(rid))
                alice_ids = [tokenizer.encode(t) for t in alice] if tokenizer else None
                arow = {"run": rid, "label": f"English (Alice) matched to {rid}", "field": "received", "kind": "alice_matched", "n_seeds": 0, "n_rounds": 0}
                arow.update(language_row(alice, alice_ids, n_boot))
                runs_rows.append(arow)
                if rid == "02":
                    corpora["alice"] = [words(t) for t in alice]
        if rid in ROUND_RUNS:
            for round_index in range(1 + max(e["round"] for e in episodes)):
                members = [e for e in episodes if e["round"] == round_index]
                texts, ids = zip(*(message(e, "received") for e in members))
                word_seqs = [words(t) for t in texts]
                per_seed_vocab = [len(unigram_counts(words(message(e, "received")[0]) for e in members if e["seed"] == s)) for s in seeds]
                row = {"run": rid, "label": label, "round": round_index + 1}
                row.update(language_row(texts, ids, max(n_boot // 5, 100)))
                row["active_vocab_per_seed"] = statistics.fmean(per_seed_vocab)
                row["H_word_rarefied_200"] = rarefied_entropy(word_seqs, 200)[0]
                row.update(message_entropy(members, "received"))
                row.update(performance(members))
                round_rows.append(row)
    caps = captions()
    cap_ids = [tokenizer.encode(t) for t in caps] if tokenizer else None
    crow = {"run": "captions", "label": "English captions (same 40 photos)", "field": "-", "kind": "captions", "n_seeds": 0, "n_rounds": 0}
    crow.update(language_row(caps, cap_ids, n_boot))
    crow["H_message"] = plugin_entropy(Counter(normalise(c) for c in caps))
    runs_rows.append(crow)
    corpora["captions"] = [words(t) for t in caps]
    return runs_rows, round_rows, corpora


# ------------------------------------------------------------------------ output


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    keys: list[str] = []
    for row in rows:
        keys.extend(k for k in row if k not in keys)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _f(value: Any, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def write_markdown(rows: list[dict], round_rows: list[dict], path: Path, has_tokenizer: bool) -> None:
    agents = [r for r in rows if r["kind"] == "agents" and r["field"] == "received"]
    alice = {r["run"]: r for r in rows if r["kind"] == "alice_matched"}
    cap = next(r for r in rows if r["kind"] == "captions")
    lines = [
        "# Stage 2: information-theoretic analysis",
        "",
        f"Generated by `python -m emergent.analysis.stage2_info`. Messages = what crossed the channel (`received`). H_min = log2 40 = {H_MIN:.2f} bits.",
        f"H/word (N={RAREFY_WORDS}) is the Miller-Madow entropy on random samples of exactly {RAREFY_WORDS} words (mean of {RAREFY_DRAWS} draws), so every corpus is compared at the same size.",
        "H/word (all) and H/token use every message: bootstrap bias-corrected Miller-Madow estimate with the 95% basic bootstrap interval (whole messages resampled).",
        "English (Alice) is a sample of running text with the same number of messages and the same word length per message as the run.",
        "",
        "## Entropy and length",
        "",
        "| Run | Condition | Words/msg | H/word (N=400) | English H/word (N=400) | H/word (all) [95% CI] | H(w_t given w_t-1) | Bits/msg (word) | English bits/msg | H/char | Redundancy (word) | Vocab | Zipf slope |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in agents:
        a = alice[r["run"]]
        lines.append(
            f"| {r['run']} | {r['label']} | {_f(r['mean_words'],1)} | {_f(r['H_word_rarefied'])} | {_f(a['H_word_rarefied'])} | {_f(r['H_word_mm_boot_bc'])} [{_f(r['H_word_mm_ci_low'])}, {_f(r['H_word_mm_ci_high'])}] | {_f(r['H_word_cond_mm'])} | "
            f"{_f(r['bits_per_message_word'],1)} | {_f(a['bits_per_message_word'],1)} | {_f(r['H_char_mm'])} | {_f(r['redundancy_word_observed'])} | {r['vocab_size_words']} | {_f(r['zipf_slope_word'])} |"
        )
    lines.append(
        f"| – | {cap['label']} | {_f(cap['mean_words'],1)} | {_f(cap['H_word_rarefied'])} | – | {_f(cap['H_word_mm_boot_bc'])} [{_f(cap['H_word_mm_ci_low'])}, {_f(cap['H_word_mm_ci_high'])}] | {_f(cap['H_word_cond_mm'])} | "
        f"{_f(cap['bits_per_message_word'],1)} | – | {_f(cap['H_char_mm'])} | {_f(cap['redundancy_word_observed'])} | {cap['vocab_size_words']} | {_f(cap['zipf_slope_word'])} |"
    )
    lines += ["", "## Tokens (Qwen tokenizer) and whole messages", "",
              "| Run | Tokens/msg | H/token [95% CI] | H/token (N=500) | English H/token (N=500) | Bits/msg (token) | English bits/msg (token) | Redundancy (151,665 vocab) | H(m) per pass | Distinct msgs |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in agents:
        a = alice[r["run"]]
        lines.append(
            f"| {r['run']} | {_f(r['mean_tokens'],1)} | {_f(r['H_token_mm_boot_bc'])} [{_f(r['H_token_mm_ci_low'])}, {_f(r['H_token_mm_ci_high'])}] | {_f(r['H_token_rarefied'])} | {_f(a.get('H_token_rarefied'))} | "
            f"{_f(r['bits_per_message_token'],1)} | {_f(a.get('bits_per_message_token'),1)} | {_f(r['redundancy_token_full_vocab'])} | {_f(r['H_message'])} | {_f(r['distinct_message_rate'])} |"
        )
    if not has_tokenizer:
        lines += ["", "English token-level columns need the Qwen tokenizer (`--tokenizer`); they are empty in this version."]
    lines += ["", "## Compression (bits per character, header removed)", "", "| Run | gzip | lzma | bz2 | English gzip | English lzma | English bz2 |", "|---|---|---|---|---|---|---|"]
    for r in agents:
        a = alice[r["run"]]
        lines.append(f"| {r['run']} | {_f(r['gzip_bits_per_char_net'])} | {_f(r['lzma_bits_per_char_net'])} | {_f(r['bz2_bits_per_char_net'])} | {_f(a['gzip_bits_per_char_net'])} | {_f(a['lzma_bits_per_char_net'])} | {_f(a['bz2_bits_per_char_net'])} |")
    lines.append(f"| captions | {_f(cap['gzip_bits_per_char_net'])} | {_f(cap['lzma_bits_per_char_net'])} | {_f(cap['bz2_bits_per_char_net'])} | – | – | – |")
    lines += ["", "## Task performance", "", "| Run | Condition | Success | Task score | Mean rank | Right category | Cut by limit | Tx tokens (median) |", "|---|---|---|---|---|---|---|---|"]
    for r in agents:
        lines.append(f"| {r['run']} | {r['label']} | {_f(r['success'],3)} | {_f(r['task_score'],3)} | {_f(r['mean_rank'])} | {_f(r['category_accuracy'])} | {_f(r['truncated_rate'])} | {_f(r['sent_median_tokens'],0)} |")
    lines += ["", "## Per round (runs with 4 passes)", "", "| Run | Round | Success | Words/msg | H/word (N=200) | H/token | Active vocab (per seed) | Bits/msg (word) | H(m) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in round_rows:
        lines.append(f"| {r['run']} | {r['round']} | {_f(r['success'],3)} | {_f(r['mean_words'],1)} | {_f(r['H_word_rarefied_200'])} | {_f(r['H_token_mm'])} | {_f(r['active_vocab_per_seed'],1)} | {_f(r['bits_per_message_word'],1)} | {_f(r['H_message'])} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _style(plt: Any) -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 6,
    })


def plot(rows: list[dict], round_rows: list[dict], corpora: dict[str, list[list[str]]], out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    out.mkdir(parents=True, exist_ok=True)
    agents = [r for r in rows if r["kind"] == "agents" and r["field"] == "received"]
    alice = {r["run"]: r for r in rows if r["kind"] == "alice_matched"}
    cap = next(r for r in rows if r["kind"] == "captions")
    paths = []
    xs = list(range(len(agents)))
    names = [r["run"] for r in agents]

    # 1. Entropy per word and bits per message, agents vs matched English.
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    ax = axes[0]
    w = 0.38
    h = [r["H_word_rarefied"] for r in agents]
    err = [[r["H_word_rarefied"] - r["H_word_rarefied_lo"] for r in agents], [r["H_word_rarefied_hi"] - r["H_word_rarefied"] for r in agents]]
    ax.bar([x - w / 2 - 0.01 for x in xs], h, w, yerr=err, color=SERIES[0], label="Agents", error_kw={"ecolor": INK_2, "lw": 1})
    ha = [alice[n]["H_word_rarefied"] for n in names]
    erra = [[alice[n]["H_word_rarefied"] - alice[n]["H_word_rarefied_lo"] for n in names], [alice[n]["H_word_rarefied_hi"] - alice[n]["H_word_rarefied"] for n in names]]
    ax.bar([x + w / 2 + 0.01 for x in xs], ha, w, yerr=erra, color=SERIES[1], label="English (Alice, matched)", error_kw={"ecolor": INK_2, "lw": 1})
    ax.axhline(cap["H_word_rarefied"], color=SERIES[2], lw=2, ls="--", label="English captions")
    ax.set_xticks(xs, names)
    ax.set_xlabel("Run")
    ax.set_ylabel(f"Bits per word (N = {RAREFY_WORDS} words)")
    ax.set_title("Entropy per word")
    ax.set_ylim(0, max(h + ha) * 1.18)
    ax.legend(loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
    ax = axes[1]
    b = [r["bits_per_message_word"] for r in agents]
    ba = [alice[n]["bits_per_message_word"] for n in names]
    ax.bar([x - w / 2 - 0.01 for x in xs], b, w, color=SERIES[0], label="Agents")
    ax.bar([x + w / 2 + 0.01 for x in xs], ba, w, color=SERIES[1], label="English (Alice, matched)")
    ax.axhline(H_MIN, color=INK, lw=1.2, ls=":", label=f"H_min = log2 40 = {H_MIN:.2f} bits")
    ax.set_yscale("log")
    ax.set_xticks(xs, names)
    ax.set_xlabel("Run")
    ax.set_ylabel("Bits per message (unigram estimate, log scale)")
    ax.set_title("Information per message")
    ax.set_ylim(top=max(b + ba) * 4)
    ax.legend(loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    paths.append(out / "info_entropy_bits.png")
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)

    # 2. Bits per message vs success.
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for r in agents:
        ax.scatter(r["bits_per_message_word"], r["success"], s=46, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5, zorder=3)
        dx, ha = {"13": (-6, "right"), "12": (-6, "right")}.get(r["run"], (6, "left"))
        dy = {"13": 4, "15": 4, "14": -9, "08": -4, "07": 2}.get(r["run"], 3)
        ax.annotate(r["run"], (r["bits_per_message_word"], r["success"]), xytext=(dx, dy), textcoords="offset points", fontsize=8, color=INK, ha=ha)
    ax.axvline(H_MIN, color=INK, lw=1.2, ls=":")
    ax.text(H_MIN, 0.02, " H_min", fontsize=7.5, color=INK, va="bottom")
    ax.axhline(1 / 40, color=INK_2, lw=1, ls="--")
    ax.text(max(r["bits_per_message_word"] for r in agents), 1 / 40, "chance 1/40", fontsize=7.5, color=INK_2, ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("Bits per message (word unigram estimate, log scale)")
    ax.set_ylabel("Success (DINOv2 rank 1)")
    ax.set_title("Shorter messages, lower success")
    fig.tight_layout()
    paths.append(out / "info_bits_vs_success.png")
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)

    # 3. Per round: success, entropy per word, active vocabulary (small multiples).
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    panels = [("success", "Success"), ("H_word_rarefied_200", "Bits per word (N = 200)"), ("active_vocab_per_seed", "Distinct words per pass (per seed)")]
    by_run: dict[str, list[dict]] = defaultdict(list)
    for r in round_rows:
        by_run[r["run"]].append(r)
    for ax, (key, title) in zip(axes, panels):
        for i, run in enumerate(ROUND_RUNS):
            pts = sorted(by_run[run], key=lambda r: r["round"])
            ax.plot([p["round"] for p in pts], [p[key] for p in pts], color=SERIES[i], marker="o", markeredgecolor=SURFACE, markeredgewidth=1.2, label=f"{run}")
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("Round (pass over the 40 photos)")
        ax.set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, [f"Run {l}" for l in labels], loc="lower center", ncol=len(ROUND_RUNS), fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    paths.append(out / "info_rounds.png")
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)

    # 4. Zipf rank-frequency.
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    series = [("02", "02 Baseline", SERIES[0]), ("13", "13 Limit 5 + table + notes", SERIES[3]), ("09", "09 Cost", SERIES[4]), ("alice", "English (Alice, matched to 02)", SERIES[1]), ("captions", "English captions", SERIES[2])]
    for key, label, colour in series:
        counts = sorted(unigram_counts(corpora[key]).values(), reverse=True)
        total = sum(counts)
        ax.loglog(range(1, len(counts) + 1), [c / total for c in counts], color=colour, label=label, lw=2)
    ax.set_xlabel("Rank")
    ax.set_ylabel("Relative frequency")
    ax.set_title("Word rank-frequency (Zipf)")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    paths.append(out / "info_zipf.png")
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)

    # 5. Compression.
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    c = [r["lzma_bits_per_char_net"] for r in agents]
    ca = [alice[n]["lzma_bits_per_char_net"] for n in names]
    ax.bar([x - w / 2 - 0.01 for x in xs], c, w, color=SERIES[0], label="Agents")
    ax.bar([x + w / 2 + 0.01 for x in xs], ca, w, color=SERIES[1], label="English (Alice, matched)")
    ax.set_xticks(xs, names)
    ax.set_xlabel("Run")
    ax.set_ylabel("lzma bits per character")
    ax.set_title("Compressed size")
    ax.legend(fontsize=7.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    ax.set_ylim(0, max(c + ca) * 1.2)
    fig.tight_layout()
    paths.append(out / "info_compression.png")
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=RESULTS / "info_theory")
    parser.add_argument("--figures", type=Path, default=Path("report/figures"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--tokenizer", type=Path, default=None, help="Qwen tokenizer.json for token-level English baselines")
    args = parser.parse_args(argv)
    tokenizer = QwenTokenizer(args.tokenizer) if args.tokenizer else None
    rows, round_rows, corpora = analyse(args.bootstrap, tokenizer)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.out / "runs.csv")
    write_csv(round_rows, args.out / "rounds.csv")
    write_markdown(rows, round_rows, args.out / "README.md", tokenizer is not None)
    for path in plot(rows, round_rows, corpora, args.figures):
        print(path)
    print(args.out / "README.md")


if __name__ == "__main__":
    main()
