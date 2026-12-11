"""Descriptive statistics of the messages, as tables for further analysis.

These are plain counts and summaries: message length, vocabulary, word frequencies
and repetition between consecutive messages. They are not information-theoretic
measures. The word frequency tables are there so that such measures (entropy, Zipf
fits, ...) can be computed separately.

Texts analysed:

* ``tx``: the message Tx sent (before the channel);
* ``received``: what Rx received; written only when it differs from ``tx`` in some episode (token limit or noise);
* ``rx``: Rx's own text output, when the reconstruction is text (stage 2: the image prompt).

Words are lower-cased runs of letters/digits; hyphenated and apostrophe forms stay one
word ("bottom-center", "car's"). Tokens are the model tokenizer's tokens, as logged.

Outputs (one folder per call, default ``<run_dir>/descriptive/``):

* ``messages.csv``: one row per message;
* ``summary.csv``: one row per group x seed x round, group x seed, and group pooled over
  seeds (``seed``/``round`` = ``all``). A group is a condition id; when several runs hold the
  same condition and seed (e.g. the same test with different models), it is ``<run>:<condition>``;
* ``word_frequencies.csv``: word counts and ranks per group x seed and per group;
* ``summary.md``: the condition-level rows, readable.

Usage::

    python -m emergent.analysis.descriptive results/stage1/04_full_run_v2/stage1_qwen_v2_seed0
    python -m emergent.analysis.descriptive results/stage1/04_full_run_v2/* --out results/stage1/04_full_run_v2/descriptive
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

WORD = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*", re.UNICODE)
SENTENCE_END = re.compile(r"[.!?]+(?:\s|$)")
TEXTS = ("tx", "received", "rx")
TOP_WORDS = 10


def words(text: str) -> list[str]:
    return [w.lower() for w in WORD.findall(text or "")]


def _bigrams(seq: Sequence[str]) -> list[tuple[str, str]]:
    return list(zip(seq, seq[1:]))


def jaccard(a: Iterable[str], b: Iterable[str]) -> float | None:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else None


def _texts(record: dict[str, Any]) -> dict[str, tuple[str, int | None]]:
    """The texts of one episode record, with their logged token counts (None when not logged)."""
    out = {"tx": (record["tx"].get("message") or "", record["tx"].get("token_count")),
           "received": (record["channel"].get("received_message") or "", record["channel"].get("received_token_count"))}
    recon = record["rx"].get("reconstruction")
    if isinstance(recon, str):  # generative task: Rx wrote text (an image prompt)
        out["rx"] = (recon, record["rx"].get("output_token_count"))
    elif isinstance(recon, dict) and isinstance(recon.get("prompt"), str):
        out["rx"] = (recon["prompt"], record["rx"].get("output_token_count"))
    return out


def load_records(run_dirs: Sequence[Path]) -> list[dict[str, Any]]:
    records = []
    for run_dir in run_dirs:
        path = Path(run_dir) / "episodes.jsonl"
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    record["_run_dir"] = str(run_dir)
                    records.append(record)
    return records


def message_rows(records: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """One row per message of the chosen text, with repetition measured against the previous message of the same game."""
    rows = []
    games: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        games[(r["_run_dir"], r["condition_id"], int(r["seed"]))].append(r)
    for (run_dir, cond, seed), episodes in games.items():
        episodes.sort(key=lambda r: int(r["episode_index"]))
        previous: list[str] | None = None
        previous_text: str | None = None
        seen: set[str] = set()
        for r in episodes:
            texts = _texts(r)
            if text not in texts:
                continue
            message, token_count = texts[text]
            ws = words(message)
            bigrams = _bigrams(ws)
            metrics = r.get("metrics") or {}
            rows.append({
                "run": Path(run_dir).name, "condition_id": cond, "seed": seed, "round": int(r["round"]), "episode_index": int(r["episode_index"]),
                "image_id": r["image_id"], "success": bool(r["evaluator"]["success"]), "task_score": metrics.get("task_score"),
                "text": text, "message": message,
                "tokens": token_count, "chars": len(message), "words": len(ws), "unique_words": len(set(ws)),
                "type_token_ratio": round(len(set(ws)) / len(ws), 4) if ws else None,
                "mean_word_length": round(statistics.fmean(len(w) for w in ws), 3) if ws else None,
                "sentences": len(SENTENCE_END.findall(message.strip() + " ")) if message.strip() else 0,
                "lines": len([line for line in message.splitlines() if line.strip()]),
                "digits": sum(c.isdigit() for c in message),
                "punctuation": sum((not c.isalnum()) and (not c.isspace()) for c in message),
                "repeated_bigrams": len(bigrams) - len(set(bigrams)),
                "new_words": len(set(ws) - seen),
                "jaccard_with_previous": None if previous is None else jaccard(ws, previous),
                "identical_to_previous": None if previous_text is None else message.strip() == previous_text.strip(),
            })
            seen |= set(ws)
            previous, previous_text = ws, message
    # a group is a condition pooled over seeds; runs that repeat the same condition and seed (e.g. the
    # same test with different models) are kept apart by qualifying the group with the run name
    runs_per_key: dict[tuple[str, int], set[str]] = defaultdict(set)
    for row in rows:
        runs_per_key[(row["condition_id"], row["seed"])].add(row["run"])
    clash = {cond for (cond, _), runs in runs_per_key.items() if len(runs) > 1}
    for row in rows:
        row["group"] = f"{row['run']}:{row['condition_id']}" if row["condition_id"] in clash else row["condition_id"]
    rows.sort(key=lambda row: (row["run"], row["condition_id"], row["seed"], row["episode_index"]))
    return rows


def _stats(values: list[float], prefix: str) -> dict[str, Any]:
    values = [v for v in values if v is not None]
    if not values:
        return {f"{prefix}_mean": None, f"{prefix}_median": None, f"{prefix}_sd": None, f"{prefix}_min": None, f"{prefix}_max": None}
    return {f"{prefix}_mean": round(statistics.fmean(values), 3), f"{prefix}_median": statistics.median(values),
            f"{prefix}_sd": round(statistics.stdev(values), 3) if len(values) > 1 else 0.0, f"{prefix}_min": min(values), f"{prefix}_max": max(values)}


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(w for row in rows for w in words(row["message"]))
    total = sum(counts.values())
    hapax = sum(1 for c in counts.values() if c == 1)
    overlaps = [row["jaccard_with_previous"] for row in rows if row["jaccard_with_previous"] is not None]
    identical = [row["identical_to_previous"] for row in rows if row["identical_to_previous"] is not None]
    return {
        "n_messages": len(rows),
        "success_rate": round(sum(row["success"] for row in rows) / len(rows), 4) if rows else None,
        **_stats([row["tokens"] for row in rows], "tokens"),
        **_stats([row["words"] for row in rows], "words"),
        **_stats([row["chars"] for row in rows], "chars"),
        "word_tokens_total": total,
        "vocabulary_size": len(counts),
        "type_token_ratio_pooled": round(len(counts) / total, 4) if total else None,
        "hapax_words": hapax,
        "hapax_share_of_vocabulary": round(hapax / len(counts), 4) if counts else None,
        "distinct_messages": len({row["message"].strip() for row in rows}),
        "mean_jaccard_with_previous": round(statistics.fmean(overlaps), 4) if overlaps else None,
        "identical_to_previous_share": round(sum(identical) / len(identical), 4) if identical else None,
        "mean_new_words_per_message": round(statistics.fmean(row["new_words"] for row in rows), 3) if rows else None,
        "top_words": "; ".join(f"{w}:{c}" for w, c in counts.most_common(TOP_WORDS)),
    }


def summary_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Groups: condition x seed x round, condition x seed (all rounds), condition (all seeds and rounds)."""
    out = []
    keyed: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cond, seed, rnd = row["group"], row["seed"], row["round"]
        for key in ((cond, seed, rnd), (cond, seed, "all"), (cond, "all", "all")):
            keyed[(row["text"], *key)].append(row)
    for (text, cond, seed, rnd), group in sorted(keyed.items(), key=lambda kv: tuple(str(k) for k in kv[0])):
        out.append({"text": text, "group": cond, "seed": seed, "round": rnd, **summarise(group)})
    return out


def frequency_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keyed: dict[tuple[Any, ...], Counter] = defaultdict(Counter)
    for row in rows:
        ws = words(row["message"])
        keyed[(row["text"], row["group"], row["seed"])].update(ws)
        keyed[(row["text"], row["group"], "all")].update(ws)
    out = []
    for (text, cond, seed), counts in sorted(keyed.items(), key=lambda kv: tuple(str(k) for k in kv[0])):
        total = sum(counts.values())
        for rank, (word, count) in enumerate(sorted(counts.items(), key=lambda wc: (-wc[1], wc[0])), start=1):
            out.append({"text": text, "group": cond, "seed": seed, "word": word, "count": count, "rank": rank, "frequency": round(count / total, 6)})
    return out


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _markdown(summary: list[dict[str, Any]], run_dirs: Sequence[Path]) -> str:
    lines = ["# Descriptive statistics of the messages", "", "Runs: " + ", ".join(f"`{Path(d).name}`" for d in run_dirs), "",
             "Group level (a condition, pooled over seeds and rounds). Per seed and per round: `summary.csv`. Per message: `messages.csv`. Word counts: `word_frequencies.csv`.", ""]
    cols = [("n_messages", "messages"), ("success_rate", "success"), ("tokens_mean", "tokens (mean)"), ("tokens_median", "tokens (median)"), ("words_mean", "words (mean)"),
            ("vocabulary_size", "vocabulary"), ("type_token_ratio_pooled", "TTR (pooled)"), ("hapax_share_of_vocabulary", "hapax share"),
            ("distinct_messages", "distinct msgs"), ("mean_jaccard_with_previous", "overlap w/ previous"), ("top_words", "top words")]
    for text in TEXTS:
        group = [row for row in summary if row["text"] == text and row["seed"] == "all"]
        if not group:
            continue
        lines += [f"## {text}", "", "| group | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for row in group:
            lines.append(f"| `{row['group']}` | " + " | ".join("" if row[k] is None else str(row[k]) for k, _ in cols) + " |")
        lines.append("")
    return "\n".join(lines)


def describe(run_dirs: Sequence[Path], out_dir: Path) -> Path:
    records = load_records(run_dirs)
    texts = [t for t in TEXTS if t != "received" or any(_texts(r)["received"][0] != _texts(r)["tx"][0] for r in records)]  # same as tx unless cut or noisy
    rows = [row for text in texts for row in message_rows(records, text)]
    summary = summary_rows(rows)
    write_csv(rows, out_dir / "messages.csv")
    write_csv(summary, out_dir / "summary.csv")
    write_csv(frequency_rows(rows), out_dir / "word_frequencies.csv")
    (out_dir / "summary.md").write_text(_markdown(summary, run_dirs), encoding="utf-8")
    return out_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Descriptive statistics of the messages in one or more run folders.")
    parser.add_argument("run_dirs", nargs="+", type=Path, help="run folders containing episodes.jsonl")
    parser.add_argument("--out", type=Path, help="output folder (default: <run_dir>/descriptive for a single run)")
    args = parser.parse_args(argv)
    run_dirs = [d for d in args.run_dirs if (d / "episodes.jsonl").exists()]
    if not run_dirs:
        raise SystemExit("no episodes.jsonl in the given folders")
    if args.out is None and len(run_dirs) > 1:
        raise SystemExit("several runs: give --out")
    out = describe(run_dirs, args.out or run_dirs[0] / "descriptive")
    print(f"Wrote {out}/messages.csv, summary.csv, word_frequencies.csv, summary.md")


if __name__ == "__main__":
    main()
