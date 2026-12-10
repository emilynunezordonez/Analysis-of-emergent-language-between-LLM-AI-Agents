"""Progress view for debugging communication: task success per episode and success rates per game/condition.

Only task-success scores and error tags. No entropy or language statistics (those
are computed later, from the raw logs).

    python -m emergent.progress --run-dir runs/stage1_mock
    python -m emergent.progress --run-dir runs/stage1_mock --episodes      # also print every episode

Writes ``<run>/progress/episodes.csv`` (one row per episode) and
``<run>/progress/summary.csv`` (one row per game = condition x seed, one per condition,
and one for the whole run). "first half" / "second half" success shows whether a
game improves as it goes.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

EPISODE_FIELDS = ["condition_id", "seed", "episode_index", "round", "image_id", "success", "task_score", "shape_accuracy", "colour_accuracy", "position_accuracy", "size_accuracy",
                  "count_correct", "ssim", "similarity", "similarity_rank", "category_accuracy", "tx_self_score", "rx_self_score", "judge_score",
                  "tx_tokens", "reward", "tx_loop", "rx_valid", "rx_attempts", "evaluator_tags", "coach_tags", "coach_consistent", "tx_message", "reconstruction"]
SUMMARY_FIELDS = ["level", "condition_id", "seed", "n_episodes", "success_rate", "success_first_half", "success_second_half", "success_last_10", "mean_task_score",
                  "rx_valid_rate", "coach_consistency_rate", "coach_inflated", "coach_hallucinated_tags", "top_error_tags",
                  "mean_similarity_rank", "category_rate", "mean_tx_self_score", "mean_rx_self_score", "mean_judge_score",
                  "mean_tx_tokens", "mean_reward", "tx_loops"]


def load_episodes(run_dir: Path) -> list[dict[str, Any]]:
    with (run_dir / "episodes.jsonl").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def episode_row(e: dict[str, Any]) -> dict[str, Any]:
    m = e["metrics"]
    coach = e.get("coach") or {}
    check = coach.get("check") or {}
    return {
        "condition_id": e["condition_id"], "seed": e["seed"], "episode_index": e["episode_index"], "round": e["round"], "image_id": e["image_id"],
        "success": bool(e.get("evaluator", {}).get("success", m.get("exact_match"))), "task_score": round(float(m.get("task_score", m.get("attribute_score", 0.0))), 3),
        **{f"{k}_accuracy": m.get(f"{k}_accuracy") for k in ("shape", "colour", "position", "size")},
        "count_correct": m.get("count_correct"), "ssim": round(m["ssim"], 3) if m.get("ssim") is not None else None,
        "similarity": round(m["similarity"], 4) if m.get("similarity") is not None else None, "similarity_rank": m.get("similarity_rank"),
        "category_accuracy": m.get("category_accuracy"),
        **{f"{col}": ((e.get("agent_scores") or {}).get(role) or {}).get("score") for role, col in (("tx", "tx_self_score"), ("rx", "rx_self_score"), ("judge", "judge_score"))},
        "tx_tokens": e["tx"].get("output_token_count"), "reward": m.get("reward"), "tx_loop": m.get("tx_loop"),
        "rx_valid": e["rx"]["valid"], "rx_attempts": e["rx"]["attempts"],
        "evaluator_tags": ";".join(e.get("evaluator", {}).get("error_tags", [])),
        "coach_tags": ";".join((coach.get("feedback") or {}).get("error_tags", [])) if coach else "",
        "coach_consistent": check.get("consistent") if check.get("available") else None,
        "tx_message": e["tx"]["message"], "reconstruction": e["rx"].get("reconstruction_label", json.dumps(e["rx"]["reconstruction"])),
    }


def _mean(values: Iterable[Any]) -> float | None:
    values = [float(v) for v in values if v is not None]
    return round(sum(values) / len(values), 3) if values else None


def _rate(values: Iterable[Any]) -> float | None:
    values = [bool(v) for v in values if v is not None]
    return round(sum(values) / len(values), 3) if values else None


def summarise(level: str, condition: str, seed: Any, rows: list[dict[str, Any]], episodes: list[dict[str, Any]]) -> dict[str, Any]:
    rows = sorted(rows, key=lambda r: (str(r["condition_id"]), r["seed"], r["episode_index"]))
    half = len(rows) // 2
    tags = Counter(t for r in rows for t in r["evaluator_tags"].split(";") if t and t != "none")
    checks = [(e.get("coach") or {}).get("check") or {} for e in episodes]
    checks = [c for c in checks if c.get("available")]
    return {
        "level": level, "condition_id": condition, "seed": seed, "n_episodes": len(rows),
        "success_rate": _rate(r["success"] for r in rows),
        "success_first_half": _rate(r["success"] for r in rows[:half]) if half else None,
        "success_second_half": _rate(r["success"] for r in rows[half:]) if half else None,
        "success_last_10": _rate(r["success"] for r in rows[-10:]),
        "mean_task_score": round(sum(r["task_score"] for r in rows) / len(rows), 3) if rows else None,
        "rx_valid_rate": _rate(r["rx_valid"] for r in rows),
        "coach_consistency_rate": _rate(c["consistent"] for c in checks) if checks else None,
        "coach_inflated": sum(bool(c.get("inflated")) for c in checks) if checks else None,
        "coach_hallucinated_tags": sum(len(c.get("hallucinated_tags", [])) for c in checks) if checks else None,
        "top_error_tags": ", ".join(f"{t}:{n}" for t, n in tags.most_common(4)),
        "mean_similarity_rank": _mean(r["similarity_rank"] for r in rows), "category_rate": _mean(r["category_accuracy"] for r in rows),
        "mean_tx_self_score": _mean(r["tx_self_score"] for r in rows), "mean_rx_self_score": _mean(r["rx_self_score"] for r in rows),
        "mean_judge_score": _mean(r["judge_score"] for r in rows),
        "mean_tx_tokens": _mean(r["tx_tokens"] for r in rows), "mean_reward": _mean(r["reward"] for r in rows),
        "tx_loops": sum(bool(r["tx_loop"]) for r in rows) if any(r["tx_loop"] is not None for r in rows) else None,
    }


def build(run_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    episodes = load_episodes(run_dir)
    rows = [episode_row(e) for e in episodes]
    games: dict[tuple[str, Any], list[int]] = defaultdict(list)
    conditions: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        games[(row["condition_id"], row["seed"])].append(index)
        conditions[row["condition_id"]].append(index)
    summary = [summarise("game", c, s, [rows[i] for i in idx], [episodes[i] for i in idx]) for (c, s), idx in games.items()]
    if len(games) > len(conditions):
        summary += [summarise("condition", c, "all", [rows[i] for i in idx], [episodes[i] for i in idx]) for c, idx in conditions.items()]
    summary.append(summarise("run", "ALL", "all", rows, episodes))
    return rows, summary


def _write(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _table(rows: list[dict[str, Any]], fields: list[str], widths: dict[str, int] | None = None) -> str:
    widths = widths or {}
    cells = [[("" if r.get(f) is None else str(r.get(f)))[: widths.get(f, 60)] for f in fields] for r in rows]
    size = [max([len(f)] + [len(c[i]) for c in cells]) for i, f in enumerate(fields)]
    line = lambda values: "  ".join(v.ljust(size[i]) for i, v in enumerate(values))
    return "\n".join([line(fields), line(["-" * s for s in size]), *(line(c) for c in cells)])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Per-episode task success and per-run success rates (debugging view).")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--episodes", action="store_true", help="also print one line per episode")
    args = parser.parse_args(argv)
    rows, summary = build(args.run_dir)
    _write(args.run_dir / "progress" / "episodes.csv", EPISODE_FIELDS, rows)
    _write(args.run_dir / "progress" / "summary.csv", SUMMARY_FIELDS, summary)
    manifest = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
    print(f"run {manifest['run_id']}  backend={manifest['model']['backend']}  model={manifest['model']['model_id']}  task={manifest.get('task', {}).get('name', 'shapes')}")
    if manifest["model"]["backend"] == "mock":
        print("WARNING: MOCK backend - scripted behaviour, a pipeline check only, not a result.")
    if args.episodes:
        print()
        print(_table(rows, ["condition_id", "seed", "episode_index", "image_id", "success", "task_score", "evaluator_tags", "coach_tags", "tx_message", "reconstruction"],
                     {"condition_id": 48, "tx_message": 50, "reconstruction": 50}))
    print()
    photos = manifest.get("task", {}).get("name") == "photos"
    extra = ["mean_similarity_rank", "category_rate", "mean_tx_self_score", "mean_rx_self_score", "mean_judge_score", "mean_tx_tokens"] if photos else ["coach_consistency_rate"]
    if any(r.get("mean_reward") is not None for r in summary):
        extra.append("mean_reward")
    if photos and any(r.get("tx_loops") is not None for r in summary):
        extra.append("tx_loops")
    print(_table(summary, ["level", "condition_id", "seed", "n_episodes", "success_rate", "success_first_half", "success_second_half", "mean_task_score", "rx_valid_rate",
                           *extra, "top_error_tags"], {"condition_id": 60}))
    print(f"\nwritten: {args.run_dir / 'progress' / 'episodes.csv'}, {args.run_dir / 'progress' / 'summary.csv'}")


if __name__ == "__main__":
    main()
