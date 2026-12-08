"""Tests for stage 2 (photos, generative reconstruction) and the descriptive statistics (mock backends only)."""

from __future__ import annotations

import csv
import json

from emergent.analysis.descriptive import describe, jaccard, words
from emergent.llm.mock import MockBackend
from emergent.runner.config import load_config
from emergent.runner.run import run_experiment
from emergent.tasks.shapes import generate_shapes


def _read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_words_keep_hyphens_and_apostrophes():
    assert words("Bottom-center, LARGE red car's wheel; 2 doors.") == ["bottom-center", "large", "red", "car's", "wheel", "2", "doors"]
    assert jaccard(["a", "b"], ["b", "c"]) == 1 / 3 and jaccard([], []) is None


def test_descriptive_statistics_on_a_mock_run(tmp_path):
    generate_shapes(tmp_path / "data", count=4, seed=2, max_objects=1)
    cfg = load_config(None, [f"dataset.data_dir={tmp_path / 'data'}", f"experiment.output_dir={tmp_path / 'run'}", "experiment.rounds=2",
                             "experiment.seeds=[0, 1]", "tx.generation.temperature=0.7"])
    run = run_experiment(cfg, MockBackend())
    out = describe([run], tmp_path / "desc")
    messages = _read(out / "messages.csv")
    episodes = [json.loads(line) for line in (run / "episodes.jsonl").read_text().splitlines()]
    assert len(messages) == len(episodes) == 16 and {m["text"] for m in messages} == {"tx"}  # received == tx without a limit: not repeated
    first = {(m["seed"], m["episode_index"]): m for m in messages}
    assert first[("0", "0")]["jaccard_with_previous"] == "" and first[("0", "1")]["jaccard_with_previous"] != ""
    for m in messages:
        assert int(m["words"]) == len(words(m["message"])) and int(m["tokens"]) > 0
    summary = _read(out / "summary.csv")
    pooled = [s for s in summary if s["seed"] == "all"]
    assert len(pooled) == 1 and pooled[0]["n_messages"] == "16"
    assert len([s for s in summary if s["seed"] == "0" and s["round"] != "all"]) == 2
    freqs = [f for f in _read(out / "word_frequencies.csv") if f["seed"] == "all"]
    assert sum(int(f["count"]) for f in freqs) == sum(int(m["words"]) for m in messages)
    assert [int(f["rank"]) for f in freqs] == list(range(1, len(freqs) + 1))
    assert "| group |" in (out / "summary.md").read_text()


def test_descriptive_statistics_include_received_text_when_cut(tmp_path):
    generate_shapes(tmp_path / "data", count=3, seed=2, max_objects=2)
    cfg = load_config(None, [f"dataset.data_dir={tmp_path / 'data'}", f"experiment.output_dir={tmp_path / 'run'}", "channel.token_budgets=[3]"])
    out = describe([run_experiment(cfg, MockBackend())], tmp_path / "desc")
    texts = {m["text"] for m in _read(out / "messages.csv")}
    assert texts == {"tx", "received"}
