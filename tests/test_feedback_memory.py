"""Tests for the Coach, persistent agent memory, task plugins, full logging and the progress view (mock LLM only)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from emergent.agent_memory import AgentMemory, diff_states, parse_memory_json
from emergent.feedback import Coach, EpisodeFeedback, MemoryUpdater, check_against_evaluator, guard_leaks, parse_feedback
from emergent.llm.base import Generation, GenerationConfig
from emergent.llm.mock import MockBackend, MockTokenizer
from emergent.progress import build as build_progress
from emergent.runner.config import load_config
from emergent.runner.run import CSV_FIELDS, run_experiment
from emergent.tasks import build_task
from emergent.tasks.shapes import ShapesTask, generate_shapes

CIRCLE = {"shape": "circle", "colour": "red", "position": "centre", "size": "large"}
TRIANGLE = {"shape": "triangle", "colour": "blue", "position": "upper-left", "size": "small"}
VOCAB = ShapesTask.error_tags_vocabulary


def good_feedback(**overrides):
    data = {
        "assessment": "partial", "error_tags": ["wrong_size"],
        "tx_feedback": {"missed_or_confused": "size missing", "keep": "the order", "suggestions": ["say S/M/L"]},
        "rx_feedback": {"misinterpreted": "you guessed the size", "do_differently": "read literally", "suggestions": []},
        "overall": "close",
    }
    data.update(overrides)
    return json.dumps(data)


class ScriptedBackend:
    model_id = "scripted"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.tokenizer = MockTokenizer()
        self.calls = []

    def generate(self, messages, config, *, task, hints=None):
        self.calls.append((task, messages))
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return Generation(output, 0.0)


# ---------- memory: load / save / prune / snapshots ----------

def test_memory_save_load_roundtrip(tmp_path):
    memory = AgentMemory.load("tx", tmp_path / "tx.json", MockTokenizer(), 100)
    assert memory.is_empty() and memory.version == 0
    memory.replace({"conventions": ["use S/M/L for size", "use S/M/L for size"], "worked": ["codes"], "failed": [], "notes": [""]})
    memory.mark_updated("run", "ep0")
    memory.save()
    again = AgentMemory.load("tx", tmp_path / "tx.json", MockTokenizer(), 100)
    assert again.plain() == {"conventions": ["use S/M/L for size"], "worked": ["codes"], "failed": [], "notes": []}  # deduplicated, empty dropped
    assert again.version == 1 and again.history[-1]["episode_id"] == "ep0"
    assert "use S/M/L" in (tmp_path / "tx.md").read_text()  # human-readable copy
    assert json.loads((tmp_path / "tx.json").read_text())["token_count"] == again.token_count() > 0


def test_memory_replace_keeps_age_of_unchanged_items(tmp_path):
    memory = AgentMemory.load("rx", tmp_path / "rx.json", MockTokenizer(), 100)
    memory.replace({"conventions": ["a"]})
    memory.replace({"conventions": ["a", "b"]})
    ages = {i["text"]: i["added_version"] for i in memory.sections["conventions"]}
    assert ages == {"a": 1, "b": 2} and memory.version == 2


def test_memory_drop_oldest_prunes_under_budget_in_order(tmp_path):
    memory = AgentMemory.load("tx", tmp_path / "tx.json", MockTokenizer(), 1000)
    memory.replace({"conventions": ["keep this rule"], "failed": ["old failure one"], "notes": ["old note"]})
    memory.replace({"conventions": ["keep this rule"], "failed": ["old failure one", "new failure two"], "notes": ["old note"]})
    memory.max_tokens = memory.token_count() - 1
    removed = memory.drop_oldest()
    assert removed[0]["section"] == "notes"  # notes go first
    assert memory.token_count() <= memory.max_tokens
    memory.max_tokens = 1
    memory.drop_oldest()
    assert memory.is_empty() or memory.token_count() <= 1


def test_snapshot_versioning(tmp_path):
    memory = AgentMemory.load("tx", tmp_path / "live" / "tx.json", MockTokenizer(), 100)
    paths = []
    for k in range(3):
        if k != 1:  # episode 1: failed update, version unchanged, snapshot still written
            memory.replace({"conventions": [f"rule {k}"]})
        paths.append(memory.snapshot(tmp_path / "snaps", f"game/ep{k:04d}", f"ep{k:04d}"))
    assert [p.name for p in paths] == ["ep0000_tx_v0001.json", "ep0001_tx_v0001.json", "ep0002_tx_v0002.json"]
    last = json.loads(paths[-1].read_text())
    for key in ("episode_id", "timestamp_utc", "version", "token_count", "content", "rendered"):
        assert key in last
    assert last["content"]["conventions"][0]["text"] == "rule 2" and last["episode_id"] == "game/ep0002"


def test_diff_states():
    tok = MockTokenizer()
    a = AgentMemory("tx", Path("x"), tok)
    before = a.state()
    a.replace({"conventions": ["new rule"]})
    diff = diff_states(before, a.state())
    assert diff["added"] == {"conventions": ["new rule"]} and diff["changed"] and "+- new rule" in diff["unified"]


@pytest.mark.parametrize("data", [[], "notes", {"other": 1}])
def test_parse_memory_json_rejects_malformed(data):
    sections, errors = parse_memory_json(data)
    assert sections is None and errors


def test_parse_memory_json_tolerates_variants():
    sections, errors = parse_memory_json({"conventions": "single string", "worked": [{"text": "as dict"}], "extra": 1})
    assert sections["conventions"] == ["single string"] and sections["worked"] == ["as dict"] and any("extra" in e for e in errors)


# ---------- Coach feedback parsing ----------

def test_parse_feedback_valid_and_fenced():
    parsed = parse_feedback("Here you go:\n```json\n" + good_feedback() + "\n```", VOCAB, "prescriptive")
    assert parsed.ok and parsed.feedback["error_tags"] == ["wrong_size"] and parsed.feedback["tx_feedback"]["suggestions"] == ["say S/M/L"]


@pytest.mark.parametrize("text", [
    "no json at all",
    '{"assessment": "partial", "error_tags": ["wrong_size"',
    good_feedback(assessment="maybe"),
    good_feedback(error_tags=[]),
    good_feedback(error_tags=["totally_made_up"]),
    good_feedback(tx_feedback="just a string"),
    json.dumps({"assessment": "failure", "error_tags": ["wrong_shape"]}),
    "[1, 2, 3]",
])
def test_parse_feedback_malformed(text):
    parsed = parse_feedback(text, VOCAB, "diagnostic")
    assert not parsed.ok and parsed.errors


def test_parse_feedback_normalises_and_strips_suggestions_at_diagnostic():
    parsed = parse_feedback(good_feedback(error_tags=["Wrong Color", "wrong-size", "bogus"]), VOCAB, "diagnostic")
    assert parsed.ok and parsed.feedback["error_tags"] == ["wrong_colour", "wrong_size"]
    assert parsed.feedback["tx_feedback"]["suggestions"] == [] and parsed.stripped_suggestions == {"tx_feedback": ["say S/M/L"]}
    assert any("bogus" in w for w in parsed.warnings)


def test_check_against_evaluator_detects_hallucination_and_inflation():
    feedback = {"assessment": "success", "error_tags": ["wrong_colour", "ambiguous_message"]}
    check = check_against_evaluator(feedback, ["wrong_size"], False, ShapesTask.verifiable_tags)
    assert check["hallucinated_tags"] == ["wrong_colour"] and check["missed_tags"] == ["wrong_size"]
    assert check["inflated"] and not check["consistent"] and check["unverifiable_tags"] == ["ambiguous_message"]
    honest = check_against_evaluator({"assessment": "success", "error_tags": ["none"]}, ["none"], True, ShapesTask.verifiable_tags)
    assert honest["consistent"] and not honest["inflated"]


def test_leak_terms_and_guard():
    from emergent.tasks import Item

    task = ShapesTask()
    item = Item("x", Path("x.png"), "", [TRIANGLE])
    rec = [{**TRIANGLE, "colour": "red", "position": "centre"}]
    terms = task.leak_terms(item, rec, received_message="a small triangle, colour blue")
    assert "blue" not in terms  # it was in the message: quoting it is fine
    assert "upper-left" in terms and "top left" in terms
    out, found = guard_leaks({"misinterpreted": "It was in the Top-Left corner.", "suggestions": ["upper-left!"]}, terms, "redact")
    assert "[redacted]" in out["misinterpreted"] and out["suggestions"] == ["[redacted]!"] and set(found) == {"top-left", "upper-left"}
    flagged, found2 = guard_leaks({"a": "top-left"}, terms, "flag")
    assert flagged["a"] == "top-left" and found2


def _coach_inputs(tmp_path):
    generate_shapes(tmp_path / "d", count=1, seed=1, max_objects=1)
    task = ShapesTask()
    item = task.load({"data_dir": tmp_path / "d"})[0]
    rec = [{**item.target[0], "size": "small" if item.target[0]["size"] != "small" else "large"}]
    image = task.render(rec, (256, 256))
    image.save(tmp_path / "r.png")
    from PIL import Image

    metrics = task.score(Image.open(item.image_path).convert("RGB"), image, item, rec)
    return task, item, rec, metrics


def test_coach_retries_then_falls_back(tmp_path):
    task, item, rec, metrics = _coach_inputs(tmp_path)
    tags = task.error_tags(item, rec, metrics, True)
    backend = ScriptedBackend(["garbage", good_feedback()])
    result = Coach(backend, task, "diagnostic").review(item=item, tx_message="m", received_message="m", reconstruction=rec, rx_valid=True,
                                                         reconstruction_image=tmp_path / "r.png", metrics=metrics, evaluator_tags=tags)
    assert result.parse_ok and result.attempts == 2 and result.check["consistent"] and result.fallback is None
    assert "invalid" in backend.calls[1][1][-1].content and len(backend.calls[0][1][-1].images) == 2  # source + reconstruction shown
    failing = Coach(ScriptedBackend(["x", RuntimeError("OOM"), "{}"]), task, "prescriptive").review(
        item=item, tx_message="m", received_message="m", reconstruction=rec, rx_valid=True, reconstruction_image=tmp_path / "r.png", metrics=metrics, evaluator_tags=tags)
    assert not failing.parse_ok and failing.feedback is None and failing.fallback == "scores_only" and any("OOM" in e for e in failing.errors)
    assert failing.check == {"available": False}


def test_coach_redacts_ground_truth_for_rx(tmp_path):
    task, item, rec, metrics = _coach_inputs(tmp_path)
    true_size = item.target[0]["size"]
    reply = good_feedback(rx_feedback={"misinterpreted": f"the size was really {true_size}", "do_differently": "x", "suggestions": []})
    result = Coach(ScriptedBackend([reply]), task, "diagnostic", rx_sees_ground_truth=False).review(
        item=item, tx_message="a shape", received_message="a shape", reconstruction=rec, rx_valid=True, reconstruction_image=tmp_path / "r.png", metrics=metrics, evaluator_tags=["wrong_size"])
    assert true_size not in result.feedback["rx_feedback"]["misinterpreted"] and true_size in result.leak_terms_found
    allowed = Coach(ScriptedBackend([reply]), task, "diagnostic", rx_sees_ground_truth=True).review(
        item=item, tx_message="a shape", received_message="a shape", reconstruction=rec, rx_valid=True, reconstruction_image=tmp_path / "r.png", metrics=metrics, evaluator_tags=["wrong_size"])
    assert true_size in allowed.feedback["rx_feedback"]["misinterpreted"]


def test_episode_feedback_texts():
    fb = EpisodeFeedback("e", "scores_only", {"success": False, "task_score": 0.75, "size_accuracy": 0.0, "shape_accuracy": 1.0})
    assert "size_accuracy=0.00" in fb.tx_text() and fb.tags() == ["wrong_size"]
    assert EpisodeFeedback("e", "none", {}).tx_text() is None


def test_memory_updater_failure_keeps_notes(tmp_path):
    memory = AgentMemory.load("tx", tmp_path / "tx.json", MockTokenizer(), 100)
    updater = MemoryUpdater("self", ScriptedBackend(["not json", "still not"]), None, GenerationConfig(), max_retries=1)
    result = updater.update("tx", memory, episode_text="You sent x", feedback_text=None, tags=[], success=None, image_path=None)
    assert not result.parse_ok and len(result.raw_outputs) == 2 and result.sections is None
    with pytest.raises(ValueError):
        MemoryUpdater("coach", MockBackend(), None, GenerationConfig())


# ---------- tasks / config ----------

def test_shapes_generator_options(tmp_path):
    records = generate_shapes(tmp_path, count=10, seed=3, min_objects=2, max_objects=3, distinct_positions=True)
    assert all(2 <= len(r.objects) <= 3 and len({o.position for o in r.objects}) == len(r.objects) for r in records)
    assert generate_shapes(tmp_path / "b", count=10, seed=3, min_objects=2, max_objects=3) == records  # deterministic


def test_task_registry(tmp_path):
    assert build_task({"name": "shapes"}).name == "shapes"
    assert build_task({"name": "photos"}).name == "photos"
    with pytest.raises(FileNotFoundError):  # no metadata.json: the dataset must be built first
        build_task({"name": "photos"}).load({"data_dir": str(tmp_path)})
    with pytest.raises(ValueError):
        build_task({"name": "sounds"})


def test_config_legacy_and_singular_keys():
    with pytest.warns(UserWarning):
        cfg = load_config(None, ["memory.enabled=true", "memory.window=3", "feedback.level=diagnostic", "memory.mode=per_run"])
    assert cfg["history"]["enabled"] == [True] and cfg["history"]["window"] == 3 and "enabled" not in cfg["memory"]
    assert cfg["feedback"]["levels"] == ["diagnostic"] and cfg["memory"]["modes"] == ["per_run"]


def test_validation_rejects_coach_updater_without_coach(tmp_path):
    cfg = load_config(None, [f"experiment.output_dir={tmp_path}", "feedback.levels=[scores_only]", "memory.modes=[per_run]", "memory.updater=coach"])
    with pytest.raises(ValueError, match="needs an LLM Coach"):
        run_experiment(cfg, MockBackend())


# ---------- end-to-end: the four conditions, logging schema, persistence ----------

REQUIRED = [
    "run_id", "episode_id", "seed", "episode_seed", "config.model_id", "config.tx_temperature", "config.feedback_level", "config.memory_mode", "config.token_budget",
    "config.dataset", "config.stage", "image_id", "source_label", "source_objects", "source_image_path",
    "tx.prompt_messages", "tx.raw_outputs", "tx.message", "tx.token_ids", "tx.token_count", "tx.char_count", "tx.latency_seconds",
    "channel.sent_message", "channel.received_message", "channel.received_token_ids",
    "rx.prompt_messages", "rx.raw_outputs", "rx.reconstruction", "rx.valid", "rx.errors", "rx.attempts", "rx.retries", "rx.latency_seconds", "rx.reconstruction_path",
    "metrics.success", "metrics.task_score", "evaluator.error_tags", "feedback.level", "coach", "memory.mode", "latency.episode_wall_seconds",
]
MEMORY_REQUIRED = ["before.content", "before.token_count", "after.content", "after.token_count", "after.version", "diff.unified", "snapshot_path", "update.prompt_messages", "update.raw_outputs", "update.parse_ok", "prune_events"]
COACH_REQUIRED = ["prompt_messages", "raw_outputs", "parse_ok", "feedback.error_tags", "feedback.tx_feedback", "feedback.rx_feedback", "check.consistent", "check.hallucinated_tags"]


def _get(record, dotted):
    node = record
    for key in dotted.split("."):
        assert isinstance(node, dict) and key in node, f"missing {dotted}"
        node = node[key]
    return node


def _cfg(tmp_path, *extra):
    generate_shapes(tmp_path / "data", count=5, seed=2, max_objects=2)
    return load_config(None, [
        f"dataset.data_dir={tmp_path / 'data'}", f"experiment.output_dir={tmp_path / 'run'}", f"memory.store_dir={tmp_path / 'store'}",
        "experiment.rounds=2", "backend.mock.tx_omit_rate=0.3", "backend.mock.coach_malformed_rate=0.3", "backend.mock.malformed_rate=0.2", *extra,
    ])


def _episodes(out):
    return [json.loads(line) for line in (out / "episodes.jsonl").read_text().splitlines()]


def test_end_to_end_four_conditions_and_log_schema(tmp_path):
    cfg = _cfg(tmp_path, "feedback.levels=[none, scores_only, diagnostic, prescriptive]", "memory.modes=[none, per_run]", "memory.max_tokens=40", "experiment.seeds=[0, 1]")
    backend = MockBackend(malformed_rate=0.2, tx_omit_rate=0.3, coach_malformed_rate=0.3)
    out = run_experiment(cfg, backend)
    episodes = _episodes(out)
    assert len(episodes) == 4 * 2 * 2 * 5 * 2  # levels x memory modes x seeds x items x rounds
    for e in episodes:
        for key in REQUIRED:
            _get(e, key)
        assert e["tx"]["token_count"] == len(e["tx"]["token_ids"]) and e["tx"]["char_count"] == len(e["tx"]["message"])
        assert Path(e["rx"]["reconstruction_path"]).exists() and Path(e["source_image_path"]).exists()
        assert e["source_image_path"].endswith(f"_{e['image_id']}_source.png") and e["rx"]["reconstruction_path"].endswith(f"_{e['image_id']}_recon.png")
        level, mem = e["condition"]["feedback_level"], e["condition"]["memory_mode"]
        assert (e["coach"] is not None) == (level in ("diagnostic", "prescriptive"))
        if e["coach"] and e["coach"]["parse_ok"]:
            for key in COACH_REQUIRED:
                _get(e["coach"], key)
        if mem != "none":
            for agent in ("tx", "rx"):
                for key in MEMORY_REQUIRED:
                    _get(e["memory"][agent], key)
                assert Path(e["memory"][agent]["snapshot_path"]).exists()
            if e["memory"]["tx"]["before"]["rendered"]:
                assert e["memory"]["tx"]["before"]["rendered"] in e["tx"]["prompt_messages"][-1]["content"]  # memory injected into the prompt actually sent
        if level == "none":
            assert e["tx"]["injected_feedback"] is None and e["rx"]["injected_feedback"] is None
        assert e["feedback"]["rx_true_source"] is None  # rx_sees_ground_truth defaults to false
        if e["episode_index"] > 0 and level != "none":
            assert e["tx"]["injected_feedback"] is not None  # last feedback shown
    # first episode of every game starts with empty per_run memory (reset per game)
    assert all(e["memory"]["tx"]["before"]["version"] == 0 for e in episodes if e["episode_index"] == 0 and e["condition"]["memory_mode"] == "per_run")
    # Coach retried malformed replies and its claims were checked against the evaluator
    coach_eps = [e for e in episodes if e["coach"]]
    assert any(e["coach"]["attempts"] > 1 for e in coach_eps) and all(e["coach"]["check"].get("available") or not e["coach"]["parse_ok"] for e in coach_eps)
    # prune happened (tiny budget) and was logged
    events = [json.loads(line) for line in (out / "memory_events.jsonl").read_text().splitlines()]
    assert any(ev["event"] == "prune" for ev in events) and any(ev["event"] == "reset" for ev in events)
    assert all(e["memory"][a]["after"]["token_count"] <= 40 for e in episodes if e["condition"]["memory_mode"] != "none" for a in ("tx", "rx"))
    # CSV has the flat fields, one row per episode
    rows = list(csv.DictReader((out / "episodes.csv").open()))
    assert len(rows) == len(episodes) and list(rows[0].keys()) == CSV_FIELDS
    # progress view
    _, summary = build_progress(out)
    assert summary[-1]["level"] == "run" and summary[-1]["n_episodes"] == len(episodes) and 0 <= summary[-1]["success_rate"] <= 1
    # reproducible
    cfg2 = {**cfg, "experiment": {**cfg["experiment"], "output_dir": str(tmp_path / "run2")}}
    episodes2 = _episodes(run_experiment(cfg2, MockBackend(malformed_rate=0.2, tx_omit_rate=0.3, coach_malformed_rate=0.3)))
    key = lambda e: (e["episode_id"], e["tx"]["message"], e["rx"]["raw_outputs"], (e["coach"] or {}).get("raw_outputs"), e["memory"].get("tx", {}).get("after", {}).get("content"))
    assert [key(e) for e in episodes] == [key(e) for e in episodes2]


def test_persistent_memory_survives_runs_and_reset(tmp_path):
    cfg = _cfg(tmp_path, "feedback.levels=[scores_only]", "memory.modes=[persistent_across_runs]", "experiment.rounds=1")
    first = _episodes(run_experiment(cfg, MockBackend(tx_omit_rate=0.3)))
    assert first[0]["memory"]["tx"]["before"]["version"] == 0
    last_version = first[-1]["memory"]["tx"]["after"]["version"]
    store = Path(cfg["memory"]["store_dir"]) / "default" / first[0]["condition_id"] / "seed0" / "tx.json"
    assert store.exists() and json.loads(store.read_text())["version"] == last_version
    cfg_again = {**cfg, "experiment": {**cfg["experiment"], "output_dir": str(tmp_path / "run_b")}}
    second = _episodes(run_experiment(cfg_again, MockBackend(tx_omit_rate=0.3)))
    assert second[0]["memory"]["tx"]["before"]["version"] == last_version  # picked up where the last run stopped
    cfg_reset = {**cfg_again, "memory": {**cfg["memory"], "reset": True}, "experiment": {**cfg["experiment"], "output_dir": str(tmp_path / "run_c")}}
    third = _episodes(run_experiment(cfg_reset, MockBackend(tx_omit_rate=0.3)))
    assert third[0]["memory"]["tx"]["before"]["version"] == 0


def test_coach_updater_and_rx_ground_truth(tmp_path):
    cfg = _cfg(tmp_path, "feedback.levels=[prescriptive]", "memory.modes=[per_run]", "memory.updater=coach", "feedback.rx_sees_ground_truth=true", "experiment.rounds=1")
    episodes = _episodes(run_experiment(cfg, MockBackend(tx_omit_rate=0.5)))
    assert all(e["memory"]["tx"]["update"]["updater"] == "coach" for e in episodes)
    assert all(e["feedback"]["rx_true_source"].endswith(e["source_label"]) for e in episodes)
    assert any("The true image contained" in (e["rx"]["injected_feedback"] or "") for e in episodes)


def test_budget_applies_to_message_not_memory(tmp_path):
    cfg = _cfg(tmp_path, "feedback.levels=[prescriptive]", "memory.modes=[per_run]", "channel.token_budgets=[5]", "experiment.rounds=1")
    episodes = _episodes(run_experiment(cfg, MockBackend(tx_omit_rate=0.3)))
    assert all(e["channel"]["received_token_count"] <= 5 for e in episodes)
    assert any(e["memory"]["tx"]["before"]["token_count"] > 5 for e in episodes)  # notes in the prompt are not cut


def test_failures_logged_when_coach_never_parses(tmp_path):
    cfg = _cfg(tmp_path, "feedback.levels=[diagnostic]", "experiment.rounds=1", "coach.max_retries=0")
    coach = ScriptedBackend(["not json"] * 5)
    out = run_experiment(cfg, MockBackend(), coach_backend=coach)
    failures = [json.loads(line) for line in (out / "failures.jsonl").read_text().splitlines()]
    assert len(failures) == 5 and all(f["coach_raw_outputs"] == ["not json"] for f in failures)
    episodes = _episodes(out)
    assert all(e["coach"]["fallback"] == "scores_only" for e in episodes)
    assert all("Evaluator scores" in e["tx"]["injected_feedback"] for e in episodes[1:])  # agents still get the scores


def test_refuses_to_overwrite_existing_run(tmp_path):
    cfg = _cfg(tmp_path, "experiment.rounds=1", "experiment.max_episodes=1")
    out = run_experiment(cfg, MockBackend())
    with pytest.raises(FileExistsError):
        run_experiment(cfg, MockBackend())
    assert len(_episodes(out)) == 1  # the first run's logs are untouched
    again = run_experiment({**cfg, "experiment": {**cfg["experiment"], "overwrite": True}}, MockBackend())
    assert len(_episodes(again)) == 1


def test_parse_feedback_accepts_near_miss_keys():
    reply = good_feedback(tx_feedback={"missed_or_confusing": "position missing", "keep": "the format", "suggestions": []})
    parsed = parse_feedback(reply, VOCAB, "diagnostic")
    assert parsed.ok and parsed.feedback["tx_feedback"]["missed_or_confused"] == "position missing"
    assert any("read as missed_or_confused" in w for w in parsed.warnings)


def test_logs_survive_reopen(tmp_path):
    from emergent.runner.run import RunLogs

    logs = RunLogs(tmp_path)
    logs.episodes.write("a\n")
    logs.flush()
    logs.episodes.write("b\n")
    logs.close()
    assert (tmp_path / "episodes.jsonl").read_text() == "a\nb\n"


def test_wrapped_json_list_is_accepted_by_tx_extractor_and_rx_parser(tmp_path):
    """Qwen2.5-VL-7B answers ``[{"image_id": "1", "objects": [...]}]``; both sides must accept it."""
    from emergent.rx.parsing import parse_reconstruction, unwrap_objects
    from emergent.tx.agents import TemplateTx
    from transmitter.dataset.schema import ImageAttributes

    raw = '```json\n[\n  {\n    "image_id": "1",\n    "objects": [\n      {"shape": "triangle", "colour": "green", "position": "centre", "size": "small"}\n    ]\n  }\n]\n```'
    assert unwrap_objects({"objects": []}) == [] and unwrap_objects([{"shape": "circle"}]) == [{"shape": "circle"}] and unwrap_objects("x") is None
    parsed = parse_reconstruction(raw)
    assert not parsed.errors and parsed.objects[0].shape == "triangle"

    class Wrapped:
        def generate(self, messages, config, task=""):
            return Generation(raw, 0.0)

    image = tmp_path / "image_007.png"
    image.write_bytes(b"")
    truth = ImageAttributes.from_dict({"image_id": "image_007", "objects": [{"shape": "circle", "colour": "red", "position": "centre", "size": "large"}]})
    out = TemplateTx("json", Wrapped(), extractor="backend").transmit(image, truth, token_budget=None, memory=None, generation=GenerationConfig(0.0, 1.0, 64))
    assert out.errors == [] and out.extracted_objects == [{"shape": "triangle", "colour": "green", "position": "centre", "size": "small"}]


def test_size_radii_are_saved_with_the_dataset_and_used_to_render(tmp_path):
    from emergent.tasks.shapes import ShapesTask, check_size_radii, generate_shapes

    radii = {"small": 14, "medium": 32, "large": 60}
    default = generate_shapes(tmp_path / "old", count=6, seed=3, max_objects=1)
    wider = generate_shapes(tmp_path / "new", count=6, seed=3, max_objects=1, size_radii=radii)
    assert [r.to_dict() for r in default] == [r.to_dict() for r in wider]  # same labels, only the pixels differ
    assert json.loads((tmp_path / "new" / "generation_config.json").read_text())["size_radii"] == radii

    task = ShapesTask()
    items = task.load({"data_dir": str(tmp_path / "new"), "generate": {"size_radii": radii}})
    assert task.size_radii == radii
    from PIL import Image
    source = Image.open(items[0].image_path).convert("RGB")
    assert task.render(items[0].target, source.size).tobytes() == source.tobytes()  # perfect reconstruction = identical pixels

    with pytest.warns(UserWarning, match="generated with size_radii"):
        task.load({"data_dir": str(tmp_path / "old"), "generate": {"size_radii": radii}})
    assert task.size_radii == {"small": 22, "medium": 38, "large": 55}
    for bad in ({"small": 30, "medium": 20, "large": 60}, {"small": 10, "medium": 20, "large": 70}, {"small": 10, "large": 20}):
        with pytest.raises(ValueError):
            check_size_radii(bad)


def test_close_truncated_json_only_appends_missing_closers():
    from emergent.rx.parsing import close_truncated_json

    raw = '{"conventions": ["shape", "color"], "worked": ["x"], "failed": ["malformed output"], "notes": ["Ensure all messages are well-formed."]'
    assert json.loads(close_truncated_json(raw))["notes"] == ["Ensure all messages are well-formed."]
    assert close_truncated_json('{"a": [1, 2') == '{"a": [1, 2]}'
    assert close_truncated_json('{"a": "cut in the mid') is None  # inside a string: cannot know the rest
    assert close_truncated_json('{"a": 1}') is None and close_truncated_json("no json") is None
    assert close_truncated_json('{"a": [1}') is None  # mismatched, not truncated


def test_memory_update_accepts_reply_missing_final_brace(tmp_path):
    class Truncating:
        def generate(self, messages, config, task="", hints=None):
            return Generation('{"conventions": ["say size as small/medium/large"], "worked": [], "failed": [], "notes": []', 0.0)

    updater = MemoryUpdater("self", Truncating(), None, GenerationConfig(0.0, 1.0, 64))
    memory = AgentMemory("tx", tmp_path / "tx.json", MockTokenizer(), 400)
    result = updater.update("tx", memory, episode_text="...", feedback_text=None, tags=[], success=False, image_path=None)
    assert result.parse_ok and result.sections["conventions"] == ["say size as small/medium/large"]
    assert len(result.raw_outputs) == 1 and any("closing brackets" in e for e in result.errors)


def _rx_backend(rx_reply, choice_reply):
    class Backend:
        calls: list = []

        def generate(self, messages, config, task="", hints=None):
            self.calls.append((task, messages[-1].content))
            return Generation(rx_reply if task == "rx" else choice_reply, 0.0)
    return Backend()


def test_rx_off_vocabulary_value_is_rechosen_in_a_fresh_chat():
    from emergent.rx.agent import RxAgent

    backend = _rx_backend('{"objects": [{"shape": "triangle", "colour": "red", "position": "bottom-center", "size": "large"}]}', "lower-right.")
    out = RxAgent(backend, max_retries=2).receive("Red triangle, large, bottom center", generation=GenerationConfig(0.0, 1.0, 64))
    assert out.valid and out.fallback == "choice" and out.attempts == 3
    assert out.objects == [{"shape": "triangle", "colour": "red", "position": "lower-right", "size": "large"}]
    choice = out.value_choices[0]
    assert choice["key"] == "position" and choice["value"] == "bottom-center" and choice["chosen"] == "lower-right"
    task, prompt = backend.calls[-1]
    assert task == "rx_choice" and "bottom center" in prompt and "Your reply was invalid" not in prompt  # fresh chat


def test_rx_value_choice_failure_falls_back_and_is_logged():
    from emergent.rx.agent import RxAgent

    backend = _rx_backend('{"objects": [{"shape": "triangle", "colour": "red", "position": "bottom-center", "size": "large"}]}', "bottom-center")
    out = RxAgent(backend, max_retries=1).receive("Red triangle, bottom center", generation=GenerationConfig(0.0, 1.0, 64))
    assert not out.valid and out.fallback == "empty" and out.value_choices[0]["chosen"] is None
    assert any(e.startswith("value choice failed") for e in out.errors)
    # a missing key is not an off-vocabulary problem: no choice step
    backend = _rx_backend('{"objects": [{"shape": "triangle", "colour": "red", "position": "bottom-center"}]}', "lower-left")
    out = RxAgent(backend, max_retries=0).receive("Red triangle", generation=GenerationConfig(0.0, 1.0, 64))
    assert out.value_choices == [] and not out.valid


def test_match_allowed():
    from emergent.rx.parsing import match_allowed

    allowed = ["centre", "upper-left", "upper-right", "lower-left", "lower-right"]
    assert match_allowed("Lower-Right", allowed) == "lower-right"
    assert match_allowed("center", allowed) == "centre"
    assert match_allowed("The closest is upper left.", allowed) == "upper-left"
    assert match_allowed("lower-left or lower-right", allowed) is None and match_allowed("bottom", allowed) is None


def test_outcome_images_reach_the_notes_without_evaluator_words(tmp_path):
    """feedback.outcome_as=image: Tx rewrites its notes looking at the source and Rx's drawing, Rx at the true source.

    No evaluator description ("... @ lower-right") may reach either agent: the language must emerge.
    """
    from emergent.tasks.shapes import objects_label

    cfg = _cfg(tmp_path, "feedback.levels=[scores_only]", "memory.modes=[per_run]", "feedback.tx_sees_reconstruction=true",
               "feedback.rx_sees_ground_truth=true", "feedback.outcome_as=image")
    episodes = _episodes(run_experiment(cfg, MockBackend()))
    assert len(episodes) == 10 and all(e["condition_id"].endswith("__outcome-image") for e in episodes)
    for e in episodes:
        fb = e["feedback"]
        assert fb["outcome_as"] == "image" and fb["rx_true_source"] is None and "receiver rebuilt" not in (fb["shown_next_to_tx"] or "")
        tx_imgs, rx_imgs = fb["outcome_images"]["tx"], fb["outcome_images"]["rx"]
        assert len(tx_imgs) == 2 and "receiver drew" in tx_imgs[1]["caption"] and len(rx_imgs) == 1
        tx_chat = e["memory"]["tx"]["update"]["prompt_messages"]
        rx_chat = e["memory"]["rx"]["update"]["prompt_messages"]
        assert len(tx_chat[1]["images"]) == 2 and len(rx_chat[1]["images"]) == 1  # Rx self-updater normally sees no image
        # Rx's own answer ("You answered: ...") is the only place labels may appear: Rx wrote it itself
        rx_mem_text = "\n".join(line for m in rx_chat for line in m["content"].splitlines() if not line.startswith("You answered:"))
        shown = json.dumps([e["tx"]["prompt_messages"], e["rx"]["prompt_messages"], tx_chat]) + rx_mem_text
        assert "@ " not in shown and objects_label(e["source_objects"]) not in shown


def test_outcome_as_validation_and_text_warning(tmp_path):
    from emergent.runner.run import validate

    with pytest.raises(ValueError, match="outcome_as"):
        validate(load_config(None, ["feedback.outcome_as=pictures"]))
    with pytest.warns(UserWarning, match="evaluator's vocabulary"):
        validate(load_config(None, ["feedback.tx_sees_reconstruction=true"]))
    cfg = load_config("configs/stage1_outcome_qwen.yaml", ["backend.type=mock"])
    validate(cfg)
    assert cfg["experiment"]["rounds"] == 2 and cfg["feedback"]["outcome_as"] == "image"


def test_reflect_every_5_rewrites_notes_once_per_5_episodes_with_all_image_pairs(tmp_path):
    cfg = _cfg(tmp_path, "feedback.levels=[scores_only]", "memory.modes=[per_run]", "feedback.tx_sees_reconstruction=true",
               "feedback.rx_sees_ground_truth=true", "feedback.outcome_as=image", "memory.reflect_every=5", "logging.save_images=0")
    episodes = _episodes(run_experiment(cfg, MockBackend()))
    assert len(episodes) == 10 and all(e["condition_id"].endswith("__outcome-image__reflect-5") for e in episodes)
    for e in episodes:
        reflected = e["episode_index"] in (4, 9)
        for agent, per_episode in (("tx", 2), ("rx", 1)):
            m = e["memory"][agent]
            assert m["reflect_every"] == 5 and m["snapshot_path"]  # a snapshot after every episode, updated or not
            if not reflected:
                assert m["update"] is None and m["deferred"] and m["after"]["version"] == m["before"]["version"]
                continue
            assert len(m["batch_episode_ids"]) == 5 and m["update"]["parse_ok"]
            user = m["update"]["prompt_messages"][1]
            assert len(user["images"]) == 5 * per_episode and len(set(user["images"])) == 5 * per_episode  # every pair kept, none overwritten
            assert "in the last 5 episodes" in user["content"]
            assert f"Image {5 * per_episode}: episode 5" in user["content"]
            assert "@ " not in user["content"].replace("You answered:", "").split("Image 1:")[1]  # no evaluator labels next to the images
    assert episodes[-1]["memory"]["tx"]["after"]["version"] == 2


def test_reflect_every_flushes_the_last_partial_batch_and_default_is_unchanged(tmp_path):
    cfg = _cfg(tmp_path, "feedback.levels=[scores_only]", "memory.modes=[per_run]", "memory.reflect_every=4", "experiment.rounds=1")
    episodes = _episodes(run_experiment(cfg, MockBackend()))  # 5 images: reflections after episodes 4 and 5
    sizes = [len(e["memory"]["tx"]["batch_episode_ids"]) for e in episodes if e["memory"]["tx"]["update"] is not None]
    assert sizes == [4, 1] and episodes[0]["condition_id"].endswith("__reflect-4")
    cfg1 = _cfg(tmp_path / "one", "feedback.levels=[scores_only]", "memory.modes=[per_run]", "experiment.rounds=1")
    one = _episodes(run_experiment(cfg1, MockBackend()))
    assert all(e["memory"]["tx"]["update"] is not None and "reflect_every" not in e["memory"]["tx"] for e in one)
    assert "__reflect" not in one[0]["condition_id"]


def test_free_notes_have_no_headings_no_json_and_keep_the_agents_text(tmp_path):
    class Writer:
        def __init__(self, replies):
            self.replies = list(replies)

        def generate(self, messages, config, task="", hints=None):
            self.messages = messages
            return Generation(self.replies.pop(0), 0.0)

    memory = AgentMemory.load("tx", tmp_path / "tx.json", MockTokenizer(), 400, "free")
    backend = Writer(["   ", "```\nWhen the drawing came back blank,\nmy position word was not one it knew.\n```"])
    updater = MemoryUpdater("self", backend, None, GenerationConfig(0.0, 1.0, 64), max_retries=1, notes_format="free")
    result = updater.update("tx", memory, episode_text="You sent: <<<x>>>", feedback_text=None, tags=[], success=False, image_path=None)
    assert result.parse_ok and len(result.raw_outputs) == 2 and "empty notebook" in result.errors[0]
    prompt = result.prompt_messages[1]["content"]
    for forbidden in ("Conventions", "What worked", "What failed", "JSON", "conventions"):
        assert forbidden not in prompt
    assert "Current notebook:\n(empty)" in prompt and "in your own words and in whatever form" in prompt
    memory.replace(result.sections)
    memory.save()
    assert memory.render() == "When the drawing came back blank,\nmy position word was not one it knew."
    assert "##" not in memory.path.with_suffix(".md").read_text() and json.loads(memory.path.read_text())["notes_format"] == "free"
    again = AgentMemory.load("tx", memory.path, MockTokenizer(), 400, "free")
    assert again.render() == memory.render()
    # over budget: the text is cut from the end, logged as one truncated item
    small = AgentMemory("tx", tmp_path / "s.json", MockTokenizer(), 5, notes_format="free")
    small.replace({"notes": ["one two three four five six seven eight nine ten"]})
    removed = small.drop_oldest()
    assert small.token_count() <= 5 and removed[0]["truncated"] and small.render().startswith("one")


def test_free_notes_end_to_end_condition_and_prompts(tmp_path):
    cfg = _cfg(tmp_path, "feedback.levels=[scores_only]", "memory.modes=[per_run]", "memory.format=free", "memory.reflect_every=5",
               "feedback.tx_sees_reconstruction=true", "feedback.rx_sees_ground_truth=true", "feedback.outcome_as=image")
    episodes = _episodes(run_experiment(cfg, MockBackend()))
    assert all(e["condition_id"].endswith("__outcome-image__reflect-5__notes-free") for e in episodes)
    assert episodes[0]["config"]["memory_format"] == "free"
    for e in episodes:
        for agent in ("tx", "rx"):
            upd = e["memory"][agent]["update"]
            if upd is None:
                continue
            assert upd["parse_ok"] and "Reply with ONLY the new notebook text" in upd["prompt_messages"][1]["content"]
            assert "## " not in e["memory"][agent]["after"]["rendered"]
    tx_prompt = json.dumps(episodes[7]["tx"]["prompt_messages"])
    assert "Your private notes" in tx_prompt and "## Conventions" not in tx_prompt
    with pytest.raises(ValueError, match="memory.format"):
        from emergent.runner.run import validate
        validate(load_config(None, ["memory.format=bullets"]))
