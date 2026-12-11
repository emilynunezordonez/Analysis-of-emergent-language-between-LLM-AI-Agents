"""Tests for stage 2 (photos, generative reconstruction) and the descriptive statistics (mock backends only)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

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


# ---------------------------------------------------------------- stage 2: photos
from PIL import Image, ImageDraw  # noqa: E402
import pytest  # noqa: E402

from emergent.evaluation.agent_scores import AgentScorer, parse_score  # noqa: E402
from emergent.evaluation.similarity import ColourEmbedder, SimilarityIndex  # noqa: E402
from emergent.imagegen import MockImageGenerator  # noqa: E402
from emergent.runner.run import validate  # noqa: E402
from emergent.tasks.photos import clean_prompt  # noqa: E402

PHOTOS = [("car_a", "car", "red", "street"), ("car_b", "car", "blue", "street"), ("flower_a", "flower", "yellow", "garden"),
          ("flower_b", "flower", "pink", "garden"), ("house_a", "house", "white", "sky"), ("house_b", "house", "brown", "sky")]
_RGB = {"red": (200, 40, 40), "blue": (50, 90, 200), "yellow": (240, 210, 50), "pink": (235, 130, 180), "white": (245, 245, 245), "brown": (130, 85, 50)}


def make_photos(root):
    """A tiny synthetic stand-in for data/stage2 (same layout as scripts/stage2_photos.py writes)."""
    (root / "images").mkdir(parents=True, exist_ok=True)
    records = []
    for image_id, category, colour, setting in PHOTOS:
        im = Image.new("RGB", (512, 512), (110, 160, 220) if setting == "sky" else (120, 120, 120))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 330, 512, 512), fill=(90, 130, 70) if setting == "garden" else (120, 120, 120))
        d.ellipse((150, 150, 362, 362), fill=_RGB[colour])
        im.save(root / "images" / f"{image_id}.jpg", quality=92)
        records.append({"image_id": image_id, "file": f"images/{image_id}.jpg", "category": category, "attributes": {"main_colour": colour, "setting": setting},
                        "caption": f"a {colour} {category} in a {setting}", "checked": True, "source": {"license": "CC0"}})
    (root / "metadata.json").write_text(json.dumps(records), encoding="utf-8")
    return root


def _photo_cfg(tmp_path, *extra):
    make_photos(tmp_path / "photos")
    return load_config(None, ["dataset.name=photos", "dataset.stage=2", f"dataset.data_dir={tmp_path / 'photos'}", f"experiment.output_dir={tmp_path / 'run'}",
                              "evaluation.similarity=[colour]", "evaluation.agent_scores=[tx, rx, judge]", *extra])


def test_clean_prompt_and_parse_score():
    assert clean_prompt('```\nPrompt: "a red car on a street"\n```') == "a red car on a street"
    assert clean_prompt("Image prompt - a  dog\nin snow") == "a dog in snow"
    assert parse_score('{"score": 7, "reason": "close"}')[:2] == (7.0, "close")
    assert parse_score("I'd give it 6/10.")[0] == 6.0
    assert parse_score("between 3 and 5")[0] is None and parse_score('{"score": 14}')[0] is None


def test_similarity_rank_floor_and_category():
    ims = {pid: Image.new("RGB", (64, 64), _RGB[col]) for pid, _, col, _ in PHOTOS}
    index = SimilarityIndex.build([ColourEmbedder()], [(pid, cat, ims[pid]) for pid, cat, _, _ in PHOTOS])
    exact = index.score(ims["car_a"], "car_a")
    assert exact["colour_rank"] == 1 and exact["colour_similarity"] == pytest.approx(1.0) and exact["colour_category_match"]
    wrong = index.score(ims["flower_a"], "car_a")
    assert wrong["colour_rank"] > 1 and wrong["colour_nearest"] == "flower_a" and not wrong["colour_category_match"]
    assert exact["n_candidates"] == 6 and exact["colour_floor"] < exact["colour_similarity"]


def test_mock_generator_is_deterministic_and_reports_truncation():
    gen = MockImageGenerator()
    a, b = gen.generate("a red car", 3, (64, 64)), gen.generate("a red car", 3, (64, 64))
    assert a.image.tobytes() == b.image.tobytes() and not a.truncated
    long = gen.generate("word " * 100, 3, (64, 64))
    assert long.truncated and long.prompt_tokens == 100 and len(long.prompt_used.split()) == 77


def test_photos_end_to_end_with_scores_and_logs(tmp_path):
    cfg = _photo_cfg(tmp_path, "experiment.rounds=2", "experiment.seeds=[0, 1]", "tx.generation.temperature=0.7")
    out = run_experiment(cfg, MockBackend())
    episodes = [json.loads(line) for line in (out / "episodes.jsonl").read_text().splitlines()]
    assert len(episodes) == 2 * 2 * 6
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["task"]["name"] == "photos" and manifest["task_setup"]["n_candidates"] == 6 and manifest["task_setup"]["primary_similarity"] == "colour"
    for e in episodes:
        assert isinstance(e["rx"]["reconstruction"], str) and not e["rx"]["reconstruction"].lower().startswith("prompt")
        m = e["metrics"]
        assert 1 <= m["similarity_rank"] <= 6 and m["success"] == (m["similarity_rank"] == 1) and 0 <= m["task_score"] <= 1
        assert m["prompt_tokens"] > 0 and m["imagegen_seed"] == e["episode_seed"] + 6
        assert set(e["agent_scores"]) == {"tx", "rx", "judge"}
        for role, s in e["agent_scores"].items():
            assert s["parse_ok"] and 0 <= s["score"] <= 10 and len(s["images"]) == 2 and "notebook" not in s["prompt"].lower()
        assert e["agent_scores"]["tx"]["score"] >= e["agent_scores"]["judge"]["score"]  # the mock over-rates its own work
        assert e["source_image_path"].endswith("_source.jpg")
    rows = list(csv.DictReader((out / "episodes.csv").open()))
    assert rows[0]["similarity_rank"] and rows[0]["tx_self_score"] and rows[0]["judge_score"] and rows[0]["prompt_tokens"]
    # same seed, same prompt -> same reconstruction: a second run reproduces every episode
    again = run_experiment({**cfg, "experiment": {**cfg["experiment"], "output_dir": str(tmp_path / "run2")}}, MockBackend())
    second = [json.loads(line) for line in (again / "episodes.jsonl").read_text().splitlines()]
    assert [(e["tx"]["message"], e["rx"]["reconstruction"], e["metrics"]["similarity"]) for e in episodes] == \
           [(e["tx"]["message"], e["rx"]["reconstruction"], e["metrics"]["similarity"]) for e in second]
    desc = describe([out], tmp_path / "desc")
    assert {r["text"] for r in _read(desc / "messages.csv")} == {"tx", "rx"}  # Rx's prompts are text too


def test_photos_outcome_images_show_rx_its_generated_image(tmp_path):
    cfg = _photo_cfg(tmp_path, "feedback.levels=[scores_only]", "memory.modes=[per_run]", "memory.format=free", "memory.reflect_every=3",
                     "feedback.tx_sees_reconstruction=true", "feedback.rx_sees_ground_truth=true", "feedback.outcome_as=image", "logging.save_images=0",
                     "evaluation.agent_scores=[]")
    episodes = [json.loads(line) for line in (run_experiment(cfg, MockBackend()) / "episodes.jsonl").read_text().splitlines()]
    reflected = [e for e in episodes if e["memory"]["rx"]["update"] is not None]
    assert [e["episode_index"] for e in reflected] == [2, 5]
    for e in reflected:
        for agent in ("tx", "rx"):
            user = e["memory"][agent]["update"]["prompt_messages"][1]
            assert len(user["images"]) == 6 and len(set(user["images"])) == 6  # 3 episodes x (source, generated image), none overwritten
            assert "photo" in e["memory"][agent]["update"]["prompt_messages"][0]["content"]
        assert "image generator" in e["memory"]["rx"]["update"]["prompt_messages"][1]["content"]
        assert "shapes, colours, sizes or positions" not in e["memory"]["tx"]["update"]["prompt_messages"][1]["content"]


def test_photos_validation():
    with pytest.raises(ValueError, match="Coach"):
        validate(load_config(None, ["dataset.name=photos", "feedback.levels=[diagnostic]"]))
    with pytest.raises(ValueError, match="agent_scores"):
        validate(load_config(None, ["dataset.name=photos", "evaluation.llm_judge=true"]))
    with pytest.raises(ValueError, match="photos"):
        validate(load_config(None, ["evaluation.agent_scores=[judge]"]))
    with pytest.raises(ValueError, match="unknown roles"):
        validate(load_config(None, ["dataset.name=photos", "evaluation.agent_scores=[coach]"]))


def test_agent_scorer_retries_once_then_gives_none():
    class Bad:
        model_id = "bad"

        def generate(self, messages, config, *, task, hints=None):
            from emergent.llm.base import Generation
            return Generation("no idea", 0.0, 2)

    result = AgentScorer(Bad(), "judge").score(Path("a.jpg"), Path("b.png"))
    assert result["score"] is None and not result["parse_ok"] and len(result["raw_outputs"]) == 2


def test_rx_passthrough_sends_the_message_to_the_generator(tmp_path):
    cfg = _photo_cfg(tmp_path, "rx.mode=passthrough", "evaluation.agent_scores=[judge]")
    episodes = [json.loads(line) for line in (run_experiment(cfg, MockBackend()) / "episodes.jsonl").read_text().splitlines()]
    assert all(e["condition_id"].endswith("__rx-passthrough") for e in episodes)
    for e in episodes:
        assert e["rx"]["attempts"] == 0 and e["rx"]["raw_outputs"] == []
        assert e["rx"]["reconstruction"] == clean_prompt(e["channel"]["received_message"])
    with pytest.raises(ValueError, match="passthrough"):
        validate(load_config(None, ["rx.mode=passthrough"]))


def test_seed_runner_skips_finished_seeds_and_writes_descriptive(tmp_path):
    from emergent.runner.seeds import finished, main as run_seeds

    make_photos(tmp_path / "photos")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"dataset: {{name: photos, stage: 2, data_dir: {tmp_path / 'photos'}}}\nbackend: {{type: mock}}\nevaluation: {{similarity: [colour], agent_scores: [judge]}}\n")
    args = ["--config", str(cfg), "--seeds", "0", "1", "--out-root", str(tmp_path / "out"), "--name", "t"]
    run_seeds(args)
    assert finished(tmp_path / "out" / "t_seed0") and finished(tmp_path / "out" / "t_seed1")
    assert (tmp_path / "out" / "descriptive" / "summary.csv").exists()
    stamp = (tmp_path / "out" / "t_seed0" / "manifest.json").read_text()
    run_seeds(args)  # both finished: nothing is re-run
    assert (tmp_path / "out" / "t_seed0" / "manifest.json").read_text() == stamp


# ---------- fixes after the first stage-2 runs ----------

def test_placeholder_notebook_counts_as_empty(tmp_path):
    from emergent.agent_memory import AgentMemory
    from emergent.feedback.reflection import MemoryUpdater
    from emergent.llm.base import Generation, GenerationConfig
    from emergent.llm.mock import MockTokenizer

    class Writer:
        def __init__(self, replies):
            self.replies = list(replies)

        def generate(self, messages, config, task="", hints=None):
            return Generation(self.replies.pop(0), 0.0)

    memory = AgentMemory.load("tx", tmp_path / "tx.json", MockTokenizer(), 400, "free")
    updater = MemoryUpdater("self", Writer(["Empty", "Name the main subject first."]), None, GenerationConfig(0.0, 1.0, 64), max_retries=1, notes_format="free")
    result = updater.update("tx", memory, episode_text="You sent: <<<x>>>", feedback_text=None, tags=[], success=False, image_path=None)
    assert result.parse_ok and result.sections["notes"] == ["Name the main subject first."]
    assert "empty notebook ('Empty')" in result.errors[0]
    # only placeholders: the update fails instead of storing "Empty"
    updater = MemoryUpdater("self", Writer(["(empty)", "None."]), None, GenerationConfig(0.0, 1.0, 64), max_retries=1, notes_format="free")
    assert not updater.update("tx", memory, episode_text="x", feedback_text=None, tags=[], success=None, image_path=None).parse_ok


def _bare_qwen(**attrs):
    from emergent.llm.qwen import QwenBackend

    backend = object.__new__(QwenBackend)  # no weights: only the image-size logic
    backend.image_options, backend.max_total_pixels = {"min_pixels": 614656}, 2458624
    backend.__dict__.update(attrs)
    return backend


def test_pixel_budget_only_shrinks_calls_with_many_images():
    backend = _bare_qwen()
    assert backend.image_options_for(1) == {"min_pixels": 614656}  # Tx, Rx: unchanged
    assert backend.image_options_for(2) == {"min_pixels": 614656}  # agent scores: unchanged
    assert backend.image_options_for(4) == {"min_pixels": 614656}
    ten = backend.image_options_for(10)  # reflection over 5 episodes with outcome images
    assert ten == {"min_pixels": 245862, "max_pixels": 245862} and 10 * ten["max_pixels"] <= 2458624
    assert backend.image_options_for(2, 0.5) == {"min_pixels": 307328, "max_pixels": 307328}
    assert _bare_qwen(max_total_pixels=None).image_options_for(10) == {"min_pixels": 614656}


def test_out_of_memory_is_retried_with_smaller_images():
    from emergent.llm.base import ChatMessage, Generation, GenerationConfig

    class OOM(Exception):
        pass

    class Cuda:
        OutOfMemoryError = OOM
        emptied = 0

        @classmethod
        def is_available(cls):
            return True

        @classmethod
        def empty_cache(cls):
            cls.emptied += 1

    class Torch:
        OutOfMemoryError = OOM
        cuda = Cuda

    scales = []

    def fake_generate(messages, config, scale):
        scales.append(scale)
        if scale > 0.5:
            raise OOM("CUDA out of memory")
        return Generation("ok", 0.0)

    backend = _bare_qwen(_torch=Torch, _generate=fake_generate)
    images = ChatMessage("user", "look", (Path("a.jpg"), Path("b.jpg")))
    assert backend.generate([images], GenerationConfig(), task="x").text == "ok" and scales == [1.0, 0.5] and Cuda.emptied == 1
    scales.clear()
    try:
        backend.generate([ChatMessage("user", "text only")], GenerationConfig(), task="x")
    except OOM:
        pass
    else:
        raise AssertionError("a text-only call has nothing to shrink and must raise")
    assert scales == [1.0]


def test_agent_scores_every_nth_episode_and_5_token_limit(tmp_path):
    cfg = _photo_cfg(tmp_path, "evaluation.agent_scores=[tx, rx, judge]", "evaluation.agent_score_every=4", "channel.token_budgets=[5]")
    run = run_experiment(cfg, MockBackend())
    episodes = [json.loads(line) for line in (run / "episodes.jsonl").open()]
    assert [bool(e["agent_scores"]) for e in episodes] == [e["episode_index"] % 4 == 0 for e in episodes]
    assert all(e["channel"]["received_token_count"] <= 5 for e in episodes)
    rows = _read(run / "episodes.csv")
    assert all((r["judge_score"] != "") == (int(r["episode_index"]) % 4 == 0) for r in rows)
    assert json.loads((run / "manifest.json").read_text())["config"]["evaluation"]["agent_score_every"] == 4
    assert episodes[0]["config"]["agent_score_every"] == 4
    with pytest.raises(ValueError, match="agent_score_every"):
        validate(load_config(None, ["dataset.name=photos", "evaluation.agent_scores=[judge]", "evaluation.agent_score_every=0"]))


def test_stage2_limit5_configs_load():
    for name in ("control", "notes"):
        cfg = load_config(Path(f"configs/stage2_limit5_{name}_qwen.yaml"), [])
        validate(cfg)
        assert cfg["channel"]["token_budgets"] == [5] and cfg["evaluation"]["agent_score_every"] == 4 and cfg["tx"]["inform_budget"]


def test_token_cost_reward_prompt_and_logs(tmp_path):
    cfg = _photo_cfg(tmp_path, "evaluation.token_cost=0.01")
    run = run_experiment(cfg, MockBackend())
    episodes = [json.loads(line) for line in (run / "episodes.jsonl").open()]
    for e in episodes:
        m = e["metrics"]
        assert m["message_tokens"] == e["channel"]["received_token_count"] > 0  # no limit: everything sent arrives
        assert m["reward"] == round((1 if m["success"] else 0) - 0.01 * m["message_tokens"], 4)
        assert "costs 0.01 points" in e["tx"]["prompt"]
        assert e["condition_id"].endswith("__cost-0.01")
    rows = _read(run / "episodes.csv")
    assert rows[0]["reward"] != "" and rows[0]["message_tokens"] != ""
    for bad in ("-1", "abc"):
        with pytest.raises(ValueError, match="token_cost"):
            validate(load_config(None, ["dataset.name=photos", f"evaluation.token_cost={bad}"]))


def test_no_token_cost_leaves_prompt_and_metrics_alone(tmp_path):
    run = run_experiment(_photo_cfg(tmp_path), MockBackend())
    e = json.loads((run / "episodes.jsonl").open().readline())
    assert "reward" not in e["metrics"] and "costs" not in e["tx"]["prompt"] and "__cost" not in e["condition_id"]


def test_stage2_cost_configs_load():
    for name, rounds in (("control", 1), ("notes", 4)):
        cfg = load_config(Path(f"configs/stage2_cost_{name}_qwen.yaml"), [])
        validate(cfg)
        assert cfg["channel"]["token_budgets"] == [None] and cfg["evaluation"]["token_cost"] == 0.01
        assert cfg["experiment"]["rounds"] == rounds and cfg["evaluation"]["agent_score_every"] == 4


def test_repeating_tail_finds_loops_but_not_prose():
    from emergent.llm.base import repeating_tail

    assert repeating_tail([7] * 16) == 1 and repeating_tail([7] * 15) is None
    assert repeating_tail([1, 2, 3] + [4, 5] * 8) == 2
    assert repeating_tail(list(range(10)) * 3) == 10 and repeating_tail(list(range(10)) * 2) is None
    prose = [101, 7, 33, 9, 7, 52, 33, 7, 9, 101, 18, 7, 33, 64, 9, 7, 2, 33, 7, 9]  # common words recur, but not back to back
    assert repeating_tail(prose) is None


def test_loop_stopper_stops_only_on_a_loop_in_the_new_tokens(monkeypatch):
    import sys
    import types

    from emergent.llm.base import GenerationConfig

    class Criteria:
        pass

    fake_transformers = types.SimpleNamespace(StoppingCriteria=Criteria, StoppingCriteriaList=list)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    class Row(list):
        def __getitem__(self, key):
            out = list.__getitem__(self, key)
            return Row(out) if isinstance(key, slice) else out

        def tolist(self):
            return list(self)

    class Ids(list):
        device = "cpu"

    torch = types.SimpleNamespace(bool="bool", tensor=lambda values, dtype, device: list(values))
    backend = _bare_qwen(_torch=torch)
    (stopper,) = backend._loop_stopper(prompt_length=20)
    looping = Row([5] * 20 + [9, 8] + [3] * 16)  # the prompt repeats too, but only the new tokens count
    fine = Row([5] * 20 + list(range(30)))
    assert stopper(Ids([looping, fine]), None) == [True, False]
    assert stopper(Ids([Row([5] * 36)]), None) == [True] and stopper(Ids([Row([5] * 30)]), None) == [False]
    assert GenerationConfig(stop_loops=True).as_dict()["stop_loops"] is True


def test_score_table_rows_text_and_reflection(tmp_path):
    from emergent.score_table import ScoreTable

    table = ScoreTable(2, 40)
    assert table.tx_text() is None and ScoreTable(0).tx_text() is None
    for i, (msg, ok) in enumerate((("red | car", True), ("x" * 300, False), ("blue bike", False))):
        table.add(episode_index=i, sent=msg, received=msg, reconstruction="a " + msg, tokens=3 + i,
                  metrics={"success": ok, "similarity_rank": 1 if ok else 7, "similarity": 0.5, "reward": (1 if ok else 0) - 0.01 * (3 + i)})
    tx = table.tx_text()
    assert len(table) == 2 and "| 1 |" not in tx and "| 3 | blue bike | 5 | no | 7 of 40 | 0.50 | -0.05 |" in tx
    assert "…[+140 characters]" in tx and "score:" in tx
    assert "| 3 | blue bike | a blue bike | no | 7 of 40 | 0.50 |" in table.rx_text() and "score" not in table.rx_text()
    no_cost = ScoreTable(1, 40)
    no_cost.add(episode_index=0, sent="m", received="m", reconstruction="m", tokens=1, metrics={"success": True, "similarity_rank": 1, "similarity": 0.9})
    assert "score" not in no_cost.tx_text()

    cfg = _photo_cfg(tmp_path, "feedback.levels=[scores_only]", "feedback.recent_table=3", "memory.modes=[per_run]", "memory.reflect_every=5", "memory.format=free",
                     "evaluation.token_cost=0.01", "tx.generation.stop_loops=true")
    run = run_experiment(cfg, MockBackend())
    episodes = [json.loads(line) for line in (run / "episodes.jsonl").open()]
    assert "Your recent messages" not in episodes[0]["tx"]["prompt"]
    assert "Your recent messages" in episodes[4]["tx"]["prompt"] and "Your recent episodes" in episodes[4]["rx"]["prompt"]
    assert [e["memory"]["recent_table"]["rows_at_start"] for e in episodes[:5]] == [0, 1, 2, 3, 3]
    assert episodes[0]["condition_id"].endswith("__cost-0.01__table-3") and episodes[0]["config"]["stop_loops"] == {"tx": True, "rx": False}
    reflection = episodes[4]["memory"]["tx"]["update"]["prompt_messages"][1]["content"]
    assert "Your recent episodes and the evaluator's numbers" in reflection
    assert all(e["metrics"]["tx_loop"] is False for e in episodes)
    assert _read(run / "episodes.csv")[0]["tx_loop"] == "False"


def test_recent_table_validation():
    with pytest.raises(ValueError, match="recent_table"):
        validate(load_config(None, ["dataset.name=photos", "feedback.levels=[scores_only]", "feedback.recent_table=-1"]))
    with pytest.raises(ValueError, match="feedback level other than none"):
        validate(load_config(None, ["dataset.name=photos", "feedback.levels=[none]", "feedback.recent_table=5"]))


def test_stage2_cost_table_configs_load():
    for name, memory in (("table_notes", "per_run"), ("table", "none")):
        cfg = load_config(Path(f"configs/stage2_cost_{name}_qwen.yaml"), [])
        validate(cfg)
        assert cfg["feedback"]["recent_table"] == 10 and cfg["tx"]["generation"]["stop_loops"] and cfg["rx"]["generation"]["stop_loops"]
        assert cfg["experiment"]["rounds"] == 4 and cfg["experiment"]["conditions"][0]["memory_mode"] == memory and cfg["evaluation"]["token_cost"] == 0.01


def test_score_table_shows_what_arrived_when_cut():
    from emergent.score_table import ScoreTable

    table = ScoreTable(3, 40)
    table.add(episode_index=0, sent="Calico cat on stone steps", received="Calico cat on", reconstruction="a cat", tokens=6,
              metrics={"success": True, "similarity_rank": 1, "similarity": 0.7})
    text = table.tx_text()
    assert "what reached the receiver" in text and "| 1 | Calico cat on stone steps | Calico cat on | 6 | yes | 1 of 40 | 0.70 |" in text


def test_detail_within_limit_table_pointer_and_reasoning(tmp_path):
    from emergent.tx.agents import split_reasoning

    assert split_reasoning("THINKING: cats worked\nMESSAGE: <<<Calico cat>>>") == ("cats worked", "Calico cat")
    assert split_reasoning("just a message") == (None, None)
    cfg = _photo_cfg(tmp_path, "channel.token_budgets=[5]", "feedback.levels=[scores_only]", "feedback.recent_table=3", "feedback.table_pointer=true",
                     "memory.modes=[per_run]", "memory.reflect_every=5", "memory.format=free", "tx.detail_within_limit=true", "tx.reason_first=true")
    run = run_experiment(cfg, MockBackend())
    episodes = [json.loads(line) for line in (run / "episodes.jsonl").open()]
    e = episodes[4]
    system = e["tx"]["prompt_messages"][0]["content"]
    assert "as much detail as you can within the limit: only the first 5 tokens" in system and "Reply with the message only" not in system
    prompt = e["tx"]["prompt"]
    assert prompt.index("Your recent messages") > prompt.index("Feedback on your previous message")
    assert "compare the messages in the table that were correct" in prompt and "MESSAGE:" in prompt
    assert "compare the episodes in the table that were correct" in e["rx"]["prompt"]
    assert e["tx"]["reasoning"] and "THINKING" not in e["tx"]["message"] and "MESSAGE" not in e["channel"]["sent_message"]
    assert e["config"]["reason_first"] and e["config"]["table_pointer"] and e["config"]["detail_within_limit"]
    reflection = e["memory"]["tx"]["update"]["prompt_messages"][1]["content"]
    assert "write what the correct messages in the table have in common" in reflection
    plain = _photo_cfg(tmp_path / "plain", "channel.token_budgets=[5]")
    first = json.loads((run_experiment(plain, MockBackend()) / "episodes.jsonl").open().readline())
    assert "Describe the photo with as much detail as you can, so that" in first["tx"]["prompt_messages"][0]["content"] and first["tx"]["reasoning"] is None
    with pytest.raises(ValueError, match="table_pointer"):
        validate(load_config(None, ["dataset.name=photos", "feedback.levels=[scores_only]", "feedback.table_pointer=true"]))


def test_stage2_limit5_table_configs_load():
    for name, reason in (("table", False), ("table_reason", True)):
        cfg = load_config(Path(f"configs/stage2_limit5_{name}_qwen.yaml"), [])
        validate(cfg)
        assert cfg["channel"]["token_budgets"] == [5] and cfg["experiment"]["rounds"] == 4 and cfg["feedback"]["table_pointer"]
        assert cfg["tx"]["detail_within_limit"] and cfg["tx"]["reason_first"] == reason and cfg["feedback"]["recent_table"] == 10


def test_reasoning_without_message_line_is_asked_again_then_falls_back(tmp_path):
    from emergent.llm.base import Generation, GenerationConfig
    from emergent.memory import SharedMemory
    from emergent.tx.agents import LLMFreeTx

    class Scripted:
        def __init__(self, replies):
            self.replies, self.calls = list(replies), []

        def generate(self, messages, config, *, task, hints=None):
            self.calls.append(messages)
            return Generation(self.replies.pop(0), 0.1, 7)

    image = tmp_path / "a.jpg"
    image.write_bytes(b"x")
    tx = LLMFreeTx(Scripted(["I think cats work", "MESSAGE: Calico cat"]), system_prompt="sys", reason_first=True)
    out = tx.transmit(image, None, token_budget=5, memory=SharedMemory(), generation=GenerationConfig())
    assert out.message == "Calico cat" and len(out.raw_outputs) == 2 and out.output_token_count == 14 and "asked again" in out.errors[0]
    tx = LLMFreeTx(Scripted(["still thinking", "Calico\ncat on steps"]), system_prompt="sys", reason_first=True)
    out = tx.transmit(image, None, token_budget=5, memory=SharedMemory(), generation=GenerationConfig())
    assert out.message == "cat on steps" and "last line" in out.errors[-1]


def test_table_shows_partner_column_and_config(tmp_path):
    from emergent.score_table import ScoreTable

    table = ScoreTable(2, 40, show_partner=True)
    table.add(episode_index=0, sent="red car, street", received="red car,", reconstruction="a red sports car", tokens=4,
              metrics={"success": False, "similarity_rank": 3, "similarity": 0.4})
    tx = table.tx_text()
    assert "what the receiver understood" in tx and "| 1 | red car, street | red car, | 4 | a red sports car | no | 3 of 40 | 0.40 |" in tx
    assert "understood" not in table.rx_text() and "understood" not in ScoreTable(2, 40).tx_text() if ScoreTable(2, 40).tx_text() else True
    cfg = load_config(Path("configs/stage2_limit5_table_partner_qwen.yaml"), [])
    validate(cfg)
    assert cfg["feedback"]["table_shows_partner"] and cfg["experiment"]["rounds"] == 4 and cfg["tx"]["detail_within_limit"] and not cfg["tx"]["reason_first"]
    with pytest.raises(ValueError, match="table_shows_partner"):
        validate(load_config(None, ["dataset.name=photos", "feedback.levels=[scores_only]", "feedback.table_shows_partner=true"]))
    run = run_experiment(_photo_cfg(tmp_path, "feedback.levels=[scores_only]", "feedback.recent_table=3", "feedback.table_shows_partner=true"), MockBackend())
    episodes = [json.loads(line) for line in (run / "episodes.jsonl").open()]
    assert "what the receiver understood" in episodes[2]["tx"]["prompt"] and "understood" not in episodes[2]["rx"]["prompt"]
    assert episodes[0]["config"]["table_shows_partner"] is True
