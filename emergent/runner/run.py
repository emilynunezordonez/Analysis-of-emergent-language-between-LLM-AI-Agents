"""Communication loop: for each condition x seed x round x item:
Tx -> channel -> Rx -> render -> score -> (Coach) -> (memory update) -> log.

A *condition* is (tx_mode, token_budget, feedback level, memory mode, history on/off).
A *game* is one condition with one seed. Feedback, the history window and ``per_run``
memory are reset at the start of every game. ``persistent_across_runs`` memory is kept
in ``memory.store_dir`` and continues across runs. An *episode* is one item. Each
episode gets a stable seed derived from (seed, condition, round, item), so any episode
can be reproduced alone.

Outputs in ``experiment.output_dir`` (schema in the README):

* ``manifest.json``: resolved config, model, task, git commit, package versions
* ``episodes.jsonl``: one complete raw record per episode; ``episodes.csv``: the flat fields
* ``failures.jsonl``: episodes with Tx errors, invalid Rx output, Coach or memory-update failures
* ``memory_events.jsonl``: every memory load, reset, update, failed update, prune and leak redaction
* ``memory/<condition>/seed<s>/``: per-run notebooks (``live/``) and per-episode snapshots (``snapshots/``)
* ``images/<condition>/seed<s>/ep0000_<item>_source.png`` and ``..._recon.png``

Usage::

    python -m emergent.runner.run --config configs/stage1_mock.yaml
    python -m emergent.runner.run --config configs/stage1_qwen.yaml --seeds 0 1 2 --output-dir runs/stage1
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
import zlib
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from PIL import Image

from emergent.agent_memory import MEMORY_MODES, PRUNE_STRATEGIES, AgentContext, AgentMemory, diff_states
from emergent.channel import Channel
from emergent.evaluation import LLMJudge
from emergent.evaluation.agent_scores import ROLES as SCORE_ROLES, AgentScorer
from emergent.feedback import FEEDBACK_LEVELS, Coach, EpisodeFeedback, MemoryUpdater, guard_leaks, score_summary, scores_text
from emergent.llm.base import repeating_tail
from emergent.llm import GenerationConfig, LLMBackend, backend_info, build_backend
from emergent.memory import EpisodeRecap, SharedMemory
from emergent.rx import RxAgent
from emergent.score_table import ScoreTable
from emergent.tasks import Item, Task, build_task
from emergent.tx import TX_MODES, build_tx

from .config import load_config

LLM_COACH_LEVELS = ("diagnostic", "prescriptive")
CSV_FIELDS = [
    "run_id", "episode_id", "condition_id", "dataset", "stage", "tx_mode", "token_budget", "feedback_level", "memory_mode", "memory_updater", "history",
    "seed", "round", "episode_index", "image_id", "source_label",
    "tx_message", "tx_token_count", "tx_char_count", "received_message", "received_token_count", "truncated",
    "rx_valid", "rx_attempts", "rx_fallback", "reconstruction_label",
    "success", "task_score", "shape_accuracy", "colour_accuracy", "position_accuracy", "size_accuracy", "count_correct", "ssim", "mse",
    "evaluator_tags", "coach_tags", "coach_assessment", "coach_parse_ok", "coach_hallucinated_tags", "coach_missed_tags", "coach_inflated", "coach_consistent", "coach_leak_terms",
    "tx_memory_version", "tx_memory_tokens", "tx_memory_pruned", "rx_memory_version", "rx_memory_tokens", "rx_memory_pruned",
    "tx_latency", "rx_latency", "coach_latency", "memory_latency", "episode_wall_seconds",
    # stage 2 (photos): similarity of the primary embedder, what the image generator read, and the agents' and judge's 0-10 scores
    "similarity", "similarity_rank", "similarity_floor", "category_accuracy", "rx_output_token_count", "prompt_tokens", "prompt_truncated", "imagegen_seconds",
    "clip_similarity", "clip_rank", "clip_category_match", "dinov2_similarity", "dinov2_rank", "dinov2_category_match", "colour_similarity", "colour_rank", "colour_category_match",
    "tx_self_score", "rx_self_score", "judge_score", "agent_score_seconds", "message_tokens", "reward", "tx_loop",
]


def stable_seed(*parts: Any) -> int:
    """Seed derived from parts; stable across processes, unlike ``hash``."""
    return zlib.crc32("|".join(map(str, parts)).encode("utf-8")) & 0x7FFFFFFF


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def condition_id(mode: str, budget: int | None, history: bool, feedback_level: str = "none", memory_mode: str = "none", outcome: str | None = None,
                 reflect_every: int = 1, notes_format: str = "sections", rx_mode: str = "llm", token_cost: float | None = None,
                 table: int = 0) -> str:
    cid = f"{mode}__budget-{'inf' if budget is None else budget}__fb-{feedback_level}__mem-{memory_mode}"
    return (cid + ("__hist-on" if history else "") + (f"__outcome-{outcome}" if outcome else "")
            + (f"__reflect-{reflect_every}" if reflect_every > 1 and memory_mode != "none" else "")
            + (f"__notes-{notes_format}" if notes_format != "sections" and memory_mode != "none" else "")
            + (f"__rx-{rx_mode}" if rx_mode != "llm" else "") + (f"__cost-{token_cost:g}" if token_cost else "") + (f"__table-{table}" if table else ""))


def _table_window(cfg: dict[str, Any]) -> int:
    """``feedback.recent_table``: how many of its own recent episodes each agent sees with their numbers (0 = off)."""
    return int(cfg["feedback"].get("recent_table") or 0)


def _token_cost(cfg: dict[str, Any]) -> float | None:
    """``evaluation.token_cost``: points per token of Tx's message, subtracted in the score the agents are shown."""
    cost = cfg["evaluation"].get("token_cost")
    return float(cost) if cost else None


def outcome_tag(cfg: dict[str, Any], memory_mode: str) -> str | None:
    """``"image"`` when this condition shows outcomes as images (part of the condition id), else ``None``."""
    fb = cfg["feedback"]
    shown = fb.get("tx_sees_reconstruction") or fb.get("rx_sees_ground_truth")
    return "image" if shown and fb.get("outcome_as", "text") == "image" and memory_mode != "none" else None


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _hardware(backend: Any) -> dict[str, Any]:
    """Where the model actually runs (to explain speed): CUDA availability, GPU name, model device."""
    out: dict[str, Any] = {"model_device": str(getattr(backend, "device", None))}
    try:
        import torch

        out["cuda_available"] = torch.cuda.is_available()
        if out["cuda_available"]:
            out["gpu"] = torch.cuda.get_device_name(0)
            out["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    except ImportError:
        out["cuda_available"] = None
    return out


def _versions() -> dict[str, str]:
    versions = {}
    for package in ("numpy", "pillow", "scikit-image", "scipy", "pyyaml", "matplotlib", "torch", "transformers", "qwen-vl-utils", "accelerate", "bitsandbytes", "diffusers"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return versions


def _generation(section: dict[str, Any], seed: int) -> GenerationConfig:
    return GenerationConfig(float(section.get("temperature", 0.0)), float(section.get("top_p", 1.0)), int(section.get("max_new_tokens", 256)), seed,
                            bool(section.get("stop_loops", False)))


def _relative(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def expand_conditions(cfg: dict[str, Any]) -> list[tuple[str, int | None, str, str, bool]]:
    """(tx_mode, token_budget, feedback_level, memory_mode, history) for every condition.

    Default: the full grid over ``tx.modes x channel.token_budgets x feedback.levels x memory.modes x history.enabled``.
    ``experiment.conditions`` (a list of dicts with any of the keys ``tx_mode``, ``token_budget``, ``feedback_level``,
    ``memory_mode``, ``history``) replaces the grid over the axes it names. Each entry is crossed with the
    configured lists of the axes it leaves out.
    """
    axes = {"tx_mode": cfg["tx"]["modes"], "token_budget": cfg["channel"]["token_budgets"], "feedback_level": cfg["feedback"]["levels"],
            "memory_mode": cfg["memory"]["modes"], "history": cfg["history"]["enabled"]}
    explicit = cfg["experiment"].get("conditions")
    if not explicit:
        return [(m, b, lv, mm, bool(h)) for m, b, lv, mm, h in itertools.product(*axes.values())]
    out = []
    for entry in explicit:
        unknown = set(entry) - set(axes) - {"name"}
        if unknown:
            raise ValueError(f"unknown keys in experiment.conditions entry: {sorted(unknown)}")
        values = [[entry[k]] if k in entry else v for k, v in axes.items()]
        out += [(m, b, lv, mm, bool(h)) for m, b, lv, mm, h in itertools.product(*values)]
    return list(dict.fromkeys(out))


def validate(cfg: dict[str, Any]) -> None:
    conditions = expand_conditions(cfg)
    cfg = {**cfg, "tx": {**cfg["tx"], "modes": sorted({c[0] for c in conditions})}, "feedback": {**cfg["feedback"], "levels": sorted({c[2] for c in conditions})},
           "memory": {**cfg["memory"], "modes": sorted({c[3] for c in conditions})}}
    for mode in cfg["tx"]["modes"]:
        if mode not in TX_MODES:
            raise ValueError(f"unknown tx mode {mode!r}; choose from {TX_MODES}")
    for level in cfg["feedback"]["levels"]:
        if level not in FEEDBACK_LEVELS:
            raise ValueError(f"unknown feedback level {level!r}; choose from {FEEDBACK_LEVELS}")
    for mode in cfg["memory"]["modes"]:
        if mode not in MEMORY_MODES:
            raise ValueError(f"unknown memory mode {mode!r}; choose from {MEMORY_MODES}")
    if cfg["memory"].get("format", "sections") not in ("sections", "free"):
        raise ValueError("memory.format must be 'sections' or 'free'")
    if cfg["memory"]["prune"] not in PRUNE_STRATEGIES:
        raise ValueError(f"memory.prune must be one of {PRUNE_STRATEGIES}")
    if cfg["memory"]["updater"] == "coach":
        bad = sorted({lv for _, _, lv, mm, _ in conditions if mm != "none" and lv not in LLM_COACH_LEVELS})
        if bad:
            raise ValueError(f"memory.updater=coach needs an LLM Coach, i.e. feedback level diagnostic or prescriptive; got {bad}")
    fb = cfg["feedback"]
    if fb.get("outcome_as", "text") not in ("text", "image"):
        raise ValueError("feedback.outcome_as must be 'text' or 'image'")
    if fb.get("tx_sees_reconstruction") or fb.get("rx_sees_ground_truth"):
        if fb.get("outcome_as", "text") == "text":
            warnings.warn("feedback.outcome_as=text shows outcomes in the evaluator's vocabulary (e.g. 'large red circle @ lower-right'), "
                          "which hands the agents the grid's words; use outcome_as=image to keep the language emergent", stacklevel=2)
        elif any(c[3] == "none" for c in conditions):
            warnings.warn("feedback.outcome_as=image shows outcome images only while the notes are rewritten; conditions without memory get no outcome", stacklevel=2)
    if cfg["dataset"].get("name", "shapes") != "shapes" and any(m != "llm_free" for m in cfg["tx"]["modes"]):
        raise ValueError("the template Tx modes (natural_language, json, vector) only exist for the shapes dataset")
    window = fb.get("recent_table", 0)
    if window is None:
        window = 0
    if not isinstance(window, int) or isinstance(window, bool) or window < 0:
        raise ValueError(f"feedback.recent_table must be a whole number >= 0 (rows; 0 = off), not {window!r}")
    if fb.get("table_pointer") and not window:
        raise ValueError("feedback.table_pointer points the agents at the score table; set feedback.recent_table > 0")
    if fb.get("table_shows_partner") and not window:
        raise ValueError("feedback.table_shows_partner adds a column to the score table; set feedback.recent_table > 0")
    if window and any(c[2] == "none" for c in conditions):
        raise ValueError("feedback.recent_table shows the evaluator's numbers, so it needs a feedback level other than none (e.g. scores_only)")
    ev = cfg["evaluation"]
    cost = ev.get("token_cost")
    if cost is not None and (isinstance(cost, bool) or not isinstance(cost, (int, float)) or cost < 0):
        raise ValueError(f"evaluation.token_cost must be a number >= 0 (points per token), not {cost!r}")
    every = ev.get("agent_score_every", 1)
    if not isinstance(every, int) or isinstance(every, bool) or every < 1:
        raise ValueError(f"evaluation.agent_score_every must be a whole number >= 1, not {every!r}")
    bad_roles = sorted(set(ev.get("agent_scores") or []) - set(SCORE_ROLES))
    if bad_roles:
        raise ValueError(f"evaluation.agent_scores: unknown roles {bad_roles}; use {SCORE_ROLES}")
    if cfg["dataset"].get("name", "shapes") == "photos":
        if any(lv in LLM_COACH_LEVELS for lv in cfg["feedback"]["levels"]):
            raise ValueError("the Coach (diagnostic/prescriptive) is a stage-1 contrast condition and is not set up for photos; use none or scores_only")
        if ev.get("llm_judge"):
            raise ValueError("evaluation.llm_judge is the stage-1 shapes judge; for photos use evaluation.agent_scores: [tx, rx, judge]")
    elif ev.get("agent_scores"):
        raise ValueError("evaluation.agent_scores is for the photos task (stage 2); stage 1 uses evaluation.llm_judge")
    rx_mode = cfg["rx"].get("mode", "llm")
    if rx_mode not in ("llm", "passthrough"):
        raise ValueError("rx.mode must be 'llm' or 'passthrough'")
    if rx_mode == "passthrough":
        if cfg["dataset"].get("name", "shapes") != "photos":
            raise ValueError("rx.mode=passthrough (the message is the image prompt) only exists for the photos task")
        if any(c[3] != "none" for c in conditions) or any(h for *_, h in conditions):
            raise ValueError("rx.mode=passthrough is a calibration without an Rx model: use memory.modes=[none] and no history")


def config_summary(cfg: dict[str, Any], task: Task, info: dict[str, Any], *, mode: str, budget: int | None, level: str, memory_mode: str, history: bool) -> dict[str, Any]:
    """The per-episode config fields that matter for analysis (the full config is in the manifest)."""
    return {
        "dataset": task.name, "stage": int(cfg["dataset"].get("stage", task.stage)), "data_dir": cfg["dataset"]["data_dir"],
        "backend": info["backend"], "model_id": info["model_id"], "tokenizer": info["tokenizer"],
        "tx_mode": mode, "tx_temperature": cfg["tx"]["generation"].get("temperature"), "rx_temperature": cfg["rx"]["generation"].get("temperature"),
        "token_budget": budget, "inform_budget": cfg["tx"].get("inform_budget"), "noise": cfg["channel"]["noise"]["name"],
        "feedback_level": level, "show_last_feedback": cfg["feedback"]["show_last"], "rx_sees_ground_truth": cfg["feedback"]["rx_sees_ground_truth"],
        "tx_sees_reconstruction": cfg["feedback"]["tx_sees_reconstruction"], "outcome_as": cfg["feedback"].get("outcome_as", "text"),
        "coach_model_id": (cfg["coach"].get("backend") or {}).get("model_id", info["model_id"]) if level in LLM_COACH_LEVELS else None,
        "memory_mode": memory_mode, "memory_updater": cfg["memory"]["updater"] if memory_mode != "none" else None,
        "memory_format": cfg["memory"].get("format", "sections") if memory_mode != "none" else None,
        "memory_max_tokens": cfg["memory"]["max_tokens"] if memory_mode != "none" else None, "memory_prune": cfg["memory"]["prune"] if memory_mode != "none" else None,
        "history": history,
        "imagegen": (cfg["imagegen"].get("model_id") if cfg["imagegen"].get("type") != "mock" else "mock") if task.name == "photos" else None,
        "similarity": [s if isinstance(s, str) else s.get("name") for s in cfg["evaluation"].get("similarity") or []] if task.name == "photos" else None,
        "agent_scores": list(cfg["evaluation"].get("agent_scores") or []),
        "agent_score_every": int(cfg["evaluation"].get("agent_score_every") or 1),
        "token_cost": _token_cost(cfg),
        "recent_table": _table_window(cfg),
        "table_pointer": bool(cfg["feedback"].get("table_pointer")),
        "table_shows_partner": bool(cfg["feedback"].get("table_shows_partner")),
        "detail_within_limit": bool(cfg["tx"].get("detail_within_limit")),
        "reason_first": bool(cfg["tx"].get("reason_first")),
        "stop_loops": {"tx": bool(cfg["tx"]["generation"].get("stop_loops", False)), "rx": bool(cfg["rx"]["generation"].get("stop_loops", False))},
    }


class RunLogs:
    """Open log files for one run."""

    def __init__(self, out_dir: Path) -> None:
        self.episodes: TextIO = (out_dir / "episodes.jsonl").open("w", encoding="utf-8")
        self.failures: TextIO = (out_dir / "failures.jsonl").open("w", encoding="utf-8")
        self.memory_events: TextIO = (out_dir / "memory_events.jsonl").open("w", encoding="utf-8")
        self._csv_file = (out_dir / "episodes.csv").open("w", encoding="utf-8", newline="")
        self.csv = csv.DictWriter(self._csv_file, fieldnames=CSV_FIELDS, extrasaction="ignore")
        self.csv.writeheader()

    def event(self, **event: Any) -> None:
        self.memory_events.write(json.dumps({"timestamp_utc": _now(), **event}, ensure_ascii=False, default=str) + "\n")
        self.memory_events.flush()  # written at once, so an interrupted run keeps them

    def flush(self) -> None:
        """Close and reopen in append mode: synced mounts (Google Drive on Colab) only upload closed files."""
        for f in (self.episodes, self.failures, self.memory_events, self._csv_file):
            f.close()
        self.episodes = Path(self.episodes.name).open("a", encoding="utf-8")
        self.failures = Path(self.failures.name).open("a", encoding="utf-8")
        self.memory_events = Path(self.memory_events.name).open("a", encoding="utf-8")
        self._csv_file = Path(self._csv_file.name).open("a", encoding="utf-8", newline="")
        self.csv = csv.DictWriter(self._csv_file, fieldnames=CSV_FIELDS, extrasaction="ignore")

    def close(self) -> None:
        for f in (self.episodes, self.failures, self.memory_events, self._csv_file):
            f.close()


def memory_location(cfg: dict[str, Any], out_dir: Path, cond: str, seed: int, memory_mode: str) -> Path:
    if memory_mode == "persistent_across_runs":
        return Path(cfg["memory"]["store_dir"]) / str(cfg["memory"]["namespace"]) / cond / f"seed{seed}"
    return out_dir / "memory" / cond / f"seed{seed}" / "live"


def run_experiment(cfg: dict[str, Any], backend: LLMBackend | None = None, coach_backend: LLMBackend | None = None) -> Path:
    """Run every configured condition and return the output directory."""
    validate(cfg)
    exp = cfg["experiment"]
    out_dir = Path(exp["output_dir"])
    previous = out_dir / "episodes.jsonl"
    if previous.exists() and previous.stat().st_size > 0 and not exp.get("overwrite"):
        raise FileExistsError(f"{out_dir} already holds a run ({previous} is not empty). Use another --output-dir, or --overwrite to replace it.")
    if exp.get("overwrite") and out_dir.exists():
        for name in ("images", "memory", "progress"):  # stale files from the previous run must not mix with the new logs
            shutil.rmtree(out_dir / name, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    task = build_task(cfg["dataset"], cfg["rx"], cfg)
    dataset = task.load(cfg["dataset"])

    backend = backend or build_backend(cfg["backend"])
    info = asdict(backend_info(cfg["backend"], backend))
    needs_coach = any(c[2] in LLM_COACH_LEVELS for c in expand_conditions(cfg))
    if needs_coach and coach_backend is None:
        coach_cfg = cfg["coach"].get("backend")
        coach_backend = build_backend({**cfg["backend"], **coach_cfg}) if coach_cfg else backend
    judge = None
    if cfg["evaluation"].get("llm_judge"):
        judge_model = cfg["evaluation"].get("judge_model_id")
        judge = LLMJudge(build_backend({**cfg["backend"], "model_id": judge_model}) if judge_model else backend)
    scorers: dict[str, AgentScorer] = {}
    roles = list(dict.fromkeys(cfg["evaluation"].get("agent_scores") or []))
    if roles:
        judge_model = cfg["evaluation"].get("judge_model_id")
        judge_backend = build_backend({**cfg["backend"], "model_id": judge_model}) if judge_model and "judge" in roles else backend
        gen = GenerationConfig(0.0, 1.0, int(cfg["evaluation"].get("agent_score_max_new_tokens", 96)), None)
        scorers = {role: AgentScorer(judge_backend if role == "judge" else backend, role, gen) for role in roles}
    run_id = f"{exp['name']}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    conditions = expand_conditions(cfg)
    manifest = {
        "run_id": run_id,
        "started_utc": _now(),
        "config": cfg,
        "model": info,
        "coach_model": coach_backend.model_id if coach_backend is not None else None,
        "task": {"name": task.name, "stage": int(cfg["dataset"].get("stage", task.stage)), "error_tags": list(task.error_tags_vocabulary), "verifiable_tags": list(task.verifiable_tags)},
        "judge": judge.name if judge else None,
        "agent_scores": {role: sc.backend.model_id for role, sc in scorers.items()},
        "task_setup": task.describe_setup() if hasattr(task, "describe_setup") else None,
        "dataset": {"data_dir": _relative(Path(cfg["dataset"]["data_dir"])), "n_items": len(dataset), "item_ids": [i.item_id for i in dataset]},
        "conditions": [condition_id(m, b, bool(h), lv, mm, outcome_tag(cfg, mm), int(cfg["memory"].get("reflect_every", 1)), cfg["memory"].get("format", "sections"),
                                    cfg["rx"].get("mode", "llm"), _token_cost(cfg), _table_window(cfg)) for m, b, lv, mm, h in conditions],
        "git_commit": _git_commit(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": _versions(),
        "hardware": _hardware(backend),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    save_images = int(cfg["logging"].get("save_images", -1))
    tmp_dir = Path(tempfile.mkdtemp(prefix="emergent-"))
    per_game = int(exp["rounds"]) * len(dataset)
    if exp.get("max_episodes") is not None:
        per_game = min(per_game, int(exp["max_episodes"]))
    n_total = len(conditions) * len(exp["seeds"]) * per_game
    print(f"{n_total} episodes to run ({len(conditions)} conditions x {len(exp['seeds'])} seeds x {per_game}); hardware: {manifest['hardware']}", flush=True)
    logs = RunLogs(out_dir)
    n_written = 0
    try:
        for mode, budget, level, memory_mode, history_on in conditions:
            cond = condition_id(mode, budget, bool(history_on), level, memory_mode, outcome_tag(cfg, memory_mode), int(cfg["memory"].get("reflect_every", 1)), cfg["memory"].get("format", "sections"),
                                cfg["rx"].get("mode", "llm"), _token_cost(cfg), _table_window(cfg))
            tx = build_tx(mode, backend, cfg["tx"], task.tx_system_prompt(), _token_cost(cfg))
            rx = RxAgent(backend, int(cfg["rx"]["max_retries"]), int(cfg["rx"]["max_objects"]), task=task, mode=cfg["rx"].get("mode", "llm"))
            channel = Channel(backend.tokenizer, budget, cfg["channel"]["noise"]["name"], cfg["channel"]["noise"].get("params"))
            fb_cfg, coach_cfg, mem_cfg = cfg["feedback"], cfg["coach"], cfg["memory"]
            coach = None
            if level in LLM_COACH_LEVELS:
                coach = Coach(coach_backend, task, level, rx_sees_ground_truth=bool(fb_cfg["rx_sees_ground_truth"]), sees_ground_truth_label=bool(coach_cfg["sees_ground_truth_label"]),
                              max_retries=int(coach_cfg["max_retries"]), generation=_generation(coach_cfg["generation"], 0), leak_policy=coach_cfg["leak_policy"])
            updater = None
            if memory_mode != "none":
                updater = MemoryUpdater(mem_cfg["updater"], backend, coach_backend, _generation(mem_cfg["generation"], 0), int(mem_cfg["max_retries"]),
                                        bool(fb_cfg["rx_sees_ground_truth"]), mem_cfg["prune"], mem_cfg.get("format", "sections"), getattr(task, "memory_text", None))
            summary = config_summary(cfg, task, info, mode=mode, budget=budget, level=level, memory_mode=memory_mode, history=bool(history_on))
            for seed in exp["seeds"]:
                seed = int(seed)
                seed_everything(seed)
                history = SharedMemory(bool(history_on), int(cfg["history"]["window"]), cfg["history"]["tx_feedback"], cfg["history"]["rx_feedback"])
                table = ScoreTable(_table_window(cfg), len(dataset) if cfg["dataset"].get("name") == "photos" else None,
                                   show_partner=bool(cfg["feedback"].get("table_shows_partner")))
                game_dir = out_dir / "memory" / cond / f"seed{seed}"
                live_dir = memory_location(cfg, out_dir, cond, seed, memory_mode)
                if memory_mode != "none":
                    if memory_mode == "per_run" or mem_cfg.get("reset"):
                        for agent in ("tx", "rx"):
                            existed = (live_dir / f"{agent}.json").exists()
                            for suffix in (".json", ".md"):
                                (live_dir / f"{agent}{suffix}").unlink(missing_ok=True)
                            logs.event(event="reset", run_id=run_id, condition_id=cond, seed=seed, agent=agent, path=_relative(live_dir / f"{agent}.json"), existed=existed, reason=memory_mode if memory_mode == "per_run" else "memory.reset")
                    for agent in ("tx", "rx"):
                        start_mem = AgentMemory.load(agent, live_dir / f"{agent}.json", backend.tokenizer, int(mem_cfg["max_tokens"]), mem_cfg.get("format", "sections"))
                        logs.event(event="load", run_id=run_id, condition_id=cond, seed=seed, agent=agent, path=_relative(start_mem.path), version=start_mem.version, token_count=start_mem.token_count())
                order_rng = random.Random(stable_seed(seed, cond, "order"))
                last_feedback: EpisodeFeedback | None = None
                reflect_buffer: dict[str, list[dict[str, Any]]] = {"tx": [], "rx": []}  # episodes waiting for the next reflection
                reflect_every = max(1, int(cfg["memory"].get("reflect_every", 1)))
                episode_index = 0
                for round_index in range(int(exp["rounds"])):
                    items = list(dataset)
                    if exp.get("shuffle", True):
                        order_rng.shuffle(items)
                    for item in items:
                        if exp.get("max_episodes") is not None and episode_index >= int(exp["max_episodes"]):
                            break
                        image_dir = out_dir / "images" / cond / f"seed{seed}" if (save_images < 0 or episode_index < save_images) else None
                        record, last_feedback = run_episode(
                            run_id=run_id, cond=cond, mode=mode, budget=budget, level=level, memory_mode=memory_mode, seed=seed, round_index=round_index, episode_index=episode_index,
                            item=item, task=task, tx=tx, rx=rx, channel=channel, history=history, table=table, coach=coach, updater=updater, last_feedback=last_feedback, judge=judge, scorers=scorers,
                            cfg=cfg, info=info, summary=summary, image_dir=image_dir, tmp_dir=tmp_dir, live_dir=live_dir, snapshot_dir=game_dir / "snapshots", logs=logs, tokenizer=backend.tokenizer,
                            reflect_buffer=reflect_buffer, reflect_now=(episode_index + 1) % reflect_every == 0 or episode_index == per_game - 1,
                        )
                        logs.episodes.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                        logs.csv.writerow(flatten(record))
                        failure = failure_entry(record)
                        if failure:
                            logs.failures.write(json.dumps(failure, ensure_ascii=False, default=str) + "\n")
                        logs.flush()
                        episode_index += 1
                        n_written += 1
                        lat = record["latency"]
                        print(f"[{n_written}/{n_total}] {cond} seed{seed} ep{record['episode_index']:04d} {item.item_id}: success={record['evaluator']['success']} "
                              f"task_score={record['evaluator']['task_score']:.2f} | tx {lat['tx_seconds']:.0f}s rx {lat['rx_seconds']:.0f}s coach {lat['coach_seconds']:.0f}s "
                              f"memory {lat['memory_update_wall_seconds']:.0f}s total {lat['episode_wall_seconds']:.0f}s", flush=True)
            print(f"[{cond}] done ({n_written} episodes so far)", flush=True)
    finally:
        logs.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)
    manifest["finished_utc"] = _now()
    manifest["n_episodes"] = n_written
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return out_dir


def _update_memory(agent: str, *, memory: AgentMemory, updater: MemoryUpdater, feedback: EpisodeFeedback, level: str, episode_text: str, coach_view: str,
                   item: Item, task: Task, reconstruction: Any, received: str, rx_sees_ground_truth: bool, leak_policy: str, seed: int,
                   run_id: str, episode_id: str, cond: str, logs: RunLogs, outcome_images: list[tuple[Path, str]] | None = None) -> dict[str, Any]:
    """Reflect/update, guard Rx notes against leaks, prune if over budget. Returns the log entry for this agent."""
    feedback_text = feedback.tx_text() if agent == "tx" else feedback.rx_text()
    tags = feedback.tags() if level != "none" else []
    success = bool(feedback.scores.get("success")) if level != "none" else None
    result = updater.update(agent, memory, episode_text=episode_text, feedback_text=feedback_text, tags=tags, success=success,
                            image_path=item.image_path, coach_view=coach_view, seed=seed, outcome_images=outcome_images or ())
    entry: dict[str, Any] = {"update": result.as_log(), "leak_terms_found": [], "prune_events": []}
    base = {"run_id": run_id, "condition_id": cond, "episode_id": episode_id, "agent": agent}
    if result.parse_ok and result.sections is not None:
        sections = result.sections
        if agent == "rx" and not rx_sees_ground_truth and updater.updater == "coach":
            terms = task.leak_terms(item, reconstruction, received)
            sections, found = guard_leaks(sections, terms, leak_policy)
            entry["leak_terms_found"] = found
            if found:
                logs.event(event="leak_redacted" if leak_policy == "redact" else "leak_flagged", **base, terms=found)
        version_before = memory.version
        memory.replace(sections)
        logs.event(event="update", **base, updater=updater.updater, version_before=version_before, version_after=memory.version, token_count=memory.token_count())
    else:
        logs.event(event="update_failed", **base, updater=updater.updater, errors=result.errors, raw_outputs=result.raw_outputs, version=memory.version)
        _warn_failed_update(agent, base, result.errors)
    if memory.token_count() > memory.max_tokens:
        entry["prune_events"] = prune(memory, updater, agent, seed, base, logs)
    return entry


def _update_memory_batch(agent: str, *, memory: AgentMemory, updater: MemoryUpdater, episodes: list[dict[str, Any]], task: Task, rx_sees_ground_truth: bool,
                         leak_policy: str, seed: int, run_id: str, episode_id: str, cond: str, logs: RunLogs, table_text: str | None = None, table_pointer: bool = False) -> dict[str, Any]:
    """One reflection over several buffered episodes (``memory.reflect_every`` > 1); same guard, logging and pruning as ``_update_memory``."""
    plain = [{k: v for k, v in ep.items() if k not in ("item", "reconstruction", "received")} for ep in episodes]
    result = updater.update_batch(agent, memory, plain, seed=seed, table_text=table_text, table_pointer=table_pointer)
    entry: dict[str, Any] = {"update": result.as_log(), "batch_episode_ids": [ep["episode_id"] for ep in episodes], "leak_terms_found": [], "prune_events": []}
    base = {"run_id": run_id, "condition_id": cond, "episode_id": episode_id, "agent": agent}
    if result.parse_ok and result.sections is not None:
        sections = result.sections
        if agent == "rx" and not rx_sees_ground_truth and updater.updater == "coach":
            terms = sorted({t for ep in episodes for t in task.leak_terms(ep["item"], ep["reconstruction"], ep["received"])})
            sections, found = guard_leaks(sections, terms, leak_policy)
            entry["leak_terms_found"] = found
            if found:
                logs.event(event="leak_redacted" if leak_policy == "redact" else "leak_flagged", **base, terms=found)
        version_before = memory.version
        memory.replace(sections)
        logs.event(event="update", **base, updater=updater.updater, version_before=version_before, version_after=memory.version, token_count=memory.token_count(),
                   batch_episode_ids=entry["batch_episode_ids"])
    else:
        logs.event(event="update_failed", **base, updater=updater.updater, errors=result.errors, raw_outputs=result.raw_outputs, version=memory.version,
                   batch_episode_ids=entry["batch_episode_ids"])
        _warn_failed_update(agent, base, result.errors)
    if memory.token_count() > memory.max_tokens:
        entry["prune_events"] = prune(memory, updater, agent, seed, base, logs)
    return entry


def _warn_failed_update(agent: str, base: dict[str, Any], errors: list[str]) -> None:
    """Printed as well as logged: a notebook that silently stops changing invalidates a memory condition."""
    last = errors[-1] if errors else "no reply"
    print(f"WARNING: {agent} notebook NOT updated at {base.get('episode_id')}: {last[:200]}", flush=True)


def prune(memory: AgentMemory, updater: MemoryUpdater, agent: str, seed: int, base: dict[str, Any], logs: RunLogs) -> list[dict[str, Any]]:
    """Bring a notebook back under ``max_tokens``. Every step is logged as a ``prune`` event."""
    events = []
    if updater.prune_strategy == "summarize":
        before = memory.state()
        result = updater.summarize(agent, memory, seed=seed + 17)
        if result.parse_ok and result.sections is not None:
            memory.replace(result.sections)
        event = {"event": "prune", "strategy": "summarize", **base, "tokens_before": before["token_count"], "tokens_after": memory.token_count(), "max_tokens": memory.max_tokens,
                 "parse_ok": result.parse_ok, "summarize": result.as_log(), "removed": diff_states(before, memory.state())["removed"]}
        events.append(event)
        logs.event(**event)
    if memory.token_count() > memory.max_tokens:
        tokens_before = memory.token_count()
        removed = memory.drop_oldest()
        event = {"event": "prune", "strategy": "drop_oldest", **base, "tokens_before": tokens_before, "tokens_after": memory.token_count(), "max_tokens": memory.max_tokens, "removed_items": removed}
        events.append(event)
        logs.event(**event)
    return events


def run_episode(*, run_id: str, cond: str, mode: str, budget: int | None, level: str, memory_mode: str, seed: int, round_index: int, episode_index: int,
                item: Item, task: Task, tx: Any, rx: RxAgent, channel: Channel, history: SharedMemory, coach: Coach | None, updater: MemoryUpdater | None,
                table: ScoreTable | None = None,
                last_feedback: EpisodeFeedback | None, judge: LLMJudge | None, cfg: dict[str, Any], info: dict[str, Any], summary: dict[str, Any],
                image_dir: Path | None, tmp_dir: Path, live_dir: Path, snapshot_dir: Path, logs: RunLogs, tokenizer: Any,
                reflect_buffer: dict[str, list[dict[str, Any]]] | None = None, reflect_now: bool = True,
                scorers: dict[str, AgentScorer] | None = None) -> tuple[dict[str, Any], EpisodeFeedback]:
    """One Tx -> channel -> Rx exchange plus feedback and memory. Rx only receives ``channel_out.received``."""
    started = _now()
    episode_seed = stable_seed(seed, cond, round_index, item.item_id)
    episode_id = f"{cond}/seed{seed}/ep{episode_index:04d}"
    stem = f"ep{episode_index:04d}"
    tx_gen, rx_gen = _generation(cfg["tx"]["generation"], episode_seed), _generation(cfg["rx"]["generation"], episode_seed + 1)
    fb_cfg, mem_cfg = cfg["feedback"], cfg["memory"]

    # ---- memory: load from disk at the start of every episode ----
    memories: dict[str, AgentMemory] = {}
    before: dict[str, dict[str, Any]] = {}
    if memory_mode != "none":
        for agent in ("tx", "rx"):
            memories[agent] = AgentMemory.load(agent, live_dir / f"{agent}.json", tokenizer, int(mem_cfg["max_tokens"]), mem_cfg.get("format", "sections"))
            before[agent] = memories[agent].state()
    show_last = bool(fb_cfg["show_last"]) and last_feedback is not None
    table = table if table is not None else ScoreTable(0)
    pointer = bool(fb_cfg.get("table_pointer"))
    tx_ctx = AgentContext(memories["tx"].render() or None if memories else None, last_feedback.tx_text() if show_last else None, table.tx_text(), pointer)
    rx_ctx = AgentContext(memories["rx"].render() or None if memories else None, last_feedback.rx_text() if show_last else None, table.rx_text(), pointer)
    table_rows_at_start = len(table)

    # ---- the exchange ----
    history_size = len(history)
    start = time.perf_counter()
    tx_out = tx.transmit(item.image_path, item.raw, token_budget=budget, memory=history, generation=tx_gen, context=tx_ctx)
    channel_out = channel.transmit(tx_out.message, random.Random(episode_seed + 2))
    rx_out = rx.receive(channel_out.received, memory=history, generation=rx_gen, context=rx_ctx)
    exchange_seconds = time.perf_counter() - start

    # ---- evaluation (ground truth) ----
    source_image = Image.open(item.image_path).convert("RGB")
    reconstruction = rx_out.objects
    if getattr(task, "seeded_render", False):  # a generator: same prompt + same episode seed = same image
        reconstruction_image = task.render(reconstruction, source_image.size, seed=episode_seed + 6)
    else:
        reconstruction_image = task.render(reconstruction, source_image.size)
    metrics = task.score(source_image, reconstruction_image, item, reconstruction)
    cost = _token_cost(cfg)
    if cost:  # soft length pressure: success is unchanged; the score shown to the agents subtracts the price of Tx's tokens
        metrics["message_tokens"] = len(channel_out.sent_token_ids)
        metrics["reward"] = round((1.0 if metrics["success"] else 0.0) - cost * metrics["message_tokens"], 4)
    metrics["tx_loop"] = repeating_tail(channel_out.sent_token_ids) is not None  # Tx's message ends in a repeated unit (a runaway generation)
    evaluator_tags = task.error_tags(item, reconstruction, metrics, rx_out.valid)
    source_path = recon_path = None
    if image_dir is not None:
        image_dir.mkdir(parents=True, exist_ok=True)
        source_path = image_dir / f"{stem}_{item.item_id}_source{item.image_path.suffix}"
        recon_path = image_dir / f"{stem}_{item.item_id}_recon.png"
        shutil.copyfile(item.image_path, source_path)
        reconstruction_image.save(recon_path)
    recon_for_agents = recon_path or tmp_dir / "reconstruction.png"
    if recon_path is None:
        reconstruction_image.save(recon_for_agents)
    judge_result = judge.score(item.image_path, recon_for_agents, item.target, reconstruction) if judge is not None else None
    agent_scores: dict[str, Any] = {}
    score_start = time.perf_counter()
    score_every = int(cfg["evaluation"].get("agent_score_every") or 1)
    scored = episode_index % score_every == 0  # every Nth episode of a game (N = evaluation.agent_score_every)
    for k, (role, scorer) in enumerate((scorers or {}).items() if scored else ()):  # measurement only: fresh chats, nothing is kept or shown later
        agent_scores[role] = scorer.score(item.image_path, recon_for_agents, seed=episode_seed + 11 + k,
                                          hints={"similarity": metrics.get("similarity"), "rank": metrics.get("similarity_rank")})
    agent_score_seconds = time.perf_counter() - score_start
    history.add(EpisodeRecap(episode_index, tx_out.message, channel_out.received, reconstruction, item.target, metrics["task_score"]))
    table.add(episode_index=episode_index, sent=tx_out.message, received=channel_out.received, reconstruction=reconstruction if isinstance(reconstruction, str) else task.describe_reconstruction(reconstruction),
              tokens=len(channel_out.sent_token_ids), metrics=metrics)

    # ---- feedback ----
    feedback = EpisodeFeedback(episode_id, level, score_summary(metrics))
    outcome_images: dict[str, list[tuple[Path, str]]] = {"tx": [], "rx": []}
    if fb_cfg.get("outcome_as", "text") == "image":
        if memory_mode != "none":  # shown only while the agent rewrites its notes, never as words
            captions = getattr(task, "outcome_captions", None) or {}
            if fb_cfg["tx_sees_reconstruction"]:
                outcome_images["tx"] = [(item.image_path, captions.get("tx_source", "the image you described in this episode")),
                                        (recon_for_agents, captions.get("tx_recon", "what the receiver drew from your message (blank if it could not make sense of it)"))]
            if fb_cfg["rx_sees_ground_truth"]:
                outcome_images["rx"] = [(item.image_path, captions.get("rx_source", "the image the transmitter was describing in this episode (you see it only now, after your answer)"))]
                if getattr(task, "generative", False):  # Rx's prompt went through a generator it never saw: show what it drew
                    outcome_images["rx"].append((recon_for_agents, captions.get("rx_recon", "the image drawn from your answer")))
    elif level != "none":
        if fb_cfg["rx_sees_ground_truth"]:
            feedback.rx_true_source = task.describe_target(item)
        if fb_cfg["tx_sees_reconstruction"]:
            feedback.tx_reconstruction = task.describe_reconstruction(reconstruction)
    coach_result = None
    if coach is not None:
        coach_result = coach.review(item=item, tx_message=tx_out.message, received_message=channel_out.received, reconstruction=reconstruction, rx_valid=rx_out.valid,
                                    reconstruction_image=recon_for_agents, metrics=metrics, evaluator_tags=evaluator_tags, seed=episode_seed + 3)
        feedback.coach = coach_result.feedback

    # ---- memory update, prune, save, snapshot ----
    memory_log: dict[str, Any] = {"mode": memory_mode}
    memory_seconds = 0.0
    if memory_mode != "none" and updater is not None:
        memory_log.update(updater=updater.updater, max_tokens=int(mem_cfg["max_tokens"]), prune_strategy=mem_cfg["prune"], live_dir=_relative(live_dir))
        def coach_view(agent: str) -> str:
            """What the Coach updater is shown when writing this agent's notes (Rx: nothing beyond what Rx could know, unless rx_sees_ground_truth)."""
            lines = [f"Receiver got: <<<{channel_out.received}>>>", f"Receiver reconstructed: {task.describe_reconstruction(reconstruction)}", scores_text(metrics)]
            if agent == "tx" or fb_cfg["rx_sees_ground_truth"]:
                lines = [f"Ground truth: {task.describe_target(item)}", f"Transmitter sent: <<<{tx_out.message}>>>", *lines]
            return "\n".join(lines)

        reflect_every = max(1, int(mem_cfg.get("reflect_every", 1)))
        if reflect_every > 1 and recon_path is None and any(p == recon_for_agents for v in outcome_images.values() for p, _ in v):
            # the shared temp reconstruction is overwritten every episode: keep a copy until the reflection
            kept = tmp_dir / "reflect" / f"{stem}_{item.item_id}_recon.png"
            kept.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(recon_for_agents, kept)
            outcome_images = {a: [(kept if p == recon_for_agents else p, c) for p, c in v] for a, v in outcome_images.items()}
        for agent in ("tx", "rx"):
            if agent == "tx":
                text = f"You sent: <<<{tx_out.message}>>>" + (f"\nThe channel cut it to: <<<{channel_out.received}>>>" if channel_out.received != tx_out.message else "")
            else:
                text = f"You received: <<<{channel_out.received}>>>\nYou answered: {task.describe_reconstruction(reconstruction)}" + ("" if rx_out.valid else " (your output was malformed)")
            memory = memories[agent]
            t0 = time.perf_counter()
            if reflect_every == 1:
                entry = _update_memory(agent, memory=memory, updater=updater, feedback=feedback, level=level, episode_text=text, coach_view=coach_view(agent),
                                       item=item, task=task, reconstruction=reconstruction, received=channel_out.received, rx_sees_ground_truth=bool(fb_cfg["rx_sees_ground_truth"]),
                                       leak_policy=cfg["coach"]["leak_policy"], seed=episode_seed + (4 if agent == "tx" else 5), run_id=run_id, episode_id=episode_id, cond=cond, logs=logs,
                                       outcome_images=outcome_images[agent])
                updated = True
            else:
                buffer = reflect_buffer[agent] if reflect_buffer is not None else []
                buffer.append({
                    "episode_id": episode_id, "episode_text": text, "coach_view": coach_view(agent),
                    "feedback_text": feedback.tx_text() if agent == "tx" else feedback.rx_text(),
                    "tags": feedback.tags() if level != "none" else [], "success": bool(feedback.scores.get("success")) if level != "none" else None,
                    "image_path": item.image_path, "outcome_images": [(p, c.replace(" in this episode", "").replace("your answer)", "your answers)")) for p, c in outcome_images[agent]],
                    "item": item, "reconstruction": reconstruction, "received": channel_out.received,
                })
                if reflect_now or reflect_buffer is None:
                    entry = _update_memory_batch(agent, memory=memory, updater=updater, episodes=list(buffer), task=task, rx_sees_ground_truth=bool(fb_cfg["rx_sees_ground_truth"]),
                                                 leak_policy=cfg["coach"]["leak_policy"], seed=episode_seed + (4 if agent == "tx" else 5), run_id=run_id, episode_id=episode_id, cond=cond, logs=logs,
                                                 table_text=table.tx_text() if agent == "tx" else table.rx_text(), table_pointer=bool(fb_cfg.get("table_pointer")))
                    buffer.clear()
                    updated = True
                else:
                    entry = {"update": None, "deferred": True, "buffered_episode_ids": [ep["episode_id"] for ep in buffer], "leak_terms_found": [], "prune_events": []}
                    updated = False
                entry["reflect_every"] = reflect_every
            memory_seconds += time.perf_counter() - t0
            if updated:
                memory.mark_updated(run_id, episode_id)
            memory.save()
            snapshot = memory.snapshot(snapshot_dir, episode_id, stem)
            after = memory.state()
            memory_log[agent] = {"before": before[agent], "after": after, "diff": diff_states(before[agent], after), "snapshot_path": _relative(snapshot), "live_path": _relative(memory.path), **entry}

    total_seconds = time.perf_counter() - start
    record = {
        "run_id": run_id,
        "episode_id": episode_id,
        "condition_id": cond,
        "condition": {"tx_mode": mode, "token_budget": budget, "memory": memory_mode != "none" or history.enabled, "noise": channel.noise,
                      "feedback_level": level, "memory_mode": memory_mode, "history": history.enabled},
        "config": summary,
        "seed": seed,
        "episode_seed": episode_seed,
        "round": round_index,
        "episode_index": episode_index,
        "started_utc": started,
        "finished_utc": _now(),
        "image_id": item.item_id,
        "image_path": _relative(item.image_path),
        "source_image_path": _relative(source_path),
        "source_label": item.label,
        "source_objects": item.target,
        "tx": {
            "mode": mode,
            "prompt_messages": tx_out.prompt_messages,
            "prompt": tx_out.prompt,
            "injected_notes": tx_ctx.notes,
            "injected_feedback": tx_ctx.feedback,
            "raw_outputs": tx_out.raw_outputs,
            "output_token_count": tx_out.output_token_count,
            "reasoning": tx_out.reasoning,
            "message": tx_out.message,
            "token_ids": channel_out.sent_token_ids,
            "tokens": tokenizer.token_strings(channel_out.sent_token_ids),
            "token_count": len(channel_out.sent_token_ids),
            "char_count": len(tx_out.message),
            "word_count": len(tx_out.message.split()),
            "extracted_objects": tx_out.extracted_objects,
            "errors": tx_out.errors,
            "latency_seconds": tx_out.latency_seconds,
        },
        "channel": {
            "token_budget": budget,
            "noise": channel.noise,
            "noise_params": channel.noise_params,
            "sent_message": channel_out.sent,
            "after_budget_message": channel_out.after_budget,
            "truncated": channel_out.truncated,
            "received_message": channel_out.received,
            "received_token_ids": channel_out.received_token_ids,
            "received_token_count": len(channel_out.received_token_ids),
            "received_char_count": len(channel_out.received),
        },
        "rx": {
            "prompt_messages": rx_out.prompt_messages,
            "prompt": rx_out.prompt,
            "injected_notes": rx_ctx.notes,
            "injected_feedback": rx_ctx.feedback,
            "raw_outputs": rx_out.raw_outputs,
            "attempts": rx_out.attempts,
            "retries": max(rx_out.attempts - 1, 0),
            "valid": rx_out.valid,
            "fallback": rx_out.fallback,
            "errors": rx_out.errors,
            "parse_errors_per_attempt": rx_out.parse_errors_per_attempt,
            "value_choices": rx_out.value_choices,
            "output_token_count": rx_out.output_token_count,
            "reconstruction": reconstruction,
            "reconstruction_label": task.describe_reconstruction(reconstruction),
            "reconstruction_path": _relative(recon_path),
            "latency_seconds": rx_out.latency_seconds,
        },
        "metrics": metrics,
        "evaluator": {"success": bool(metrics["success"]), "task_score": metrics["task_score"], "error_tags": evaluator_tags},
        "feedback": {"level": level, "shown_next_to_tx": feedback.tx_text(), "shown_next_to_rx": feedback.rx_text(), "rx_true_source": feedback.rx_true_source,
                     "outcome_as": fb_cfg.get("outcome_as", "text"),
                     "outcome_images": {a: [{"path": _relative(p), "caption": c} for p, c in v] for a, v in outcome_images.items() if v}},
        "coach": coach_result.as_log() if coach_result else None,
        "judge": judge_result,
        "agent_scores": agent_scores,
        "memory": {**memory_log, "history": {**history.config(), "size_at_start": history_size}, "recent_table": {**table.config(), "rows_at_start": table_rows_at_start}},
        "latency": {"tx_seconds": tx_out.latency_seconds, "rx_seconds": rx_out.latency_seconds, "exchange_wall_seconds": exchange_seconds,
                    "coach_seconds": coach_result.latency_seconds if coach_result else 0.0, "memory_update_wall_seconds": memory_seconds,
                    "agent_score_seconds": agent_score_seconds, "episode_wall_seconds": total_seconds},
        "model": {**info, "tx_generation": tx_gen.as_dict(), "rx_generation": rx_gen.as_dict()},
    }
    return record, feedback


def flatten(record: dict[str, Any]) -> dict[str, Any]:
    """The flat CSV row for one episode record."""
    m, coach = record["metrics"], record["coach"] or {}
    check = coach.get("check") or {}
    mem = record["memory"]
    join = lambda values: ";".join(values) if values else ""
    row = {
        "run_id": record["run_id"], "episode_id": record["episode_id"], "condition_id": record["condition_id"],
        "dataset": record["config"]["dataset"], "stage": record["config"]["stage"], "tx_mode": record["condition"]["tx_mode"], "token_budget": record["condition"]["token_budget"],
        "feedback_level": record["condition"]["feedback_level"], "memory_mode": record["condition"]["memory_mode"], "memory_updater": record["config"]["memory_updater"], "history": record["condition"]["history"],
        "seed": record["seed"], "round": record["round"], "episode_index": record["episode_index"], "image_id": record["image_id"], "source_label": record["source_label"],
        "tx_message": record["tx"]["message"], "tx_token_count": record["tx"]["token_count"], "tx_char_count": record["tx"]["char_count"],
        "received_message": record["channel"]["received_message"], "received_token_count": record["channel"]["received_token_count"], "truncated": record["channel"]["truncated"],
        "rx_valid": record["rx"]["valid"], "rx_attempts": record["rx"]["attempts"], "rx_fallback": record["rx"]["fallback"], "reconstruction_label": record["rx"]["reconstruction_label"],
        "success": record["evaluator"]["success"], "task_score": m.get("task_score"), "ssim": m.get("ssim"), "mse": m.get("mse"), "count_correct": m.get("count_correct"),
        "evaluator_tags": join(record["evaluator"]["error_tags"]),
        "coach_tags": join((coach.get("feedback") or {}).get("error_tags", [])), "coach_assessment": (coach.get("feedback") or {}).get("assessment"),
        "coach_parse_ok": coach.get("parse_ok") if coach else None, "coach_hallucinated_tags": join(check.get("hallucinated_tags", [])), "coach_missed_tags": join(check.get("missed_tags", [])),
        "coach_inflated": check.get("inflated"), "coach_consistent": check.get("consistent"), "coach_leak_terms": join(coach.get("leak_terms_found", [])),
        "tx_latency": record["latency"]["tx_seconds"], "rx_latency": record["latency"]["rx_seconds"], "coach_latency": record["latency"]["coach_seconds"],
        "memory_latency": record["latency"]["memory_update_wall_seconds"], "episode_wall_seconds": record["latency"]["episode_wall_seconds"],
    }
    for key in ("shape", "colour", "position", "size"):
        row[f"{key}_accuracy"] = m.get(f"{key}_accuracy")
    for key in ("similarity", "similarity_rank", "similarity_floor", "category_accuracy", "prompt_tokens", "prompt_truncated", "imagegen_seconds", "message_tokens", "reward", "tx_loop",
                *(f"{e}_{k}" for e in ("clip", "dinov2", "colour") for k in ("similarity", "rank", "category_match"))):
        row[key] = m.get(key)
    scores = record.get("agent_scores") or {}
    for role, column in (("tx", "tx_self_score"), ("rx", "rx_self_score"), ("judge", "judge_score")):
        row[column] = (scores.get(role) or {}).get("score")
    row["rx_output_token_count"] = record["rx"].get("output_token_count")
    row["agent_score_seconds"] = record["latency"].get("agent_score_seconds")
    for agent in ("tx", "rx"):
        if agent in mem:
            row[f"{agent}_memory_version"] = mem[agent]["after"]["version"]
            row[f"{agent}_memory_tokens"] = mem[agent]["after"]["token_count"]
            row[f"{agent}_memory_pruned"] = bool(mem[agent]["prune_events"])
    return row


def failure_entry(record: dict[str, Any]) -> dict[str, Any] | None:
    coach = record["coach"]
    mem_failures = {a: record["memory"][a]["update"]["errors"] for a in ("tx", "rx")
                    if a in record["memory"] and record["memory"][a]["update"] is not None and not record["memory"][a]["update"]["parse_ok"]}  # None = deferred (reflect_every > 1)
    score_failures = {role: s["errors"] for role, s in (record.get("agent_scores") or {}).items() if not s["parse_ok"]}
    if not (record["tx"]["errors"] or not record["rx"]["valid"] or (coach and not coach["parse_ok"]) or mem_failures or score_failures):
        return None
    return {
        "episode_id": record["episode_id"], "tx_errors": record["tx"]["errors"], "rx_errors": record["rx"]["errors"], "rx_fallback": record["rx"]["fallback"],
        "rx_raw_outputs": record["rx"]["raw_outputs"], "coach_errors": coach["errors"] if coach and not coach["parse_ok"] else [],
        "coach_raw_outputs": coach["raw_outputs"] if coach and not coach["parse_ok"] else [], "memory_update_errors": mem_failures,
        "agent_score_errors": score_failures,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Tx -> channel -> Rx reconstruction game.")
    parser.add_argument("--config", type=Path, help="YAML config (see configs/)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE", help="override any config key, e.g. --set channel.token_budgets=[null,10]")
    parser.add_argument("--dry-run", action="store_true", help="force the mock LLM (no GPU/network)")
    parser.add_argument("--model", help="backend.model_id")
    parser.add_argument("--temperature", type=float, help="Tx sampling temperature")
    parser.add_argument("--rounds", type=int, help="passes over the dataset per game")
    parser.add_argument("--episodes", type=int, help="max episodes per game (condition x seed)")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--token-budgets", nargs="+", help="e.g. inf 50 20 10 5")
    parser.add_argument("--feedback-levels", nargs="+", choices=FEEDBACK_LEVELS)
    parser.add_argument("--memory-modes", nargs="+", choices=MEMORY_MODES)
    parser.add_argument("--memory-updater", choices=("self", "coach"))
    parser.add_argument("--reset-memory", action="store_true", help="wipe persistent_across_runs memory before the run")
    parser.add_argument("--dataset", help="dataset.name (task plugin)")
    parser.add_argument("--output-dir")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing run in --output-dir (default: refuse)")
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    overrides = list(args.overrides)
    if args.dry_run:
        overrides.append("backend.type=mock")
    if args.model:
        overrides.append(f"backend.model_id={args.model}")
    if args.temperature is not None:
        overrides.append(f"tx.generation.temperature={args.temperature}")
    if args.rounds is not None:
        overrides.append(f"experiment.rounds={args.rounds}")
    if args.episodes is not None:
        overrides.append(f"experiment.max_episodes={args.episodes}")
    if args.seeds:
        overrides.append(f"experiment.seeds={json.dumps(args.seeds)}")
    if args.token_budgets:
        budgets = [None if b.lower() in ("inf", "none", "null") else int(b) for b in args.token_budgets]
        overrides.append(f"channel.token_budgets={json.dumps(budgets)}")
    if args.feedback_levels:
        overrides.append(f"feedback.levels={json.dumps(args.feedback_levels)}")
    if args.memory_modes:
        overrides.append(f"memory.modes={json.dumps(args.memory_modes)}")
    if args.memory_updater:
        overrides.append(f"memory.updater={args.memory_updater}")
    if args.reset_memory:
        overrides.append("memory.reset=true")
    if args.dataset:
        overrides.append(f"dataset.name={args.dataset}")
    if args.overwrite:
        overrides.append("experiment.overwrite=true")
    if args.output_dir:
        overrides.append(f"experiment.output_dir={args.output_dir}")
    return load_config(args.config, overrides)


def main(argv: list[str] | None = None) -> None:
    try:
        out_dir = run_experiment(config_from_args(parse_args(argv)))
    except FileExistsError as error:
        raise SystemExit(f"error: {error}") from None
    print(f"Episodes written to {out_dir / 'episodes.jsonl'} and {out_dir / 'episodes.csv'}")
    print(f"Progress: python -m emergent.progress --run-dir {out_dir}")


if __name__ == "__main__":
    main()
