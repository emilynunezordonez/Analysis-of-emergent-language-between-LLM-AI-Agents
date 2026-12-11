"""YAML config with defaults and ``key.path=value`` overrides.

Grid keys (lists; every combination is a *condition*): ``tx.modes``,
``channel.token_budgets``, ``feedback.levels``, ``memory.modes``, ``history.enabled``.
The singular forms ``feedback.level`` and ``memory.mode`` are accepted too.

Backward compatibility: the old window memory keys ``memory.enabled``, ``memory.window``,
``memory.tx_feedback`` and ``memory.rx_feedback`` are moved to the ``history`` section.
"""

from __future__ import annotations

import copy
import warnings
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "experiment": {"name": "experiment", "output_dir": "runs/experiment", "seeds": [0], "rounds": 1, "shuffle": True, "max_episodes": None, "overwrite": False},
    # dataset.name selects the task plugin (emergent/tasks); generate: used only if data_dir has no metadata.json
    "dataset": {"name": "shapes", "stage": 1, "data_dir": "data", "limit": None,
                "generate": {"count": 20, "seed": 7, "min_objects": 1, "max_objects": 3, "distinct_positions": True}},
    "backend": {"type": "mock", "model_id": "Qwen/Qwen2.5-VL-3B-Instruct", "device_map": "auto", "torch_dtype": "auto",
                "quantization": None, "min_pixels": None, "max_pixels": None, "max_total_pixels": None, "mock": {"malformed_rate": 0.0}},
    "tx": {"modes": ["llm_free"], "extractor": "backend", "inform_budget": True, "detail_within_limit": False, "reason_first": False, "max_retries": 2, "generation": {"temperature": 0.7, "top_p": 0.9, "max_new_tokens": 256}},
    "channel": {"token_budgets": [None], "noise": {"name": "identity", "params": {}}},
    # mode: llm = Rx reads the message and answers (default); passthrough = stage 2 calibration only: the received message
    # itself is the image prompt (no Rx model), which shows what the generator makes of Tx's words alone
    "rx": {"mode": "llm", "max_retries": 2, "max_objects": 10, "generation": {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 256}},
    # none | scores_only | diagnostic | prescriptive
    # outcome_as: how tx_sees_reconstruction / rx_sees_ground_truth are shown.
    #   text  = in the evaluator's words ("large red circle @ lower-right"): this hands the agents the grid vocabulary;
    #   image = the rendered reconstruction / the true source image, shown only while the agent rewrites its notes
    #           (needs memory); no words from the evaluator or the Coach.
    "feedback": {"levels": ["none"], "show_last": True, "rx_sees_ground_truth": False, "tx_sees_reconstruction": False, "outcome_as": "text",
                 # recent_table: N = each agent sees its own last N episodes with the evaluator's numbers (0 = off)
                 "recent_table": 0,
                 # table_pointer: the table comes last in the prompt, with "compare the correct rows with the others" (episodes and reflections)
                 "table_pointer": False,
                 # table_shows_partner: Tx's table adds the receiver's prompt ("what the receiver understood")
                 "table_shows_partner": False},
    # backend: null = the shared Tx/Rx model; or a backend section, e.g. {type: qwen, model_id: ...}
    "coach": {"backend": None, "max_retries": 2, "sees_ground_truth_label": True, "leak_policy": "redact",
              "generation": {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 512}},
    # none | per_run | persistent_across_runs
    # format: sections = four headed lists (conventions/worked/failed/notes) as JSON; free = one free-text notebook, no headings
    # reflect_every: rewrite the notes every N episodes, looking at those N episodes together (1 = after every episode)
    "memory": {"modes": ["none"], "updater": "self", "max_tokens": 400, "prune": "summarize", "store_dir": "memory_store", "namespace": "default",
               "reset": False, "max_retries": 1, "reflect_every": 1, "format": "sections", "generation": {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 512}},
    # legacy sliding window of raw recent episodes (formerly memory.enabled)
    "history": {"enabled": [False], "window": 5, "tx_feedback": "score", "rx_feedback": "ground_truth"},
    # stage 1: llm_judge = the optional shapes judge. Stage 2 (photos):
    #   similarity: image embedders (colour | clip | dinov2, or {name, model_id}); the first one defines success (rank 1) and task_score
    #   agent_scores: who scores each reconstruction from 0 to 10 after seeing source and reconstruction: any of tx, rx, judge
    #   judge_model_id: a different model for the judge (default: the shared Tx/Rx model)
    "evaluation": {"llm_judge": False, "judge_model_id": None, "similarity": ["colour"], "agent_scores": [], "agent_score_every": 1, "token_cost": None, "agent_score_max_new_tokens": 96},
    # stage 2: the text-to-image model that turns Rx's prompt into the reconstruction (mock | diffusers)
    "imagegen": {"type": "mock", "model_id": "stabilityai/sd-turbo", "steps": 1, "guidance_scale": 0.0, "torch_dtype": "float16", "device": None},
    "logging": {"save_images": -1},  # images saved per game; -1 = all
    "analysis": {"reference_corpus": "data/reference/carroll-alice.txt", "bootstrap": 1000, "baseline_messages": 200},
}
_LEGACY_MEMORY_KEYS = {"enabled": "enabled", "window": "window", "tx_feedback": "tx_feedback", "rx_feedback": "rx_feedback"}


def deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in update.items():
        merged[key] = deep_merge(merged[key], value) if isinstance(value, dict) and isinstance(merged.get(key), dict) else copy.deepcopy(value)
    return merged


def set_path(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    node = cfg
    *parents, leaf = dotted.split(".")
    for key in parents:
        node = node.setdefault(key, {})
    node[leaf] = value


def apply_overrides(cfg: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``a.b=value`` strings; values are parsed as YAML (``[null, 10]``, ``true``, ``0.7``)."""
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must look like key.path=value, got {item!r}")
        key, raw = item.split("=", 1)
        set_path(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def as_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _normalise(cfg: dict[str, Any]) -> dict[str, Any]:
    memory, history = cfg["memory"], cfg["history"]
    legacy = [k for k in _LEGACY_MEMORY_KEYS if k in memory]
    if legacy:
        warnings.warn(f"memory.{', memory.'.join(legacy)} are deprecated; moved to history.* (the sliding window of recent episodes)", stacklevel=3)
        for key in legacy:
            history[_LEGACY_MEMORY_KEYS[key]] = memory.pop(key)
    if "mode" in memory:
        memory["modes"] = as_list(memory.pop("mode"))
    if "level" in cfg["feedback"]:
        cfg["feedback"]["levels"] = as_list(cfg["feedback"].pop("level"))
    data = cfg["dataset"]
    for key in ("count", "seed"):  # legacy top-level generator keys
        if key in data:
            data.setdefault("generate", {})[key] = data.pop(key)
    for dotted in ("experiment.seeds", "tx.modes", "channel.token_budgets", "history.enabled", "feedback.levels", "memory.modes"):
        section, key = dotted.split(".")
        cfg[section][key] = as_list(cfg[section][key])
    return cfg


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        cfg = deep_merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    cfg = apply_overrides(cfg, overrides or [])
    return _normalise(cfg)
