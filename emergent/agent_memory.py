"""Persistent, bounded, human-readable notes for Tx and Rx (one notebook per agent).

This is separate from ``emergent.memory.SharedMemory`` (now the ``history``
config section), which is a sliding window of raw recent episodes. These notes
are a compact set of learned conventions, rewritten after every episode by the
agent itself or by the Coach. They are not a transcript.

Layout of one notebook (JSON, indented, plus a Markdown rendering next to it)::

    {"agent": "tx", "version": 7, "updated_utc": "...", "last_episode_id": "...",
     "token_count": 85, "max_tokens": 400,
     "sections": {"conventions": [{"text": "...", "added_version": 3}, ...],
                  "worked": [...], "failed": [...], "notes": [...]},
     "history": [{"run_id": "...", "episode_id": "...", "version": 7}, ...]}

* Modes (``memory.mode``): ``none``; ``per_run`` (file in the run directory, reset at
  the start of each game); ``persistent_across_runs`` (file in ``memory.store_dir``,
  survives runs and restarts; ``memory.reset: true`` wipes it first).
* The notebook is read from disk at the start of every episode and written after it.
* ``token_count`` uses the model's own tokenizer on the text injected into the prompt.
  Over ``max_tokens``, the notebook is summarised by the updater (``prune: summarize``)
  and/or the oldest items are dropped (``drop_oldest``: notes, failed, worked, then
  conventions). Every prune is returned as an event so the runner can log it.
* ``snapshot`` writes a versioned copy (episode id, timestamp, content, token count).
"""

from __future__ import annotations

import copy
import difflib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from emergent.llm.base import Tokenizer

SECTIONS = ("conventions", "worked", "failed", "notes")
SECTION_TITLES = {"conventions": "Conventions (agreed codes, vocabulary, format)", "worked": "What worked", "failed": "What failed", "notes": "Other notes"}
PRUNE_ORDER = ("notes", "failed", "worked", "conventions")
MEMORY_MODES = ("none", "per_run", "persistent_across_runs")
PRUNE_STRATEGIES = ("summarize", "drop_oldest")
UPDATERS = ("self", "coach")
NOTE_FORMATS = ("sections", "free")  # sections: the four headed lists; free: one free-text notebook, no headings


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class AgentMemory:
    agent: str
    path: Path
    tokenizer: Tokenizer
    max_tokens: int = 400
    version: int = 0
    sections: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: {s: [] for s in SECTIONS})
    last_episode_id: str | None = None
    updated_utc: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    notes_format: str = "sections"  # "free": the whole notebook is one text, stored as the single item of "notes"

    # ---------- persistence ----------
    @classmethod
    def load(cls, agent: str, path: Path, tokenizer: Tokenizer, max_tokens: int, notes_format: str = "sections") -> "AgentMemory":
        memory = cls(agent, Path(path), tokenizer, max_tokens, notes_format=notes_format)
        if memory.path.exists():
            data = json.loads(memory.path.read_text(encoding="utf-8"))
            memory.version = int(data.get("version", 0))
            memory.sections = {s: [dict(i) for i in data.get("sections", {}).get(s, [])] for s in SECTIONS}
            memory.last_episode_id = data.get("last_episode_id")
            memory.updated_utc = data.get("updated_utc")
            memory.history = list(data.get("history", []))
        return memory

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent, "version": self.version, "updated_utc": self.updated_utc, "last_episode_id": self.last_episode_id,
            "token_count": self.token_count(), "max_tokens": self.max_tokens, "notes_format": self.notes_format, "sections": copy.deepcopy(self.sections),
            "history": list(self.history),
        }

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        self.path.with_suffix(".md").write_text(f"# {self.agent.upper()} memory (version {self.version})\n\n" + (self.render() or "(empty)") + "\n", encoding="utf-8")

    def snapshot(self, snapshot_dir: Path, episode_id: str, stem: str) -> Path:
        """Copy after an episode: ``<dir>/<stem>_<agent>_v0007.json`` (``stem`` is e.g. ``ep0003``).

        One snapshot per episode even when the update failed and the version did not change.
        """
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        path = snapshot_dir / f"{stem}_{self.agent}_v{self.version:04d}.json"
        payload = {"agent": self.agent, "episode_id": episode_id, "timestamp_utc": _now(), "version": self.version, "token_count": self.token_count(), "content": copy.deepcopy(self.sections), "rendered": self.render()}
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    # ---------- views ----------
    def is_empty(self) -> bool:
        return not any(self.sections[s] for s in SECTIONS)

    def plain(self) -> dict[str, list[str]]:
        return {s: [i["text"] for i in self.sections[s]] for s in SECTIONS}

    def free_text(self) -> str:
        return "\n".join(i["text"] for s in SECTIONS for i in self.sections[s])

    def render(self) -> str:
        """The text injected into the agent's prompt (Markdown; in the free format, the agent's own text as is)."""
        if self.notes_format == "free":
            return self.free_text()
        blocks = []
        for section in SECTIONS:
            if self.sections[section]:
                blocks.append(f"## {SECTION_TITLES[section]}\n" + "\n".join(f"- {i['text']}" for i in self.sections[section]))
        return "\n\n".join(blocks)

    def token_count(self) -> int:
        text = self.render()
        return len(self.tokenizer.encode(text)) if text else 0

    def state(self) -> dict[str, Any]:
        """Compact before/after record for the episode log."""
        return {"version": self.version, "token_count": self.token_count(), "content": self.plain(), "rendered": self.render()}

    # ---------- updates ----------
    def replace(self, new_sections: Mapping[str, list[str]]) -> None:
        """Replace the content with the updater's rewrite; keep ``added_version`` of unchanged items."""
        old = {(s, i["text"]): i["added_version"] for s in SECTIONS for i in self.sections[s]}
        any_old = {i["text"]: i["added_version"] for s in SECTIONS for i in self.sections[s]}
        self.version += 1
        rebuilt: dict[str, list[dict[str, Any]]] = {s: [] for s in SECTIONS}
        for section in SECTIONS:
            seen = set()
            for text in new_sections.get(section, []):
                if self.notes_format == "free":  # keep the agent's line breaks, tidy spaces within lines
                    text = "\n".join(" ".join(line.split()) for line in str(text).strip().splitlines() if line.strip())
                else:
                    text = " ".join(str(text).split())
                if not text or text in seen:
                    continue
                seen.add(text)
                rebuilt[section].append({"text": text, "added_version": old.get((section, text), any_old.get(text, self.version))})
        self.sections = rebuilt

    def mark_updated(self, run_id: str, episode_id: str) -> None:
        self.last_episode_id = episode_id
        self.updated_utc = _now()
        self.history.append({"run_id": run_id, "episode_id": episode_id, "version": self.version})
        self.history = self.history[-200:]

    def drop_oldest(self) -> list[dict[str, Any]]:
        """Drop items until under budget. Order: notes, failed, worked, conventions; oldest first.

        Free format: the notebook is one text, so its last words are cut instead (logged as one removed item).
        """
        removed = []
        if self.notes_format == "free" and self.token_count() > self.max_tokens:
            words = self.free_text().split(" ")
            cut = []
            while words and len(self.tokenizer.encode(" ".join(words))) > self.max_tokens:
                cut.insert(0, words.pop())
            self.sections = {s: [] for s in SECTIONS}
            self.sections["notes"] = [{"text": " ".join(words), "added_version": self.version}] if words else []
            return [{"section": "notes", "text": " ".join(cut), "added_version": self.version, "truncated": True}]
        while self.token_count() > self.max_tokens:
            section = next((s for s in PRUNE_ORDER if self.sections[s]), None)
            if section is None:
                break
            oldest = min(range(len(self.sections[section])), key=lambda k: self.sections[section][k]["added_version"])
            removed.append({"section": section, **self.sections[section].pop(oldest)})
        return removed

    def clear(self) -> None:
        self.sections = {s: [] for s in SECTIONS}


def diff_states(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Items added/removed per section, plus a unified diff of the rendered text."""
    added = {s: [t for t in after["content"][s] if t not in before["content"][s]] for s in SECTIONS}
    removed = {s: [t for t in before["content"][s] if t not in after["content"][s]] for s in SECTIONS}
    unified = "\n".join(difflib.unified_diff(before["rendered"].splitlines(), after["rendered"].splitlines(), "before", "after", lineterm=""))
    return {"added": {k: v for k, v in added.items() if v}, "removed": {k: v for k, v in removed.items() if v}, "unified": unified, "changed": before["rendered"] != after["rendered"]}


def parse_memory_json(data: Any) -> tuple[dict[str, list[str]] | None, list[str]]:
    """Validate an updater's reply (already decoded JSON). Unknown keys are ignored and reported."""
    if not isinstance(data, dict):
        return None, ["expected a JSON object with keys " + ", ".join(SECTIONS)]
    errors = [f"unknown key {k!r} ignored" for k in data if k not in SECTIONS]
    sections: dict[str, list[str]] = {}
    for section in SECTIONS:
        value = data.get(section, [])
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            errors.append(f"{section!r} must be a list of strings")
            value = []
        sections[section] = [str(v) if not isinstance(v, dict) else str(v.get("text", "")) for v in value if v not in (None, "")]
    if not any(k in data for k in SECTIONS):
        return None, errors + ["none of the expected keys " + ", ".join(SECTIONS) + " present"]
    return sections, errors


@dataclass(frozen=True)
class AgentContext:
    """What is injected into an agent's prompt besides the task: its own notes and the last feedback.

    Neither counts towards the token budget, which applies only to the message Tx sends.
    """

    notes: str | None = None
    feedback: str | None = None
    table: str | None = None  # feedback.recent_table: the agent's own recent episodes with the evaluator's numbers
    table_pointer: bool = False  # feedback.table_pointer: the table comes last, with a neutral pointer to compare its rows

    def tx_block(self) -> list[str]:
        parts = []
        if self.notes:
            parts.append("Your private notes from earlier episodes (general lessons from OTHER images; the receiver never sees them):\n" + self.notes)
        if self.table and not self.table_pointer:
            parts.append("Your recent messages and the evaluator's numbers (each one was about a DIFFERENT image):\n" + self.table)
        if self.feedback:
            parts.append("Feedback on your previous message (it was about a DIFFERENT image; use it only as a lesson on how to describe):\n" + self.feedback)
        if self.table and self.table_pointer:
            parts.append("Your recent messages and the evaluator's numbers (each one was about a DIFFERENT image):\n" + self.table +
                         "\nBefore writing, compare the messages in the table that were correct with those that were not.")
        if parts:
            parts.append("Now look carefully at the image you are shown in THIS episode and describe what you actually see in it.")
        return parts

    def rx_block(self) -> list[str]:
        parts = []
        if self.notes:
            parts.append("Your private notes from earlier episodes (general lessons from OTHER messages; the transmitter never sees them):\n" + self.notes)
        if self.table and not self.table_pointer:
            parts.append("Your recent episodes and the evaluator's numbers (each one was about a DIFFERENT message):\n" + self.table)
        if self.feedback:
            parts.append("Feedback on your previous reconstruction (it was about a DIFFERENT message; use it only as a lesson on how to read messages):\n" + self.feedback)
        if self.table and self.table_pointer:
            parts.append("Your recent episodes and the evaluator's numbers (each one was about a DIFFERENT message):\n" + self.table +
                         "\nBefore writing, compare the episodes in the table that were correct with those that were not.")
        return parts

    def text(self) -> str:
        return "\n".join(p for p in (self.notes, self.table, self.feedback) if p)
