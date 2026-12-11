"""Memory updates: the agent reflects on the episode and rewrites its own notes, or the Coach writes them.

``memory.updater``:

* ``self``: Tx (or Rx) is asked, in its own role and on the shared model, to rewrite its
  notebook from the episode and the feedback it was given. Tx also sees its source
  image again, as it did during the episode. Rx sees only its own input/output and its
  (leak-guarded) feedback.
* ``coach``: the Coach rewrites each agent's notebook. It is told what the agent can
  know. Rx notes still pass the leak guard when ``rx_sees_ground_truth`` is false.

Replies are parsed with ``agent_memory.parse_memory_json``. On a parse failure the old
notebook is kept unchanged and the failure is logged. Nothing ever crashes.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from emergent.agent_memory import SECTIONS, AgentMemory, parse_memory_json
from emergent.llm.base import ChatMessage, GenerationConfig, LLMBackend
from emergent.rx.parsing import close_truncated_json, extract_json_object

from .coach import chat_to_log

_ROLE = {
    "tx": "You are the TRANSMITTER in a cooperative reconstruction game: you see a source image and write a text message; your partner, the RECEIVER, only reads your message and must reconstruct the image.",
    "rx": "You are the RECEIVER in a cooperative reconstruction game: you never see the image; you read the TRANSMITTER's text message and must reconstruct the image from it.",
}
_COACH_ROLE = "You are the COACH of a cooperative reconstruction game between a TRANSMITTER (sees an image, writes a message) and a RECEIVER (reads only the message, reconstructs the image)."
_FORMAT = "Reply with ONLY one JSON object and nothing else: " + json.dumps({s: ["..."] for s in SECTIONS})
_RULES = (
    "Rewrite the WHOLE notebook. Keep it compact (at most {max_tokens} tokens in total). Keep conventions that worked, fix or remove ones that failed, "
    "merge duplicates, and write short general rules rather than copying whole messages or transcripts. "
    "\"conventions\" = agreed codes, vocabulary and message format; \"worked\"/\"failed\" = short lessons; \"notes\" = anything else. "
    "Future episodes show DIFFERENT images: write rules that apply to any image, and do not record this image's particular {specifics}."
)
# Free notebook (memory.format: free): no headings, no categories, no JSON; the agent decides the form.
_FREE_FORMAT = "Reply with ONLY the new notebook text, nothing before or after it."
_FREE_RULES = (
    "Rewrite the WHOLE notebook, as free text, in your own words and in whatever form is most useful to you. Keep it compact (at most {max_tokens} tokens in total) "
    "and do not copy whole messages or transcripts. "
    "Future episodes show DIFFERENT images: write what applies to any image, and do not record this image's particular {specifics}."
)
# task-dependent wording; a task plugin may override any key through ``memory_text`` (stage-1 shapes use these defaults)
TASK_TEXT = {
    "role_tx": _ROLE["tx"], "role_rx": _ROLE["rx"], "specifics": "shapes, colours, sizes or positions",
    "lesson_tx": "how the receiver understood your words", "lesson_rx": "what the transmitter's words meant",
}
_RX_NO_TRUTH = "The RECEIVER must not learn the true image content from these notes: do not write true shape types, colours, positions, sizes or object names that the receiver did not read in the message."


_PLACEHOLDERS = {"empty", "none", "nothing", "n/a", "na", "no notes", "no notes yet", "empty notebook", "notebook", "notes"}


def _placeholder(text: str) -> bool:
    """A notebook that only says it is empty ("Empty", "(empty)", "None", ...) counts as an empty reply."""
    return text.strip().strip("()[]<>{}\"'`*.:- ").lower() in _PLACEHOLDERS


def _strip_fences(text: str) -> str:
    """A free notebook reply without surrounding code fences or whitespace."""
    lines = text.strip().splitlines()
    if lines and lines[0].lstrip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


@dataclass
class UpdateResult:
    kind: str  # "update" or "summarize"
    updater: str
    prompt_messages: list[dict[str, Any]]
    raw_outputs: list[str]
    parse_ok: bool
    errors: list[str] = field(default_factory=list)
    sections: dict[str, list[str]] | None = None
    latency_seconds: float = 0.0

    def as_log(self) -> dict[str, Any]:
        return asdict(self)


class MemoryUpdater:
    def __init__(self, updater: str, agent_backend: LLMBackend, coach_backend: LLMBackend | None, generation: GenerationConfig, max_retries: int = 1,
                 rx_sees_ground_truth: bool = False, prune_strategy: str = "summarize", notes_format: str = "sections", task_text: dict[str, str] | None = None) -> None:
        if updater not in ("self", "coach"):
            raise ValueError("memory.updater must be 'self' or 'coach'")
        if updater == "coach" and coach_backend is None:
            raise ValueError("memory.updater=coach needs a Coach backend")
        self.updater = updater
        self.backend = coach_backend if updater == "coach" else agent_backend
        self.generation = generation
        self.max_retries = max_retries
        self.rx_sees_ground_truth = rx_sees_ground_truth
        self.prune_strategy = prune_strategy  # summarize (then drop_oldest if still too long) | drop_oldest
        if notes_format not in ("sections", "free"):
            raise ValueError("memory.format must be 'sections' or 'free'")
        self.notes_format = notes_format
        unknown = set(task_text or {}) - set(TASK_TEXT)
        if unknown:
            raise ValueError(f"unknown memory text keys: {sorted(unknown)}")
        self.text = {**TASK_TEXT, **(task_text or {})}

    # prompt pieces that depend on the notebook format ("sections" pieces are unchanged)
    def _notebook(self, memory: AgentMemory, title: str = "Current notebook") -> str:
        if self.notes_format == "free":
            return f"{title}:\n" + (memory.free_text() or "(empty)")
        return f"{title} (JSON):\n" + json.dumps(memory.plain(), ensure_ascii=False)

    def _rules(self, memory: AgentMemory) -> str:
        return (_FREE_RULES if self.notes_format == "free" else _RULES).format(max_tokens=memory.max_tokens, specifics=self.text["specifics"])

    def _format(self) -> str:
        return _FREE_FORMAT if self.notes_format == "free" else _FORMAT

    def _system(self, agent: str) -> str:
        if self.updater == "self":
            return self.text[f"role_{agent}"] + " You keep a private notebook that is shown to you at the start of every episode; your partner never sees it."
        who = "TRANSMITTER" if agent == "tx" else "RECEIVER"
        extra = "" if agent == "tx" or self.rx_sees_ground_truth else " " + _RX_NO_TRUTH
        return _COACH_ROLE + f" You maintain the private notebook of the {who}, shown to it at the start of every episode." + extra

    def _run(self, kind: str, agent: str, user: str, images: Sequence[Path], hints: dict[str, Any], seed: int | None) -> UpdateResult:
        chat = [ChatMessage("system", self._system(agent)), ChatMessage("user", user, tuple(images))]
        raws, errors, latency = [], [], 0.0
        task = "memory_update" if kind == "update" else "memory_summarize"
        for attempt in range(self.max_retries + 1):
            g = self.generation
            config = GenerationConfig(g.temperature, g.top_p, g.max_new_tokens, None if seed is None else seed + 104729 * attempt)
            start = time.perf_counter()
            try:
                result = self.backend.generate(chat, config, task=task, hints={**hints, "agent": agent, "updater": self.updater, "attempt": attempt})
            except Exception as error:  # noqa: BLE001
                errors.append(f"attempt {attempt}: backend error {type(error).__name__}: {error}")
                latency += time.perf_counter() - start
                continue
            latency += result.latency_seconds
            raws.append(result.text)
            if self.notes_format == "free":
                text = _strip_fences(result.text)
                if text and not _placeholder(text):
                    sections = {s: [] for s in SECTIONS}
                    sections["notes"] = [text]
                    return UpdateResult(kind, self.updater, chat_to_log(chat), raws, True, errors, sections, latency)
                errors.append(f"attempt {attempt}: empty notebook" + (f" ({text!r})" if text else ""))
                chat = [*chat, ChatMessage("assistant", result.text), ChatMessage("user", "Your reply was empty. " + _FREE_FORMAT)]
                continue
            block = extract_json_object(result.text)
            if block is None:
                block = close_truncated_json(result.text)
                if block is not None:
                    errors.append(f"attempt {attempt}: warning: reply was cut off before its closing brackets; they were added")
            try:
                data = json.loads(block) if block else None
            except json.JSONDecodeError as error:
                data, problems = None, [f"invalid JSON: {error.msg}"]
            else:
                problems = [] if data is not None else ["no complete JSON object found"]
            sections = None
            if data is not None:
                sections, problems = parse_memory_json(data)
            if sections is not None:
                if problems:
                    errors.extend(f"attempt {attempt}: {p}" for p in problems)
                return UpdateResult(kind, self.updater, chat_to_log(chat), raws, True, errors, sections, latency)
            errors.append(f"attempt {attempt}: " + "; ".join(problems))
            chat = [*chat, ChatMessage("assistant", result.text), ChatMessage("user", "Your reply was invalid: " + "; ".join(problems) + ". " + self._format())]
        return UpdateResult(kind, self.updater, chat_to_log(chat), raws, False, errors, None, latency)

    def update(self, agent: str, memory: AgentMemory, *, episode_text: str, feedback_text: str | None, tags: list[str], success: bool | None,
               image_path: Path | None, coach_view: str | None = None, seed: int | None = None,
               outcome_images: Sequence[tuple[Path, str]] = ()) -> UpdateResult:
        """``episode_text``: what the agent itself saw and did. ``coach_view``: the full episode, for the Coach updater only.

        ``outcome_images``: (path, caption) pairs shown after the episode (``feedback.outcome_as: image``): for Tx the
        source and the receiver's drawing, for Rx the true source. Captions say what each image is; no evaluator words.
        """
        parts = [self._notebook(memory)]
        parts.append(("What happened in this episode:\n" + coach_view) if self.updater == "coach" and coach_view else ("What you did in this episode:\n" + episode_text))
        parts.append("Feedback:\n" + feedback_text if feedback_text else "No feedback was given for this episode.")
        if outcome_images:
            listing = "\n".join(f"Image {i}: {caption}." for i, (_, caption) in enumerate(outcome_images, 1))
            lesson = self.text[f"lesson_{agent}"]
            parts.append(f"After the episode you are shown these images:\n{listing}\nCompare them with the messages above and write, in your own words, what you learn about {lesson}.")
        parts.append(self._rules(memory))
        parts.append(self._format())
        images = [image_path] if image_path is not None and (agent == "tx" or self.updater == "coach") else []
        if outcome_images:
            images = [p for p, _ in outcome_images]
        hints = {"current": memory.plain(), "tags": tags, "success": success, "episode_label": memory.version + 1}
        return self._run("update", agent, "\n\n".join(parts), images, hints, seed)

    def update_batch(self, agent: str, memory: AgentMemory, episodes: Sequence[dict[str, Any]], *, seed: int | None = None,
                     table_text: str | None = None, table_pointer: bool = False) -> UpdateResult:
        """Rewrite the notes once after several episodes (``memory.reflect_every`` > 1).

        Each entry of ``episodes``: ``episode_text``, ``feedback_text``, ``coach_view``, ``tags``, ``success`` and
        ``outcome_images`` ((path, caption) pairs). All outcome images are shown together, numbered by episode, so a
        lesson has to hold across several different images instead of copying what one image contained.
        """
        n = len(episodes)
        blocks = []
        for k, ep in enumerate(episodes, 1):
            body = ep["coach_view"] if self.updater == "coach" and ep.get("coach_view") else ep["episode_text"]
            blocks.append(f"Episode {k}:\n{body}\nFeedback: {ep['feedback_text'] or 'none'}")
        who = "What happened" if self.updater == "coach" else "What you did"
        parts = [self._notebook(memory),
                 f"{who} in the last {n} episodes (each one showed a DIFFERENT image):\n\n" + "\n\n".join(blocks)]
        if table_text:
            what = "messages" if agent == "tx" else "episodes"
            parts.append("Your recent episodes and the evaluator's numbers, including the ones above:\n" + table_text +
                         (f"\nIn your notes, write what the correct {what} in the table have in common that the incorrect ones do not." if table_pointer else ""))
        images: list[Path] = []
        listing = []
        for k, ep in enumerate(episodes, 1):
            for path, caption in ep.get("outcome_images") or ():
                images.append(path)
                listing.append(f"Image {len(images)}: episode {k}, {caption}.")
        if listing:
            lesson = self.text[f"lesson_{agent}"]
            parts.append(f"After these {n} episodes you are shown these images:\n" + "\n".join(listing) +
                         f"\nCompare them with the messages above and write, in your own words, what you learn about {lesson}. "
                         "Look for what holds across several episodes, not for what one image contained.")
        elif self.updater == "coach" or agent == "tx":
            images = [ep["image_path"] for ep in episodes if ep.get("image_path") is not None]
        parts.append(self._rules(memory))
        parts.append(self._format())
        tags = sorted({t for ep in episodes for t in ep.get("tags") or []})
        successes = [ep.get("success") for ep in episodes]
        success = None if any(s is None for s in successes) else all(successes)
        hints = {"current": memory.plain(), "tags": tags, "success": success, "episode_label": memory.version + 1, "batch_size": n}
        return self._run("update", agent, "\n\n".join(parts), images, hints, seed)

    def summarize(self, agent: str, memory: AgentMemory, seed: int | None = None) -> UpdateResult:
        if self.notes_format == "free":
            user = "\n\n".join([
                f"This notebook is {memory.token_count()} tokens long; the limit is {memory.max_tokens}. Shorten it to well under the limit, "
                "keeping what is still useful to you.",
                self._notebook(memory, "Notebook"),
                _FREE_FORMAT,
            ])
            return self._run("summarize", agent, user, [], {"current": memory.plain(), "max_tokens": memory.max_tokens}, seed)
        user = "\n\n".join([
            f"This notebook is {memory.token_count()} tokens long; the limit is {memory.max_tokens}. Compress it to well under the limit: "
            "merge duplicates, generalise repeated lessons into one rule, drop stale or minor items, and keep every convention that is still in use.",
            "Notebook (JSON):\n" + json.dumps(memory.plain(), ensure_ascii=False),
            _FORMAT,
        ])
        return self._run("summarize", agent, user, [], {"current": memory.plain(), "max_tokens": memory.max_tokens}, seed)
