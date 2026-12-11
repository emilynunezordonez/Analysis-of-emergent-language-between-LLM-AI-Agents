"""Receiver agent: text message in, reconstruction out (stage 1: JSON shapes; stage 2: an image prompt). Rx never sees the source during the exchange.

The reconstruction format, its parser and its renderer belong to the task plugin
(``emergent.tasks``). For stage 1 (shapes) the output is JSON in the dataset's
attribute schema, rendered with the dataset's own drawing code, so a perfect
message gives a pixel-identical image and attribute accuracy is exact. A
stage-2 plugin (photos) brings its own format behind the same interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from emergent.agent_memory import AgentContext
from emergent.llm.base import ChatMessage, GenerationConfig, LLMBackend
from emergent.memory import SharedMemory
from emergent.rx.parsing import match_allowed

_SYSTEM_PROMPT = Path(__file__).with_name("prompts") / "system.txt"


@dataclass
class RxOutput:
    """All attempts and the final reconstruction for one episode.

    ``fallback`` is ``None`` (first valid answer used), ``"choice"`` (every attempt used a
    value outside the vocabulary; Rx then picked the closest allowed value in a fresh
    one-question chat per value, see ``value_choices``; the result is valid), ``"partial"`` (no attempt
    was fully valid; the usable part of the best attempt is kept) or
    ``"empty"`` (nothing usable; an empty reconstruction is rendered).
    ``objects`` is the reconstruction (named for the stage-1 shapes task).
    """

    raw_outputs: list[str]
    objects: Any
    valid: bool
    attempts: int
    errors: list[str] = field(default_factory=list)
    fallback: str | None = None
    latency_seconds: float = 0.0
    prompt: str = ""
    prompt_messages: list[dict[str, Any]] = field(default_factory=list)  # the full chat incl. retries
    parse_errors_per_attempt: list[list[str]] = field(default_factory=list)
    value_choices: list[dict[str, Any]] = field(default_factory=list)  # the re-asked values, prompts and answers
    output_token_count: int | None = None  # of the last attempt, in the model's tokenizer

    @property
    def reconstruction(self) -> Any:
        return self.objects


class RxAgent:
    """Asks the shared backend for a reconstruction, validating and retrying."""

    def __init__(self, backend: LLMBackend, max_retries: int = 2, max_objects: int = 10, system_prompt_path: Path = _SYSTEM_PROMPT, task: Any = None, mode: str = "llm") -> None:
        """``mode="passthrough"`` (stage-2 calibration): no model call; the received message itself is parsed as the reconstruction."""
        if task is None:
            from emergent.tasks.shapes import ShapesTask

            task = ShapesTask(max_objects)
        self.backend = backend
        self.task = task
        self.mode = mode
        self.max_retries = max_retries
        self.max_objects = max_objects
        self.system_prompt = task.rx_system_prompt() if system_prompt_path == _SYSTEM_PROMPT else system_prompt_path.read_text(encoding="utf-8")

    @staticmethod
    def build_user_prompt(message: str, memory: SharedMemory | None, context: AgentContext | None = None, reply_instruction: str = "Reply with the JSON object only.") -> str:
        parts = list(context.rx_block()) if context else []
        history = memory.rx_view() if memory is not None else None
        if history:
            parts.append("Recent episodes with the same partner:\n" + history)
        parts.append(f"Message from the transmitter:\n<<<\n{message}\n>>>\n\n{reply_instruction}")
        return "\n\n".join(parts)

    def receive(self, message: str, *, memory: SharedMemory | None = None, generation: GenerationConfig, context: AgentContext | None = None) -> RxOutput:
        """Never raises on bad model output; failures are recorded in the result."""
        if self.mode == "passthrough":
            outcome = self.task.parse(message)
            value = outcome.value if outcome.value is not None else self.task.empty_reconstruction()
            return RxOutput([], value, outcome.valid, 0, list(outcome.errors), None if outcome.valid else "empty", 0.0, "(passthrough: no Rx model)", [], [])
        user_prompt = self.build_user_prompt(message, memory, context, getattr(self.task, "rx_reply_instruction", "Reply with the JSON object only."))
        backend_task = getattr(self.task, "rx_backend_task", "rx")
        last_tokens: int | None = None
        chat = [ChatMessage("system", self.system_prompt), ChatMessage("user", user_prompt)]
        raws: list[str] = []
        errors: list[str] = []
        per_attempt: list[list[str]] = []
        parsed = []
        latency = 0.0
        hints = {"message": message, "context_text": context.text() if context else ""}

        def log() -> list[dict[str, Any]]:
            return [{"role": m.role, "content": m.content, "images": [str(p) for p in m.images]} for m in chat]

        for attempt in range(self.max_retries + 1):
            seed = None if generation.seed is None else generation.seed + 1000 * attempt
            config = GenerationConfig(generation.temperature, generation.top_p, generation.max_new_tokens, seed)
            try:
                result = self.backend.generate(chat, config, task=backend_task, hints=hints)
            except Exception as error:  # a backend crash must not kill the run
                errors.append(f"attempt {attempt}: backend error {type(error).__name__}: {error}")
                per_attempt.append([f"backend error {type(error).__name__}: {error}"])
                continue
            latency += result.latency_seconds
            raws.append(result.text)
            last_tokens = result.output_token_count
            outcome = self.task.parse(result.text)
            parsed.append(outcome)
            per_attempt.append(list(outcome.errors))
            if outcome.valid:
                return RxOutput(raws, outcome.value, True, attempt + 1, errors, None, latency, user_prompt, log(), per_attempt, output_token_count=last_tokens)
            errors.append(f"attempt {attempt}: " + "; ".join(outcome.errors))
            retry = getattr(self.task, "rx_retry_instruction", None) or ("Your reply was invalid: " + "; ".join(outcome.errors) + ". Every value must be exactly one of the allowed values: if the message uses a word that is not allowed, choose the closest allowed value. Reply again with ONLY the JSON object in the required format.")
            chat = [*chat, ChatMessage("assistant", result.text), ChatMessage("user", retry)]
        if raws and hasattr(self.task, "off_vocabulary"):
            chosen, choices, seconds = self._choose_values(message, raws[-1], generation)
            latency += seconds
            if chosen is not None:
                return RxOutput(raws, chosen.value, True, len(raws), errors, "choice", latency, user_prompt, log(), per_attempt, choices, last_tokens)
            if choices:
                errors.append("value choice failed: " + "; ".join(f"{c['key']}={c['value']!r} -> {c['answer']!r}" for c in choices))
        else:
            choices = []
        best = max(parsed, key=lambda p: p.size, default=None)
        if best is not None and best.size:
            return RxOutput(raws, best.value, False, len(raws), errors, "partial", latency, user_prompt, log(), per_attempt, choices, last_tokens)
        return RxOutput(raws, self.task.empty_reconstruction(), False, len(raws), errors, "empty", latency, user_prompt, log(), per_attempt, choices, last_tokens)

    def _choose_values(self, message: str, raw: str, generation: GenerationConfig) -> tuple[Any, list[dict[str, Any]], float]:
        """Re-ask each off-vocabulary value in a fresh chat (without the earlier answer, which anchors the model)."""
        questions = self.task.off_vocabulary(raw)
        if not questions:
            return None, [], 0.0
        choices, seconds = [], 0.0
        for q in questions:
            prompt = (f"Message from the transmitter:\n<<<\n{message}\n>>>\n\n"
                      f"You read the {q['key']} of object {q['index']} as {q['value']!r}, but it must be exactly one of: {', '.join(q['allowed'])}. "
                      f"Which one of these is closest to what the message describes? Reply with only that one value.")
            chat = [ChatMessage("system", self.system_prompt), ChatMessage("user", prompt)]
            config = GenerationConfig(generation.temperature, generation.top_p, 16, generation.seed)
            try:
                result = self.backend.generate(chat, config, task="rx_choice", hints={**q, "message": message})
                answer = result.text
                seconds += result.latency_seconds
            except Exception as error:  # noqa: BLE001
                answer = f"backend error {type(error).__name__}: {error}"
            chosen = match_allowed(answer, q["allowed"])
            choices.append({**q, "prompt": prompt, "answer": answer, "chosen": chosen})
            if chosen is None:
                return None, choices, seconds
        outcome = self.task.with_choices(raw, choices)
        return (outcome if outcome.valid else None), choices, seconds
