"""Receiver agent: text message in, structured reconstruction out. Rx never sees an image.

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

_SYSTEM_PROMPT = Path(__file__).with_name("prompts") / "system.txt"


@dataclass
class RxOutput:
    """All attempts and the final reconstruction for one episode.

    ``fallback`` is ``None`` (first valid answer used), ``"partial"`` (no attempt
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

    @property
    def reconstruction(self) -> Any:
        return self.objects


class RxAgent:
    """Asks the shared backend for a reconstruction, validating and retrying."""

    def __init__(self, backend: LLMBackend, max_retries: int = 2, max_objects: int = 10, system_prompt_path: Path = _SYSTEM_PROMPT, task: Any = None) -> None:
        if task is None:
            from emergent.tasks.shapes import ShapesTask

            task = ShapesTask(max_objects)
        self.backend = backend
        self.task = task
        self.max_retries = max_retries
        self.max_objects = max_objects
        self.system_prompt = task.rx_system_prompt() if system_prompt_path == _SYSTEM_PROMPT else system_prompt_path.read_text(encoding="utf-8")

    @staticmethod
    def build_user_prompt(message: str, memory: SharedMemory | None, context: AgentContext | None = None) -> str:
        parts = list(context.rx_block()) if context else []
        history = memory.rx_view() if memory is not None else None
        if history:
            parts.append("Recent episodes with the same partner:\n" + history)
        parts.append(f"Message from the transmitter:\n<<<\n{message}\n>>>\n\nReply with the JSON object only.")
        return "\n\n".join(parts)

    def receive(self, message: str, *, memory: SharedMemory | None = None, generation: GenerationConfig, context: AgentContext | None = None) -> RxOutput:
        """Never raises on bad model output; failures are recorded in the result."""
        user_prompt = self.build_user_prompt(message, memory, context)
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
                result = self.backend.generate(chat, config, task="rx", hints=hints)
            except Exception as error:  # a backend crash must not kill the run
                errors.append(f"attempt {attempt}: backend error {type(error).__name__}: {error}")
                per_attempt.append([f"backend error {type(error).__name__}: {error}"])
                continue
            latency += result.latency_seconds
            raws.append(result.text)
            outcome = self.task.parse(result.text)
            parsed.append(outcome)
            per_attempt.append(list(outcome.errors))
            if outcome.valid:
                return RxOutput(raws, outcome.value, True, attempt + 1, errors, None, latency, user_prompt, log(), per_attempt)
            errors.append(f"attempt {attempt}: " + "; ".join(outcome.errors))
            chat = [*chat, ChatMessage("assistant", result.text), ChatMessage("user", "Your reply was invalid: " + "; ".join(outcome.errors) + ". Every value must be exactly one of the allowed values: if the message uses a word that is not allowed, choose the closest allowed value. Reply again with ONLY the JSON object in the required format.")]
        best = max(parsed, key=lambda p: p.size, default=None)
        if best is not None and best.size:
            return RxOutput(raws, best.value, False, len(raws), errors, "partial", latency, user_prompt, log(), per_attempt)
        return RxOutput(raws, self.task.empty_reconstruction(), False, len(raws), errors, "empty", latency, user_prompt, log(), per_attempt)
