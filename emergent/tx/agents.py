"""Transmitter adapters. The original ``transmitter`` package is reused, not rewritten.

* ``TemplateTx``: image -> attributes (vision model via the shared backend with
  the existing ``transmitter/prompts/visual_extraction.txt`` prompt, or the
  existing ground-truth ``MockExtractor``) -> one of the existing deterministic
  encoders (``natural_language``, ``json``, ``vector``). These are fixed
  reference schemes and cannot adapt.
* ``LLMFreeTx`` (new mode ``llm_free``): the LLM looks at the image and writes
  its own message. It is optionally told the token budget and shown the
  episode memory. This is the mode in which a convention can emerge.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from transmitter.communication import json_format, natural_language, vector_format
from transmitter.dataset.schema import ImageAttributes
from transmitter.model.adapter import MockExtractor

from emergent.agent_memory import AgentContext
from emergent.llm.base import ChatMessage, GenerationConfig, LLMBackend
from emergent.memory import SharedMemory
from emergent.rx.parsing import extract_json_object, unwrap_objects

TEMPLATE_MODES = ("natural_language", "json", "vector")
TX_MODES = ("llm_free", *TEMPLATE_MODES)
_EXTRACTION_PROMPT = Path(__file__).resolve().parents[2] / "transmitter" / "prompts" / "visual_extraction.txt"
_FREE_SYSTEM_PROMPT = Path(__file__).with_name("prompts") / "free_form_system.txt"

_ENCODERS = {
    "natural_language": natural_language.encode,
    "json": json_format.encode,
    "vector": lambda attrs: json.dumps(vector_format.encode(attrs), separators=(",", ":")),
}


@dataclass
class TxOutput:
    """Everything Tx produced for one episode. ``message`` is sent unchanged to the channel."""

    mode: str
    message: str
    raw_outputs: list[str]
    latency_seconds: float
    extracted_objects: list[dict[str, str]] | None = None
    errors: list[str] = field(default_factory=list)
    prompt: str | None = None
    prompt_messages: list[dict[str, Any]] = field(default_factory=list)  # the exact chat(s) sent, incl. injected memory
    output_token_count: int | None = None
    reasoning: str | None = None  # tx.reason_first: Tx's private reasoning before its message (never sent)


_DETAIL_LINE = "Describe the photo with as much detail as you can, so that your partner can recreate it."
_REASON_MARK = "MESSAGE:"
_REASON_INSTRUCTION = ("First write your private reasoning after the line THINKING: (the receiver never sees it, and it is not part of your message). "
                       f"Then write the line {_REASON_MARK} followed by your message for the receiver. Only the text after {_REASON_MARK} is sent.")


def split_reasoning(text: str) -> tuple[str | None, str | None]:
    """(reasoning, message) from a reply in the THINKING: / MESSAGE: format; message None when the marker is missing."""
    upper = text.upper()
    at = upper.rfind(_REASON_MARK)
    if at < 0:
        return None, None
    reasoning = text[:at].strip()
    if reasoning.upper().startswith("THINKING:"):
        reasoning = reasoning[len("THINKING:"):].strip()
    message = text[at + len(_REASON_MARK):].strip()
    for left, right in (("<<<", ">>>"), ('"', '"'), ("'", "'")):
        if len(message) >= len(left) + len(right) and message.startswith(left) and message.endswith(right):
            message = message[len(left):-len(right)].strip()
    return reasoning or None, message


class TxAgent(Protocol):
    mode: str

    def transmit(self, image_path: Path, ground_truth: ImageAttributes, *, token_budget: int | None, memory: SharedMemory, generation: GenerationConfig, context: AgentContext | None = None) -> TxOutput: ...


class TemplateTx:
    """Existing Tx pipeline: extract attributes, then apply a fixed template encoder.

    ``ground_truth`` is used only when ``extractor == "ground_truth"`` (the
    existing ``MockExtractor`` baseline). The backend extractor sees only the image.
    """

    def __init__(self, mode: str, backend: LLMBackend, extractor: str = "backend", max_retries: int = 2) -> None:
        if mode not in TEMPLATE_MODES:
            raise ValueError(f"template mode must be one of {TEMPLATE_MODES}")
        if extractor not in ("backend", "ground_truth"):
            raise ValueError("extractor must be 'backend' or 'ground_truth'")
        self.mode, self.backend, self.extractor, self.max_retries = mode, backend, extractor, max_retries

    def _extract(self, image_path: Path, ground_truth: ImageAttributes, generation: GenerationConfig) -> tuple[ImageAttributes | None, list[str], list[str], float]:
        if self.extractor == "ground_truth":
            attributes, seconds = MockExtractor().extract(image_path, ground_truth)
            return attributes, [], [], seconds
        prompt = _EXTRACTION_PROMPT.read_text(encoding="utf-8")
        raws, errors, total = [], [], 0.0
        self._last_chat = [ChatMessage("user", prompt, (image_path,))]
        for attempt in range(self.max_retries + 1):
            config = GenerationConfig(generation.temperature, generation.top_p, generation.max_new_tokens, None if generation.seed is None else generation.seed + attempt)
            result = self.backend.generate(self._last_chat, config, task="tx_extract")
            raws.append(result.text)
            total += result.latency_seconds
            try:
                objects = unwrap_objects(json.loads(extract_json_object(result.text) or ""))
                if objects is None:
                    raise ValueError('expected {"objects": [...]}')
                data = {"image_id": image_path.stem, "objects": objects}  # the model cannot know the file id
                return ImageAttributes.from_dict(data), raws, errors, total
            except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError) as error:
                errors.append(f"attempt {attempt}: {type(error).__name__}: {error}")
        return None, raws, errors, total

    def transmit(self, image_path: Path, ground_truth: ImageAttributes, *, token_budget: int | None, memory: SharedMemory, generation: GenerationConfig, context: AgentContext | None = None) -> TxOutput:
        del token_budget, memory, context  # fixed templates cannot adapt; the channel enforces the budget
        self._last_chat: list[ChatMessage] = []
        attributes, raws, errors, seconds = self._extract(image_path, ground_truth, generation)
        chat = _chat_log(self._last_chat)
        if attributes is None:
            return TxOutput(self.mode, "", raws, seconds, None, errors + ["extraction failed; empty message sent"], None, chat)
        return TxOutput(self.mode, _ENCODERS[self.mode](attributes), raws, seconds, [o.to_dict() for o in attributes.objects], errors, None, chat)


class LLMFreeTx:
    """The LLM writes the message itself (mode ``llm_free``)."""

    mode = "llm_free"

    def __init__(self, backend: LLMBackend, inform_budget: bool = True, system_prompt_path: Path = _FREE_SYSTEM_PROMPT, system_prompt: str | None = None,
                 token_cost: float | None = None, detail_within_limit: bool = False, reason_first: bool = False) -> None:
        self.backend = backend
        self.inform_budget = inform_budget
        self.detail_within_limit = detail_within_limit  # tx.detail_within_limit: the "as much detail" line names the limit (only when there is one)
        self.reason_first = reason_first  # tx.reason_first: private reasoning first, then the message after MESSAGE:
        self.token_cost = token_cost  # evaluation.token_cost: Tx is told the price of each token (stage-2 soft length pressure)
        self.system_prompt = system_prompt if system_prompt is not None else system_prompt_path.read_text(encoding="utf-8")

    def system_prompt_for(self, token_budget: int | None) -> str:
        system = self.system_prompt
        if self.detail_within_limit and token_budget is not None and _DETAIL_LINE in system:
            system = system.replace(_DETAIL_LINE, f"Describe the photo with as much detail as you can within the limit: only the first {token_budget} tokens "
                                                  "of your message reach your partner, who must recreate the photo from them.")
        if self.reason_first:
            system = system.replace("Reply with the message only: no preamble and no explanation.", "Reply in the format the instructions below ask for.")
        return system

    def build_user_prompt(self, token_budget: int | None, memory: SharedMemory, context: AgentContext | None = None) -> str:
        parts = [*(context.tx_block() if context else []), "Write your message for the receiver."]
        if token_budget is not None and self.inform_budget:
            parts.append(f"The channel only carries the first {token_budget} tokens of your message; anything after that is cut off.")
        if self.token_cost:
            parts.append(f"Every token of your message costs {self.token_cost:g} points: each episode scores 1 if the reconstruction is correct and 0 if not, "
                         f"minus {self.token_cost:g} for each token you send.")
        history = memory.tx_view()
        if history:
            parts.append("Recent episodes with the same partner (you may reuse or shorten conventions that worked):\n" + history)
        if self.reason_first:
            parts.append(_REASON_INSTRUCTION)
        return "\n\n".join(parts)

    def transmit(self, image_path: Path, ground_truth: Any, *, token_budget: int | None, memory: SharedMemory, generation: GenerationConfig, context: AgentContext | None = None) -> TxOutput:
        del ground_truth  # never used: the real model only sees the image
        user_prompt = self.build_user_prompt(token_budget, memory, context)
        hints: dict[str, Any] = {"token_budget": token_budget if self.inform_budget else None, "history_len": memory.total_added if memory.enabled else 0, "context_text": context.text() if context else "",
                                 "reason_first": self.reason_first}
        chat = [ChatMessage("system", self.system_prompt_for(token_budget)), ChatMessage("user", user_prompt, (image_path,))]
        result = self.backend.generate(chat, generation, task="tx_free", hints=hints)
        if not self.reason_first:
            return TxOutput(self.mode, result.text.strip(), [result.text], result.latency_seconds, None, [], user_prompt, _chat_log(chat), result.output_token_count)
        raws, errors, seconds, tokens = [result.text], [], result.latency_seconds, result.output_token_count or 0
        reasoning, message = split_reasoning(result.text)
        if message is None:  # one retry with a reminder of the format, then the last line of the reply
            errors.append(f"no {_REASON_MARK} line in the reply; asked again")
            retry = [*chat, ChatMessage("assistant", result.text), ChatMessage("user", f"Write your message for the receiver now, on one line starting with {_REASON_MARK}")]
            again = self.backend.generate(retry, generation, task="tx_free", hints={**hints, "retry": True})
            raws.append(again.text)
            seconds += again.latency_seconds
            tokens += again.output_token_count or 0
            reasoning_2, message = split_reasoning(again.text)
            reasoning = reasoning or reasoning_2
            if message is None:
                lines = [line.strip() for line in again.text.splitlines() if line.strip()]
                message = lines[-1] if lines else ""
                errors.append(f"no {_REASON_MARK} line after the retry; sent the last line of the reply")
            chat = retry
        return TxOutput(self.mode, message, raws, seconds, None, errors, user_prompt, _chat_log(chat), tokens, reasoning)


def _chat_log(messages: list[ChatMessage]) -> list[dict[str, Any]]:
    return [{"role": m.role, "content": m.content, "images": [str(p) for p in m.images]} for m in messages]


def build_tx(mode: str, backend: LLMBackend, cfg: dict[str, Any], system_prompt: str | None = None, token_cost: float | None = None) -> TxAgent:
    """Create the Tx agent for one mode from the ``tx`` config section. ``system_prompt`` comes from the task plugin."""
    if mode == "llm_free":
        return LLMFreeTx(backend, inform_budget=bool(cfg.get("inform_budget", True)), system_prompt=system_prompt, token_cost=token_cost,
                         detail_within_limit=bool(cfg.get("detail_within_limit", False)), reason_first=bool(cfg.get("reason_first", False)))
    return TemplateTx(mode, backend, extractor=cfg.get("extractor", "backend"), max_retries=int(cfg.get("max_retries", 2)))
