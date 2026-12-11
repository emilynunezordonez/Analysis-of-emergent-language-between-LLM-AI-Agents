"""Deterministic mock LLM for dry runs and tests (no GPU, no network).

IMPORTANT: everything this backend produces is *scripted*. Its messages, its
"convention drift" under memory, and its parsing errors are simulations built to
exercise the pipeline and analysis code. Results from mock runs are not
experimental findings about LLM communication.

Behaviour per task:

* ``tx_extract`` / ``tx_free``: the mock cannot see pixels, so it reads the
  dataset's ``metadata.json`` next to the image (an oracle, exactly like the
  existing ``transmitter.model.adapter.MockExtractor``).
* ``tx_free`` picks a verbosity level: 0 English, 1 telegraphic, 2 spaced codes,
  3 compact codes. It picks the most verbose level that fits an announced token
  budget, and drifts towards compact codes as shared history grows (simulated
  convention formation). ``temperature > 0`` adds lexical variation to English.
* ``rx``: a rule-based decoder that understands all mock levels and the three
  template formats (natural language, JSON, vector), including truncated ones.
  Missing attributes are filled with fixed guesses. With ``malformed_rate`` it
  sometimes emits invalid output, to exercise the receiver's retry logic.
* ``judge``: scores attribute agreement on a 0-10 scale.
* ``coach``: turns the evaluator's own error tags (passed as hints) into feedback
  JSON. ``coach_malformed_rate`` makes it emit broken JSON, and
  ``coach_hallucination_rate`` makes it claim a wrong tag and an inflated
  verdict, to exercise parsing and the Coach-vs-evaluator check.
* ``memory_update`` / ``memory_summarize``: rewrites the notebook with one scripted
  rule per error tag ("Always state the size ...") and short success/failure lessons.
  The summary keeps the conventions and drops older lessons.
* Scripted learning: with ``tx_omit_rate > 0``, ``tx_free`` (levels 0-1) leaves out
  each attribute with that probability. It stops leaving out an attribute once its
  notes or last feedback flag it ("always state the size", "size ... wrong",
  "size_accuracy=0.00"). This is what makes mock conditions differ. It is a script,
  not evidence that feedback or memory helps a real model.
"""

from __future__ import annotations

import json
import random
import re
import time
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

from .base import ChatMessage, Generation, GenerationConfig

SIZE_CODE = {"small": "S", "medium": "M", "large": "L"}
COLOUR_CODE = {"red": "R", "blue": "B", "green": "G", "yellow": "Y"}
SHAPE_CODE = {"circle": "c", "square": "s", "triangle": "t"}
POSITION_CODE = {"centre": "C", "upper-left": "UL", "upper-right": "UR", "lower-left": "LL", "lower-right": "LR"}
DEFAULT_GUESS = {"shape": "circle", "colour": "red", "position": "centre", "size": "medium"}
_COMPACT = re.compile(r"^([SML])([RBGY])([cst])(C|UL|UR|LL|LR)$")


class MockTokenizer:
    """Crude BPE-like tokenizer: one optional leading space plus a lowercase or capitalised
    word, at most two capitals, one digit, or one other character.

    Like real BPE vocabularies (Qwen's included), it keeps common words whole
    but splits codes such as ``MRcLL`` and digit strings into several tokens.
    Ids are stable CRC32 hashes; ``decode(encode(text)) == text`` holds for any input.
    """

    name = "mock-regex-tokenizer-v2"
    vocab_size: int | None = None
    _pattern = re.compile(r"\s?(?:[A-Z]?[a-z]+|[A-Z]{1,2}|\d|\S)|\s+")

    def __init__(self) -> None:
        self._id_to_token: dict[int, str] = {}

    def _pieces(self, text: str) -> list[str]:
        return self._pattern.findall(text)

    def encode(self, text: str) -> list[int]:
        ids = []
        for piece in self._pieces(text):
            token_id = zlib.crc32(piece.encode("utf-8")) & 0x7FFFFFFF
            self._id_to_token[token_id] = piece
            ids.append(token_id)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self._id_to_token[i] for i in ids)

    def token_strings(self, ids: Sequence[int]) -> list[str]:
        return [self._id_to_token[i] for i in ids]


@lru_cache(maxsize=None)
def _metadata(root: str) -> dict[str, list[dict[str, str]]]:
    records = json.loads((Path(root) / "metadata.json").read_text(encoding="utf-8"))
    return {record["image_id"]: record["objects"] for record in records}


@lru_cache(maxsize=None)
def _photo_metadata(root: str) -> dict[str, dict[str, Any]]:
    records = json.loads((Path(root) / "metadata.json").read_text(encoding="utf-8"))
    return {record["image_id"]: record for record in records if "category" in record}


def photo_record(image_path: Path) -> dict[str, Any] | None:
    """The metadata record of a stage-2 photo (``<root>/images/<id>.jpg``), or None for other images."""
    try:
        return _photo_metadata(str(Path(image_path).parent.parent)).get(Path(image_path).stem)
    except (OSError, ValueError):
        return None


def photo_description(record: dict[str, Any], rng: random.Random | None) -> str:
    """Mock Tx message for a photo: built from the (analysis-only) labels; the real model only sees the photo."""
    attrs = [str(v) for v in record.get("attributes", {}).values()]
    if rng is not None:
        rng.shuffle(attrs)
    caption = record.get("caption") or ""
    return f"A photo of a {' '.join(attrs[:2])} {record['category']}. {caption}".replace("  ", " ").strip()


def oracle_objects(image_path: Path) -> list[dict[str, str]]:
    """Ground-truth objects for a dataset image (``<root>/images/<id>.png``)."""
    return _metadata(str(image_path.parent.parent))[image_path.stem]


def _position_phrase(position: str, rng: random.Random | None) -> str:
    if position == "centre":
        return rng.choice(["in the centre", "at the centre", "in the middle"]) if rng else "in the centre"
    vertical, horizontal = position.split("-")
    if rng and rng.random() < 0.3:
        vertical = {"upper": "top", "lower": "bottom"}[vertical]
    return f"in the {vertical}-{horizontal} corner"


def render_level(objects: list[dict[str, str]], level: int, rng: random.Random | None = None, omit: frozenset[str] = frozenset()) -> str:
    """Render objects at a mock verbosity level (0 English ... 3 compact codes).

    ``omit`` (levels 0-1 only) leaves those attributes out of the message (scripted sloppiness).
    """
    n = len(objects)
    get = lambda o, k: "" if k in omit else o[k]
    if level == 0:
        plural = "s" if n != 1 else ""
        intro_options = [f"There {'are' if n != 1 else 'is'} {n} shape{plural} on a white background.", f"I see {n} shape{plural}.", f"The image contains {n} shape{plural}."]
        intro = rng.choice(intro_options) if rng else intro_options[0]
        verbs = ["sits", "is", "appears"]
        sentences = []
        for o in objects:
            words = " ".join(w for w in (get(o, "size"), get(o, "colour"), get(o, "shape") or "object") if w)
            where = "" if "position" in omit else " " + (rng.choice(verbs) if rng else "sits") + " " + _position_phrase(o["position"], rng)
            sentences.append(f"A {words}{where}.")
        return " ".join([intro, *sentences])
    if level == 1:
        return f"{n}: " + "; ".join(" ".join(w for w in (get(o, "size"), get(o, "colour"), get(o, "shape"), get(o, "position")) if w) for o in objects)
    if level == 2:
        return "; ".join(f"{SIZE_CODE[o['size']]} {COLOUR_CODE[o['colour']]} {SHAPE_CODE[o['shape']]} {POSITION_CODE[o['position']]}" for o in objects)
    return " ".join(SIZE_CODE[o["size"]] + COLOUR_CODE[o["colour"]] + SHAPE_CODE[o["shape"]] + POSITION_CODE[o["position"]] for o in objects)


_WORDS = {
    **{word: ("shape", word) for word in SHAPE_CODE},
    **{word: ("colour", word) for word in COLOUR_CODE},
    **{word: ("size", word) for word in SIZE_CODE},
    "big": ("size", "large"), "tiny": ("size", "small"),
}
_CODES = {
    **{code: ("size", word) for word, code in SIZE_CODE.items()},
    **{code: ("colour", word) for word, code in COLOUR_CODE.items()},
    **{code: ("shape", word) for word, code in SHAPE_CODE.items()},
    **{code: ("position", word) for word, code in POSITION_CODE.items()},
}
_POSITION_PATTERNS = [
    (re.compile(r"\b(?:upper|top)[\s-]+left\b", re.I), " upper-left "),
    (re.compile(r"\b(?:upper|top)[\s-]+right\b", re.I), " upper-right "),
    (re.compile(r"\b(?:lower|bottom)[\s-]+left\b", re.I), " lower-left "),
    (re.compile(r"\b(?:lower|bottom)[\s-]+right\b", re.I), " lower-right "),
    (re.compile(r"\b(?:centre|center|middle)\b", re.I), " centre "),
]


def _complete(partial: dict[str, str]) -> dict[str, str]:
    return {key: partial.get(key, DEFAULT_GUESS[key]) for key in ("shape", "colour", "position", "size")}


def mock_decode(message: str, max_objects: int = 10) -> list[dict[str, str]]:
    """Rule-based reconstruction of objects from any mock or template message."""
    text = message.strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict) and isinstance(data.get("objects"), list):
            return [_complete({k: v for k, v in o.items() if isinstance(v, str)}) for o in data["objects"] if isinstance(o, dict)][:max_objects]
        if isinstance(data, list) and all(isinstance(v, int) for v in data):
            return _decode_vector(data, max_objects)
    except json.JSONDecodeError:
        pass
    if re.fullmatch(r"\[\s*(\d+\s*,\s*)*\d*\s*\]?", text):
        return _decode_vector([int(v) for v in re.findall(r"\d+", text)], max_objects)
    for pattern, replacement in _POSITION_PATTERNS:
        text = pattern.sub(replacement, text)
    objects: list[dict[str, str]] = []
    for segment in re.split(r"[.;:|{}\n]", text):
        partial: dict[str, str] = {}
        for token in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)?", segment):
            compact = _COMPACT.match(token)
            if compact:
                size, colour, shape, position = (_CODES[g][1] for g in compact.groups())
                objects.append({"shape": shape, "colour": colour, "position": position, "size": size})
                continue
            if token.lower() in POSITION_CODE:
                partial["position"] = token.lower()
            elif token.lower() in _WORDS:
                key, value = _WORDS[token.lower()]
                partial[key] = value
            elif token in _CODES:
                key, value = _CODES[token]
                partial[key] = value
        if partial:
            objects.append(_complete(partial))
    return objects[:max_objects]


def _decode_vector(values: list[int], max_objects: int) -> list[dict[str, str]]:
    if not values:
        return []
    reverse = [{v: k for k, v in mapping.items()} for mapping in ({"circle": 1, "square": 2, "triangle": 3}, {"red": 1, "blue": 2, "green": 3, "yellow": 4}, {"centre": 1, "upper-left": 2, "upper-right": 3, "lower-left": 4, "lower-right": 5}, {"small": 1, "medium": 2, "large": 3})]
    count = min(values[0], max_objects)
    objects = []
    for index in range(count):
        block = values[1 + 4 * index: 5 + 4 * index]
        partial = {key: reverse[i][code] for i, (key, code) in enumerate(zip(("shape", "colour", "position", "size"), block)) if code in reverse[i]}
        objects.append(_complete(partial))
    return objects


ATTRIBUTE_NAMES = ("shape", "colour", "position", "size")
_SUGGEST = {
    "shape": "Name the shape type (circle/square/triangle) for every object.",
    "colour": "Name the colour of every object.",
    "position": "Give the position (centre, upper-left, upper-right, lower-left, lower-right) of every object.",
    "size": "Give the size (small/medium/large) of every object.",
}


def _flagged(attribute: str, context: str) -> bool:
    """Scripted 'understanding' of notes/feedback: is this attribute flagged as a problem or a rule?"""
    names = r"(?:colou?r)" if attribute == "colour" else attribute
    text = context.lower()
    return bool(
        re.search(rf"always (?:state|include|give|mention|name)[^.\n]*\b{names}", text)
        or re.search(rf"\b{names}(?:_accuracy)?\b[^.\n]*(?:wrong|missing|incorrect|=0\.\d)", text)
        or re.search(rf"(?:wrong|missing|incorrect|omitted)[^.\n]*\b{names}\b", text)
    )


class MockBackend:
    """Scripted stand-in for the shared LLM; see module docstring."""

    def __init__(self, malformed_rate: float = 0.0, model_id: str = "mock-llm-v1", tx_omit_rate: float = 0.0, coach_malformed_rate: float = 0.0,
                 coach_hallucination_rate: float = 0.0, memory_malformed_rate: float = 0.0) -> None:
        self.model_id = model_id
        self.malformed_rate = malformed_rate
        self.tx_omit_rate = tx_omit_rate
        self.coach_malformed_rate = coach_malformed_rate
        self.coach_hallucination_rate = coach_hallucination_rate
        self.memory_malformed_rate = memory_malformed_rate
        self.tokenizer = MockTokenizer()

    def _level(self, objects: list[dict[str, str]], hints: Mapping[str, Any]) -> int:
        budget = hints.get("token_budget")
        level = 0
        if budget is not None:
            level = next((lv for lv in range(4) if len(self.tokenizer.encode(render_level(objects, lv))) <= budget), 3)
        history = int(hints.get("history_len", 0))
        return max(level, min(3, history // 4))

    def generate(
        self,
        messages: Sequence[ChatMessage],
        config: GenerationConfig,
        *,
        task: str,
        hints: Mapping[str, Any] | None = None,
    ) -> Generation:
        start = time.perf_counter()
        hints = dict(hints or {})
        rng = random.Random(config.seed if config.seed is not None else 0)
        images = [path for message in messages for path in message.images]
        if task == "tx_extract":
            text = json.dumps({"objects": oracle_objects(images[0])})
        elif task == "tx_free" and photo_record(images[0]) is not None:
            text = photo_description(photo_record(images[0]), rng if config.temperature > 0 else None)
        elif task == "tx_free":
            objects = oracle_objects(images[0])
            level = self._level(objects, hints)
            omit = frozenset(a for a in ATTRIBUTE_NAMES if rng.random() < self.tx_omit_rate and not _flagged(a, hints.get("context_text", ""))) if level <= 1 else frozenset()
            text = render_level(objects, level, rng if config.temperature > 0 else None, omit)
        elif task == "rx":
            text = self._rx(hints.get("message", ""), rng)
        elif task == "rx_prompt":
            if self.malformed_rate and rng.random() < self.malformed_rate:
                text = ""
            else:
                words = hints.get("message", "").split()
                text = "Prompt: " + " ".join(words[:40])
        elif task == "agent_score":
            similarity = float(hints.get("similarity") or 0.0)
            bias = {"tx": 1.5, "rx": 1.0, "judge": 0.0}.get(hints.get("role", "judge"), 0.0)  # agents over-rate their own work
            score = max(0.0, min(10.0, round(10 * similarity + bias, 1)))
            text = json.dumps({"score": score, "reason": "mock"}) if not (self.malformed_rate and rng.random() < self.malformed_rate) else f"I would say {score}/10."
        elif task == "judge":
            text = self._judge(hints.get("source_objects", []), hints.get("reconstruction_objects", []))
        elif task == "coach":
            text = self._coach(hints, rng)
        elif task == "memory_update":
            text = self._memory_update(hints, rng)
        elif task == "memory_summarize":
            text = self._memory_summarize(hints)
        elif task == "rx_choice":
            bad = set(str(hints.get("value", "")).replace("-", " ").split())
            allowed = list(hints.get("allowed", [""]))
            text = max(allowed, key=lambda v: len(bad & set(v.replace("-", " ").split())))
        else:
            raise ValueError(f"unknown mock task {task!r}")
        if task == "tx_free" and hints.get("reason_first") and not hints.get("retry"):  # the THINKING:/MESSAGE: format of tx.reason_first
            text = "THINKING: the photo shows " + text.split(".")[0] + ".\nMESSAGE: " + text
        return Generation(text, time.perf_counter() - start, len(self.tokenizer.encode(text)))

    def _coach(self, hints: Mapping[str, Any], rng: random.Random) -> str:
        roll = rng.random()
        if roll < self.coach_malformed_rate and hints.get("attempt", 0) == 0:
            return rng.choice(['{"assessment": "partial", "error_tags": ["wrong_size"', "The receiver did fine overall.", '{"assessment": "maybe", "error_tags": []}'])
        tags = [t for t in hints.get("evaluator_tags", []) if t != "none"]
        success = bool(hints.get("success"))
        assessment = "success" if success else ("failure" if len(tags) >= 3 or "malformed_output" in tags else "partial")
        if rng.random() < self.coach_hallucination_rate:
            wrong = [t for t in ("wrong_shape", "wrong_colour", "wrong_position", "wrong_size") if t not in tags]
            if wrong:
                tags.append(rng.choice(wrong))
            assessment = "success"
        attrs = [t[len("wrong_"):] for t in tags if t.startswith("wrong_") and t[len("wrong_"):] in ATTRIBUTE_NAMES]
        prescriptive = hints.get("level") == "prescriptive"
        if attrs:
            tx_missed = "The " + " and ".join(attrs) + " of some object was missing or wrong in what the receiver understood."
            rx_mis = "Your " + " and ".join(attrs) + " did not match; check whether the message stated it and follow the message literally."
        elif "wrong_count" in tags:
            tx_missed, rx_mis = "The number of objects was not clear.", "You produced a different number of objects than the message described."
        else:
            tx_missed, rx_mis = "Nothing important was missing.", "Nothing was misread."
        if hints.get("rx_sees_ground_truth") and not success:
            rx_mis += " The true image was: " + "; ".join(" ".join(o[k] for k in ("size", "colour", "shape", "position")) for o in hints.get("target", []))
        feedback = {
            "assessment": assessment,
            "error_tags": tags or ["none"],
            "tx_feedback": {"missed_or_confused": tx_missed, "keep": "Keep listing every object separately.", "suggestions": [_SUGGEST[a] for a in attrs] if prescriptive else []},
            "rx_feedback": {"misinterpreted": rx_mis, "do_differently": "Only guess attributes the message really leaves out.", "suggestions": ["Read every attribute word literally." ] if prescriptive and attrs else []},
            "overall": "Correct reconstruction." if success else "The reconstruction was not exact.",
        }
        text = json.dumps(feedback)
        return f"```json\n{text}\n```" if roll > 0.8 else text


    def _memory_update(self, hints: Mapping[str, Any], rng: random.Random) -> str:
        if rng.random() < self.memory_malformed_rate and hints.get("attempt", 0) == 0:
            return "I will remember to do better next time."
        current = {k: list(v) for k, v in hints.get("current", {}).items()}
        for key in ("conventions", "worked", "failed", "notes"):
            current.setdefault(key, [])
        agent = hints.get("agent", "tx")
        label = hints.get("episode_label", 0)
        for tag in hints.get("tags", []):
            attribute = tag[len("wrong_"):] if tag.startswith("wrong_") else None
            if attribute in ATTRIBUTE_NAMES:
                rule = f"Always state the {attribute} of every shape explicitly." if agent == "tx" else f"Always take the {attribute} of every shape literally from the message; do not guess it."
                if rule not in current["conventions"]:
                    current["conventions"].append(rule)
                current["failed"].append(f"Update {label}: the {attribute} was wrong.")
        if hints.get("success"):
            lesson = "Listing every shape with size, colour, type and position worked." if agent == "tx" else "Reading every attribute word literally worked."
            if lesson not in current["worked"]:
                current["worked"].append(lesson)
        elif hints.get("success") is False:
            current["notes"].append(f"Update {label}: reconstruction was not exact.")
        return json.dumps(current)


    def _memory_summarize(self, hints: Mapping[str, Any]) -> str:
        current = hints.get("current", {})
        return json.dumps({"conventions": list(current.get("conventions", [])), "worked": list(current.get("worked", []))[-1:], "failed": list(current.get("failed", []))[-2:], "notes": []})

    def _rx(self, message: str, rng: random.Random) -> str:
        payload = json.dumps({"objects": mock_decode(message)})
        roll = rng.random()
        if roll < self.malformed_rate:
            return rng.choice([
                "I am not sure what the shapes are.",
                payload[: max(1, len(payload) // 2)],
                re.sub(r'"shape": "\w+"', '"shape": "hexagon"', payload, count=1) if '"shape"' in payload else "{}}",
            ])
        if roll < self.malformed_rate + 0.2:
            return f"Here is my reconstruction:\n```json\n{payload}\n```"
        return payload

    @staticmethod
    def _judge(source: list[dict[str, str]], reconstruction: list[dict[str, str]]) -> str:
        keys = ("shape", "colour", "position", "size")
        matched = sum(max((sum(s[k] == r[k] for k in keys) for r in reconstruction), default=0) for s in source)
        score = 10 * matched / (4 * max(len(source), len(reconstruction), 1))
        return json.dumps({"score": round(score, 1), "reason": "mock attribute agreement"})

