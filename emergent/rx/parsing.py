"""Robust parsing and validation of Rx output into the shared attribute schema.

The schema is the same one the Tx dataset uses (``transmitter.dataset.schema``),
so a reconstruction renders with exactly the same drawing code as the source.
Common harmless variants (code fences, prose around the JSON, ``color``,
``center``, ``top-left``...) are normalised. Anything else is reported as an
error so the agent can retry.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from transmitter.dataset.schema import COLOURS, POSITIONS, SHAPES, SIZES, ShapeObject

ALLOWED: dict[str, tuple[str, ...]] = {"shape": SHAPES, "colour": COLOURS, "position": POSITIONS, "size": SIZES}
_KEY_SYNONYMS = {"color": "colour", "type": "shape", "location": "position", "pos": "position"}
_VALUE_SYNONYMS = {
    "center": "centre", "middle": "centre", "centre": "centre", "centered": "centre", "centred": "centre",
    "top-left": "upper-left", "top-right": "upper-right", "bottom-left": "lower-left", "bottom-right": "lower-right",
    "left-upper": "upper-left", "right-upper": "upper-right", "left-lower": "lower-left", "right-lower": "lower-right",
    "big": "large",
}


@dataclass
class ParseResult:
    """Valid objects found, plus errors. ``valid`` is True only if there were no errors."""

    objects: list[ShapeObject] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.errors

    def objects_as_dicts(self) -> list[dict[str, str]]:
        return [obj.to_dict() for obj in self.objects]


def extract_json_object(text: str) -> str | None:
    """Return the first balanced ``{...}`` or ``[...]`` block in ``text``, ignoring braces inside strings."""
    start = next((i for i, ch in enumerate(text) if ch in "{["), None)
    if start is None:
        return None
    stack: list[str] = []
    in_string = escaped = False
    for index in range(start, len(text)):
        ch = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack or stack.pop() != ch:
                return None
            if not stack:
                return text[start: index + 1]
    return None


def _normalise_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    cleaned = "-".join(value.strip().lower().replace("_", " ").split())
    return _VALUE_SYNONYMS.get(cleaned, cleaned)


def close_truncated_json(text: str) -> str | None:
    """Complete a JSON block that stops before its last closing brackets.

    Qwen2.5-VL-7B in 4-bit often ends the memory notebook with ``...]`` and drops the
    final ``}``. If the block starting at the first ``{``/``[`` ends outside a string with
    only closers missing, return it with those closers appended; otherwise ``None``.
    Callers must log that a repair happened.
    """
    start = next((i for i, ch in enumerate(text) if ch in "{["), None)
    if start is None:
        return None
    stack: list[str] = []
    in_string = escaped = False
    end = len(text.rstrip())
    for ch in text[start:end]:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack or stack.pop() != ch:
                return None
            if not stack:
                return None  # already complete: nothing to repair
    if in_string or not stack:
        return None
    return text[start:end] + "".join(reversed(stack))


def unwrap_objects(data):
    """Accept ``{"objects": [...]}``, a bare list of objects, or a one-item list wrapping either.

    Larger models often answer ``[{"image_id": ..., "objects": [...]}]``. Returns the object
    list, or ``None`` if the shape is not recognised.
    """
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict) and "objects" in data[0]:
        data = data[0]
    if isinstance(data, dict):
        data = data.get("objects")
    return data if isinstance(data, list) else None


def parse_reconstruction(text: str, max_objects: int = 10) -> ParseResult:
    """Parse raw model output. Invalid objects are skipped and reported in ``errors``."""
    result = ParseResult()
    block = extract_json_object(text)
    if block is None:
        result.errors.append("no complete JSON object found")
        return result
    try:
        data = json.loads(block)
    except json.JSONDecodeError as error:
        result.errors.append(f"invalid JSON: {error.msg}")
        return result
    items = unwrap_objects(data)
    if not isinstance(items, list):
        result.errors.append('expected {"objects": [...]}')
        return result
    if len(items) > max_objects:
        result.errors.append(f"too many objects ({len(items)} > {max_objects}); extra objects dropped")
        items = items[:max_objects]
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            result.errors.append(f"object {index} is not a JSON object")
            continue
        normalised = {_KEY_SYNONYMS.get(str(k).strip().lower(), str(k).strip().lower()): _normalise_value(v) for k, v in item.items()}
        problems = []
        for key, allowed in ALLOWED.items():
            if key not in normalised:
                problems.append(f"object {index} is missing '{key}'")
            elif normalised[key] not in allowed:
                problems.append(f"object {index} has invalid {key}={normalised[key]!r} (allowed: {', '.join(allowed)})")
        if problems:
            result.errors.extend(problems)
            continue
        result.objects.append(ShapeObject(**{key: normalised[key] for key in ALLOWED}))
    return result


def off_vocabulary_values(text: str, max_objects: int = 10) -> list[dict[str, Any]] | None:
    """Values outside the allowed vocabulary, when that is the ONLY problem with ``text``.

    Returns ``[{"index", "key", "value", "allowed"}, ...]``, or ``None`` if the output has any
    other problem (no JSON, missing keys, too many objects...) or no off-vocabulary value.
    """
    block = extract_json_object(text)
    try:
        items = unwrap_objects(json.loads(block)) if block else None
    except json.JSONDecodeError:
        return None
    if not items or len(items) > max_objects:
        return None
    found = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            return None
        normalised = {_KEY_SYNONYMS.get(str(k).strip().lower(), str(k).strip().lower()): _normalise_value(v) for k, v in item.items()}
        for key, allowed in ALLOWED.items():
            if key not in normalised or not isinstance(normalised[key], str):
                return None
            if normalised[key] not in allowed:
                found.append({"index": index, "key": key, "value": normalised[key], "allowed": list(allowed)})
    return found or None


def replace_values(text: str, choices: list[dict[str, Any]]) -> str:
    """``text``'s objects with ``choices`` (``off_vocabulary_values`` entries plus ``chosen``) applied, as JSON."""
    items = unwrap_objects(json.loads(extract_json_object(text) or ""))
    objects = [{_KEY_SYNONYMS.get(str(k).strip().lower(), str(k).strip().lower()): _normalise_value(v) for k, v in item.items()} for item in items]
    for choice in choices:
        objects[choice["index"]][choice["key"]] = choice["chosen"]
    return json.dumps({"objects": objects})


def match_allowed(answer: str, allowed: list[str]) -> str | None:
    """The allowed value named in a one-word answer; ``None`` if none or several are named."""
    cleaned = _normalise_value(answer.strip().strip("`'\".,:;!").strip())
    if cleaned in allowed:
        return cleaned
    text = answer.lower()
    # whole words only, hyphens included: "bottom-center" must not be read as "center"
    hits = {value for value in allowed for variant in {value, value.replace("-", " "), value.replace("centre", "center")}
            if re.search(r"(?<![\w-])" + re.escape(variant) + r"(?![\w-])", text)}
    return hits.pop() if len(hits) == 1 else None
