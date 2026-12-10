"""Coach: a third LLM agent that reviews each finished episode and gives feedback to Tx and Rx.

Feedback levels (``feedback.level``):

* ``none``: no feedback at all (the baseline).
* ``scores_only``: no LLM Coach; each agent is shown the evaluator's scores.
* ``diagnostic``: the Coach says what went wrong and what to keep, without proposing
  wording. Any ``suggestions`` it returns anyway are stripped and logged.
* ``prescriptive``: the Coach may also suggest concrete wording or conventions.

The Coach is not the judge. Every reply is checked against the evaluator
(``check_against_evaluator``): tags it claims that the evaluator does not support
(hallucinated), evaluator tags it missed, and inflated or deflated verdicts. All of
this is logged next to the real scores.

``rx_sees_ground_truth: false`` means Rx's feedback must not reveal the source. The
Coach is told so, and a lexical guard (``guard_leaks``) redacts (or only flags)
true attribute values that Rx could not have learned from the message. The guard
is lexical, so a paraphrase can slip through; it is logged either way.
"""

from __future__ import annotations

import difflib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from emergent.llm.base import ChatMessage, GenerationConfig, LLMBackend
from emergent.rx.parsing import extract_json_object
from emergent.tasks.base import AMBIGUOUS, NO_ERROR, Item, Task

FEEDBACK_LEVELS = ("none", "scores_only", "diagnostic", "prescriptive")
ASSESSMENTS = ("success", "partial", "failure")
LEAK_POLICIES = ("redact", "flag")
_SYSTEM = Path(__file__).with_name("prompts") / "coach_system.txt"
_LEVEL_TEXT = {
    "diagnostic": (
        "Feedback level DIAGNOSTIC: say WHAT went wrong and what worked. Do NOT propose wording, codes, abbreviations, "
        "formats or example messages, and leave both \"suggestions\" lists empty. The agents must find their own way of fixing it."
    ),
    "prescriptive": (
        "Feedback level PRESCRIPTIVE: say what went wrong, and you MAY propose concrete wording, codes or conventions "
        "in the \"suggestions\" lists (at most 3 short items per agent)."
    ),
}
_RX_TEXT = {
    False: (
        "The receiver must NOT learn the true content of the image from you. In \"rx_feedback\", only talk about how it read the message "
        "(for example: it ignored a word, added something the message did not mention, guessed where the message was explicit). "
        "Never state the true values of anything in the image unless that value appears in the message itself."
    ),
    True: "You may tell the receiver what the true image contained.",
}
_TAG_ALIASES = {"wrong_color": "wrong_colour", "malformed": "malformed_output", "ambiguous": AMBIGUOUS, "correct": NO_ERROR, "no_error": NO_ERROR}


def score_summary(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Scalar evaluator scores, rounded; what the agents and the Coach are shown."""
    out: dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, bool) or value is None:
            out[key] = value
        elif isinstance(value, (int, float)):
            out[key] = round(float(value), 3) if isinstance(value, float) else value
    return out


def scores_text(metrics: Mapping[str, Any]) -> str:
    summary = score_summary(metrics)
    verdict = "CORRECT (success)" if summary.get("success") else "NOT correct (failure)"
    keys = [k for k in summary if k.endswith("_accuracy") or k in ("task_score", "count_correct", "ssim", "similarity", "similarity_rank", "message_tokens", "reward")]
    return f"The reconstruction was {verdict}. Evaluator scores: " + ", ".join(f"{k}={summary[k]:.2f}" if isinstance(summary[k], float) else f"{k}={summary[k]}" for k in keys)


def _norm_tag(tag: Any) -> str:
    text = "_".join(str(tag).strip().lower().replace("-", " ").split())
    return _TAG_ALIASES.get(text, text)


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    return [str(v).strip() for v in value if str(v).strip()] if isinstance(value, list) else []


@dataclass
class FeedbackParse:
    feedback: dict[str, Any] | None
    errors: list[str] = field(default_factory=list)  # hard: trigger a retry
    warnings: list[str] = field(default_factory=list)  # soft: logged only
    stripped_suggestions: dict[str, list[str]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.feedback is not None and not self.errors


def parse_feedback(text: str, vocabulary: Sequence[str], level: str) -> FeedbackParse:
    """Parse and validate a Coach reply. Never raises."""
    block = extract_json_object(text or "")
    if block is None:
        return FeedbackParse(None, ["no complete JSON object found"])
    try:
        data = json.loads(block)
    except json.JSONDecodeError as error:
        return FeedbackParse(None, [f"invalid JSON: {error.msg}"])
    if not isinstance(data, dict):
        return FeedbackParse(None, ["expected a JSON object"])
    errors, warnings = [], []
    assessment = _norm_tag(data.get("assessment", ""))
    if assessment not in ASSESSMENTS:
        errors.append(f"assessment must be one of {', '.join(ASSESSMENTS)}, got {data.get('assessment')!r}")
    tags = []
    for raw in data.get("error_tags", []) if isinstance(data.get("error_tags"), list) else [data.get("error_tags")] if data.get("error_tags") else []:
        tag = _norm_tag(raw)
        if tag in vocabulary:
            if tag not in tags:
                tags.append(tag)
        else:
            warnings.append(f"unknown error tag {raw!r} dropped")
    if not tags:
        errors.append(f"error_tags must contain at least one of {', '.join(vocabulary)}")
    if NO_ERROR in tags and len(tags) > 1:
        warnings.append("'none' combined with other tags; 'none' dropped")
        tags.remove(NO_ERROR)
    sections = {}
    for agent, fields in (("tx_feedback", ("missed_or_confused", "keep")), ("rx_feedback", ("misinterpreted", "do_differently"))):
        raw = data.get(agent)
        if not isinstance(raw, dict):
            errors.append(f"{agent} must be an object with keys {', '.join(fields)}, suggestions")
            raw = {}
        raw = dict(raw)
        for name in fields:  # tolerate near-miss keys such as "missed_or_confusing"
            if name not in raw:
                close = difflib.get_close_matches(name, [k for k in raw if isinstance(k, str) and k not in fields], n=1, cutoff=0.75)
                if close:
                    raw[name] = raw.pop(close[0])
                    warnings.append(f"{agent}.{close[0]} read as {name}")
        entry = {name: _text(raw.get(name)) for name in fields}
        for name in fields:
            if name not in raw:
                errors.append(f"{agent}.{name} is missing")
        entry["suggestions"] = _list(raw.get("suggestions", []))
        sections[agent] = entry
    stripped: dict[str, list[str]] = {}
    if level != "prescriptive":
        for agent in sections:
            if sections[agent]["suggestions"]:
                stripped[agent] = sections[agent]["suggestions"]
                sections[agent]["suggestions"] = []
                warnings.append(f"{agent}.suggestions given at level {level}; stripped")
    overall = _text(data.get("overall"))
    if not overall:
        warnings.append("overall comment missing")
    feedback = {"assessment": assessment if assessment in ASSESSMENTS else None, "error_tags": tags, **sections, "overall": overall}
    return FeedbackParse(feedback, errors, warnings, stripped)


def check_against_evaluator(feedback: Mapping[str, Any] | None, evaluator_tags: Sequence[str], success: bool, verifiable: Sequence[str]) -> dict[str, Any]:
    """Compare the Coach's claims with the evaluator (the ground truth)."""
    if feedback is None:
        return {"available": False}
    coach_tags = set(feedback.get("error_tags", []))
    truth = set(evaluator_tags) - {NO_ERROR}
    claimed = {t for t in coach_tags if t in verifiable}
    hallucinated = sorted(claimed - truth)
    missed = sorted(truth - coach_tags)
    assessment = feedback.get("assessment")
    return {
        "available": True,
        "evaluator_tags": sorted(evaluator_tags),
        "coach_tags": sorted(coach_tags),
        "hallucinated_tags": hallucinated,
        "missed_tags": missed,
        "unverifiable_tags": sorted(coach_tags - set(verifiable) - {NO_ERROR}),
        "tag_precision": (len(claimed & truth) / len(claimed)) if claimed else (1.0 if not truth else 0.0),
        "tag_recall": (len(claimed & truth) / len(truth)) if truth else 1.0,
        "assessment": assessment,
        "actual_success": success,
        "inflated": assessment == "success" and not success,
        "deflated": assessment == "failure" and success,
        "said_none_but_failed": NO_ERROR in coach_tags and not success,
        "consistent": not hallucinated and not missed and (assessment == "success") == success,
    }


def guard_leaks(texts: Mapping[str, Any], terms: Sequence[str], policy: str) -> tuple[dict[str, Any], list[str]]:
    """Find (and, with ``redact``, replace) leak terms in string or list-of-string values."""
    if not terms:
        return dict(texts), []
    pattern = re.compile(r"(?<![a-z])(" + "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)) + r")(?![a-z])", re.I)
    found: list[str] = []

    def fix(value: str) -> str:
        for match in pattern.findall(value):
            if match.lower() not in found:
                found.append(match.lower())
        return pattern.sub("[redacted]", value) if policy == "redact" else value

    out: dict[str, Any] = {}
    for key, value in texts.items():
        if isinstance(value, str):
            out[key] = fix(value)
        elif isinstance(value, list):
            out[key] = [fix(v) if isinstance(v, str) else v for v in value]
        else:
            out[key] = value
    return out, found


@dataclass
class CoachResult:
    prompt_messages: list[dict[str, Any]]
    raw_outputs: list[str]
    attempts: int
    parse_ok: bool
    errors: list[str]
    warnings: list[str]
    feedback: dict[str, Any] | None
    stripped_suggestions: dict[str, list[str]]
    leak_terms_found: list[str]
    leak_policy: str
    check: dict[str, Any]
    latency_seconds: float
    fallback: str | None  # "scores_only" when no valid reply was obtained

    def as_log(self) -> dict[str, Any]:
        return asdict(self)


def chat_to_log(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    """The exact chat sent to a backend, JSON-serialisable."""
    return [{"role": m.role, "content": m.content, "images": [str(p) for p in m.images]} for m in messages]


class Coach:
    def __init__(self, backend: LLMBackend, task: Task, level: str, *, rx_sees_ground_truth: bool = False, sees_ground_truth_label: bool = True,
                 max_retries: int = 2, generation: GenerationConfig | None = None, leak_policy: str = "redact") -> None:
        if level not in ("diagnostic", "prescriptive"):
            raise ValueError("the LLM Coach only runs at feedback level diagnostic or prescriptive")
        if leak_policy not in LEAK_POLICIES:
            raise ValueError(f"leak_policy must be one of {LEAK_POLICIES}")
        self.backend, self.task, self.level = backend, task, level
        self.rx_sees_ground_truth = rx_sees_ground_truth
        self.sees_ground_truth_label = sees_ground_truth_label
        self.max_retries = max_retries
        self.generation = generation or GenerationConfig(temperature=0.0, max_new_tokens=512)
        self.leak_policy = leak_policy
        self.system_prompt = _SYSTEM.read_text(encoding="utf-8").format(
            level_instructions=_LEVEL_TEXT[level], rx_instructions=_RX_TEXT[rx_sees_ground_truth], tags=", ".join(f'"{t}"' for t in task.error_tags_vocabulary)
        )

    def build_user_prompt(self, item: Item, tx_message: str, received_message: str, reconstruction: Any, rx_valid: bool, metrics: Mapping[str, Any]) -> str:
        parts = ["Image 1 is the source image. Image 2 is the receiver's reconstruction, rendered."]
        if self.sees_ground_truth_label:
            parts.append(f"Ground truth (from the dataset): {self.task.describe_target(item)}")
        parts.append(f"Message sent by the transmitter:\n<<<\n{tx_message}\n>>>")
        if received_message != tx_message:
            parts.append(f"Message the receiver actually got (after the channel):\n<<<\n{received_message}\n>>>")
        else:
            parts.append("The channel delivered the message unchanged.")
        parts.append(f"Receiver's reconstruction: {self.task.describe_reconstruction(reconstruction)}" + ("" if rx_valid else " (its output was malformed; this is the usable part)"))
        parts.append(scores_text(metrics))
        parts.append("Write your feedback JSON.")
        return "\n\n".join(parts)

    def review(self, *, item: Item, tx_message: str, received_message: str, reconstruction: Any, rx_valid: bool, reconstruction_image: Path,
               metrics: Mapping[str, Any], evaluator_tags: Sequence[str], seed: int | None = None) -> CoachResult:
        user = self.build_user_prompt(item, tx_message, received_message, reconstruction, rx_valid, metrics)
        chat = [ChatMessage("system", self.system_prompt), ChatMessage("user", user, (item.image_path, reconstruction_image))]
        hints = {"level": self.level, "evaluator_tags": list(evaluator_tags), "success": bool(metrics.get("success")), "target": item.target,
                 "reconstruction": reconstruction, "received_message": received_message, "rx_sees_ground_truth": self.rx_sees_ground_truth}
        raws, errors, warnings, latency = [], [], [], 0.0
        parsed: FeedbackParse | None = None
        for attempt in range(self.max_retries + 1):
            g = self.generation
            config = GenerationConfig(g.temperature, g.top_p, g.max_new_tokens, None if seed is None else seed + 7919 * attempt)
            start = time.perf_counter()
            try:
                result = self.backend.generate(chat, config, task="coach", hints={**hints, "attempt": attempt})
            except Exception as error:  # noqa: BLE001 - a Coach failure must not kill the run
                errors.append(f"attempt {attempt}: backend error {type(error).__name__}: {error}")
                latency += time.perf_counter() - start
                continue
            latency += result.latency_seconds
            raws.append(result.text)
            parsed = parse_feedback(result.text, self.task.error_tags_vocabulary, self.level)
            warnings.extend(f"attempt {attempt}: {w}" for w in parsed.warnings)
            if parsed.ok:
                break
            errors.append(f"attempt {attempt}: " + "; ".join(parsed.errors))
            chat = [*chat, ChatMessage("assistant", result.text), ChatMessage("user", "Your reply was invalid: " + "; ".join(parsed.errors) + ". Reply again with ONLY the JSON object in the required format.")]
        ok = parsed is not None and parsed.ok
        feedback = parsed.feedback if ok else None
        found: list[str] = []
        if feedback is not None and not self.rx_sees_ground_truth:
            terms = self.task.leak_terms(item, reconstruction, received_message)
            feedback["rx_feedback"], found = guard_leaks(feedback["rx_feedback"], terms, self.leak_policy)
        check = check_against_evaluator(feedback, evaluator_tags, bool(metrics.get("success")), self.task.verifiable_tags)
        return CoachResult(chat_to_log(chat), raws, len(raws), ok, errors, warnings, feedback, parsed.stripped_suggestions if parsed else {}, found, self.leak_policy, check, latency, None if ok else "scores_only")


@dataclass
class EpisodeFeedback:
    """What each agent is told about a finished episode (rendered into its next prompt / memory update)."""

    episode_id: str
    level: str
    scores: dict[str, Any]
    coach: dict[str, Any] | None = None  # parsed Coach feedback (after leak guard), None at scores_only or on Coach failure
    rx_true_source: str | None = None  # only when rx_sees_ground_truth
    tx_reconstruction: str | None = None  # only when feedback.tx_sees_reconstruction

    def tags(self) -> list[str]:
        """Tags an agent may act on: the Coach's if available, otherwise derived from the scores."""
        if self.coach is not None:
            return list(self.coach["error_tags"])
        return [f"wrong_{k[:-9]}" for k, v in self.scores.items() if k.endswith("_accuracy") and isinstance(v, float) and v < 1.0]

    def tx_text(self) -> str | None:
        if self.level == "none":
            return None
        lines = [scores_text(self.scores)]
        if self.tx_reconstruction:
            lines.append(f"The receiver rebuilt: {self.tx_reconstruction}")
        if self.coach:
            tx = self.coach["tx_feedback"]
            lines.append(f"Coach: what the message missed or confused: {tx['missed_or_confused'] or '-'}")
            lines.append(f"Coach: what to keep: {tx['keep'] or '-'}")
            if tx["suggestions"]:
                lines.append("Coach suggestions: " + "; ".join(tx["suggestions"]))
            if self.coach["overall"]:
                lines.append(f"Coach overall: {self.coach['overall']}")
        return "\n".join(lines)

    def rx_text(self) -> str | None:
        if self.level == "none":
            return None
        lines = [scores_text(self.scores)]
        if self.rx_true_source:
            lines.append(f"The true image contained: {self.rx_true_source}")
        if self.coach:
            rx = self.coach["rx_feedback"]
            lines.append(f"Coach: what you misinterpreted: {rx['misinterpreted'] or '-'}")
            lines.append(f"Coach: what to do differently: {rx['do_differently'] or '-'}")
            if rx["suggestions"]:
                lines.append("Coach suggestions: " + "; ".join(rx["suggestions"]))
        return "\n".join(lines)
