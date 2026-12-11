"""A table of each agent's own recent episodes with the evaluator's numbers (``feedback.recent_table``).

After one episode an agent only sees the numbers of the previous episode, and its notes are rewritten every few
episodes. The table puts its last N messages (Tx) or received messages and prompts (Rx) side by side with their
numbers, so the agent can compare what worked with what did not. It holds only the agents' own texts and the
evaluator's numbers: no words from the evaluator, no labels and nothing about the current episode.
"""

from __future__ import annotations

from collections import deque
from typing import Any

_MAX_CHARS = 160  # a shown text longer than this is cut, with the number of characters left out


def _cell(text: str) -> str:
    text = " ".join(str(text).split()).replace("|", "/")
    if len(text) > _MAX_CHARS:
        text = text[:_MAX_CHARS] + f"…[+{len(text) - _MAX_CHARS} characters]"
    return text


class ScoreTable:
    """The last ``window`` episodes of one game; ``window`` 0 switches it off."""

    def __init__(self, window: int = 0, n_candidates: int | None = None, show_partner: bool = False) -> None:
        self.window = int(window)
        self.n_candidates = n_candidates
        self.show_partner = bool(show_partner)  # Tx's table also shows the receiver's prompt
        self._rows: deque[dict[str, Any]] = deque(maxlen=max(self.window, 1))

    @property
    def enabled(self) -> bool:
        return self.window > 0

    def __len__(self) -> int:
        return len(self._rows) if self.enabled else 0

    def add(self, *, episode_index: int, sent: str, received: str, reconstruction: str, tokens: int | None, metrics: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self._rows.append({"episode": episode_index + 1, "sent": sent, "received": received, "reconstruction": reconstruction,
                           "tokens": tokens, "success": bool(metrics.get("success")), "rank": metrics.get("similarity_rank"),
                           "similarity": metrics.get("similarity"), "reward": metrics.get("reward")})

    def _rank(self, row: dict[str, Any]) -> str:
        if row["rank"] is None:
            return "–"
        return f"{row['rank']}" + (f" of {self.n_candidates}" if self.n_candidates else "")

    def _sim(self, row: dict[str, Any]) -> str:
        return "–" if row["similarity"] is None else f"{row['similarity']:.2f}"

    def tx_text(self) -> str | None:
        if not self.enabled or not self._rows:
            return None
        cost = any(r["reward"] is not None for r in self._rows)
        cut = any(r["received"] != r["sent"] for r in self._rows)  # a token limit cut some messages: show what arrived too
        head = "| episode | your message |" + (" what reached the receiver |" if cut else "") + " tokens |" + (" what the receiver understood |" if self.show_partner else "") + " correct | rank | similarity |" + (" score |" if cost else "")
        lines = [head, "|" + "---|" * (head.count("|") - 1)]
        for r in self._rows:
            arrived = f" {_cell(r['received'])} |" if cut else ""
            partner = f" {_cell(r['reconstruction'] or '')} |" if self.show_partner else ""
            line = f"| {r['episode']} | {_cell(r['sent'])} |{arrived} {'–' if r['tokens'] is None else r['tokens']} |{partner} {'yes' if r['success'] else 'no'} | {self._rank(r)} | {self._sim(r)} |"
            if cost:
                line += f" {'–' if r['reward'] is None else format(r['reward'], 'g')} |"
            lines.append(line)
        return "\n".join(lines) + "\n" + self._legend(cost)

    def _legend(self, cost: bool = False) -> str:
        of = f" of the {self.n_candidates} photos" if self.n_candidates else ""
        text = f"(rank: where the source photo came among all{of} by similarity to the reconstruction; 1 means correct.)"
        if cost:
            text = text[:-2] + "; score: 1 if correct, 0 if not, minus the cost of the tokens.)"
        return text

    def rx_text(self) -> str | None:
        if not self.enabled or not self._rows:
            return None
        head = "| episode | message you received | your prompt | correct | rank | similarity |"
        lines = [head, "|---|---|---|---|---|---|"]
        for r in self._rows:
            lines.append(f"| {r['episode']} | {_cell(r['received'])} | {_cell(r['reconstruction'])} | {'yes' if r['success'] else 'no'} | {self._rank(r)} | {self._sim(r)} |")
        return "\n".join(lines) + "\n" + self._legend()

    def config(self) -> dict[str, Any]:
        return {"window": self.window}
