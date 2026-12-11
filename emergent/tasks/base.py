"""Task (dataset) plugin interface: everything that depends on *what* is being communicated.

The runner, Tx, Rx, the channel, the Coach, memory and logging only talk to a
``Task``. Switching from the stage-1 geometric shapes to stage-2 photos is a
config change (``dataset.name``) once a plugin for photos exists. A plugin owns:

* loading the items (source image + ground truth),
* the domain text in the Tx system prompt and the reconstruction format in the Rx system prompt,
* parsing and validating Rx output into a reconstruction (any JSON-serialisable value),
* rendering a reconstruction to an image,
* task-success scoring (``success`` bool and ``task_score`` in [0, 1]) and the
  evaluator's own error tags, which are the ground truth for checking the Coach,
* text descriptions of the target and the reconstruction (for the Coach and for
  ground-truth feedback), and the terms that would leak the source to Rx.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol

from PIL import Image

# Error tags shared by all tasks. A task may add its own (``Task.error_tags_vocabulary``).
MALFORMED = "malformed_output"
AMBIGUOUS = "ambiguous_message"
NO_ERROR = "none"


@dataclass(frozen=True)
class Item:
    """One source to communicate. ``target`` is the structured ground truth (JSON-serialisable)."""

    item_id: str
    image_path: Path
    label: str
    target: Any
    raw: Any = None  # plugin-specific object (for shapes: ``ImageAttributes``, used by the template Tx modes)


@dataclass
class ParsedReconstruction:
    """Result of parsing Rx output. ``value`` holds the usable part even when ``errors`` is non-empty."""

    value: Any = None
    errors: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.errors and self.value is not None

    @property
    def size(self) -> int:
        """How much usable content there is, used to pick the best of several invalid attempts."""
        if self.value is None:
            return 0
        return len(self.value) if isinstance(self.value, (list, dict, str)) else 1


class Task(Protocol):
    name: str
    stage: int
    error_tags_vocabulary: tuple[str, ...]
    # tags the evaluator can verify programmatically (the rest, e.g. ambiguous_message, only the Coach can claim)
    verifiable_tags: tuple[str, ...]

    def load(self, cfg: Mapping[str, Any]) -> list[Item]: ...

    def tx_system_prompt(self) -> str: ...

    def rx_system_prompt(self) -> str: ...

    def parse(self, text: str) -> ParsedReconstruction: ...

    def empty_reconstruction(self) -> Any: ...

    def render(self, reconstruction: Any, size: tuple[int, int]) -> Image.Image: ...

    def score(self, source: Image.Image, reconstruction_image: Image.Image, item: Item, reconstruction: Any) -> dict[str, Any]: ...

    def error_tags(self, item: Item, reconstruction: Any, metrics: Mapping[str, Any], rx_valid: bool) -> list[str]: ...

    def describe_target(self, item: Item) -> str: ...

    def describe_reconstruction(self, reconstruction: Any) -> str: ...

    def leak_terms(self, item: Item, reconstruction: Any, received_message: str) -> list[str]: ...
