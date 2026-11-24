"""Stage 1: geometric shapes (the existing ``transmitter`` schema, renderer and metrics).

Success means an exact reconstruction: the right number of shapes and, for every
shape, the right type, colour, position and size (``exact_match``).

The generator here differs from ``transmitter.dataset.generator`` only in what
it can be asked for. It sets the number of objects per image
(``min_objects``/``max_objects``) and can force distinct positions. Distinct
positions avoid images where one shape completely hides another, which a vision
model cannot see. It writes the same ``metadata.json`` + ``images/`` layout with
the same drawing code, so the existing loader, the mock oracle and the renderer
all work unchanged.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Mapping

from PIL import Image, ImageDraw

from transmitter.dataset.generator import _draw_object
from transmitter.dataset.loader import load_dataset
from transmitter.dataset.schema import COLOURS, POSITIONS, SHAPES, SIZES, ImageAttributes, ShapeObject

from emergent.evaluation.scorer import ProgrammaticScorer
from emergent.rx.parsing import parse_reconstruction
from emergent.rx.render import render

from .base import AMBIGUOUS, MALFORMED, NO_ERROR, Item, ParsedReconstruction

_PROMPTS = Path(__file__).resolve().parents[1]
TX_PROMPT = _PROMPTS / "tx" / "prompts" / "free_form_system.txt"
RX_PROMPT = _PROMPTS / "rx" / "prompts" / "system.txt"
ATTRIBUTES = ("shape", "colour", "position", "size")
# spelled-out variants, used to detect ground-truth leaks in feedback shown to Rx
_VARIANTS = {
    "upper-left": ("upper-left", "upper left", "top-left", "top left"),
    "upper-right": ("upper-right", "upper right", "top-right", "top right"),
    "lower-left": ("lower-left", "lower left", "bottom-left", "bottom left"),
    "lower-right": ("lower-right", "lower right", "bottom-right", "bottom right"),
    "centre": ("centre", "center", "middle"),
    "large": ("large", "big"),
}


def generate_shapes(output_dir: str | Path, count: int = 20, seed: int = 7, min_objects: int = 1, max_objects: int = 3, distinct_positions: bool = True) -> list[ImageAttributes]:
    """Generate ``count`` PNGs + ``metadata.json``. Deterministic for a given seed."""
    if not 1 <= min_objects <= max_objects:
        raise ValueError("need 1 <= min_objects <= max_objects")
    if distinct_positions and max_objects > len(POSITIONS):
        raise ValueError(f"distinct_positions allows at most {len(POSITIONS)} objects")
    root = Path(output_dir)
    (root / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    records = []
    for index in range(count):
        n = rng.randint(min_objects, max_objects)
        positions = rng.sample(POSITIONS, n) if distinct_positions else [rng.choice(POSITIONS) for _ in range(n)]
        objects = tuple(ShapeObject(rng.choice(SHAPES), rng.choice(COLOURS), position, rng.choice(SIZES)) for position in positions)
        attributes = ImageAttributes(f"image_{index:03d}", objects)
        image = Image.new("RGB", (256, 256), "white")
        draw = ImageDraw.Draw(image)
        for obj in objects:
            _draw_object(draw, obj)
        image.save(root / "images" / f"{attributes.image_id}.png")
        records.append(attributes)
    (root / "metadata.json").write_text(json.dumps([r.to_dict() for r in records], indent=2), encoding="utf-8")
    params = {"generator": "emergent.tasks.shapes", "count": count, "seed": seed, "min_objects": min_objects, "max_objects": max_objects, "distinct_positions": distinct_positions}
    (root / "generation_config.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    return records


def objects_label(objects: list[dict[str, str]]) -> str:
    return " | ".join(f"{o['size']} {o['colour']} {o['shape']} @ {o['position']}" for o in objects) or "(nothing)"


class ShapesTask:
    """Plugin for the synthetic shapes dataset."""

    name = "shapes"
    stage = 1
    error_tags_vocabulary = ("wrong_shape", "wrong_colour", "wrong_position", "wrong_size", "wrong_count", AMBIGUOUS, MALFORMED, NO_ERROR)
    verifiable_tags = ("wrong_shape", "wrong_colour", "wrong_position", "wrong_size", "wrong_count", MALFORMED)

    def __init__(self, max_objects: int = 10) -> None:
        self.max_objects = max_objects
        self.scorer = ProgrammaticScorer()

    def load(self, cfg: Mapping[str, Any]) -> list[Item]:
        data_dir = Path(cfg["data_dir"])
        if not (data_dir / "metadata.json").exists():
            gen = dict(cfg.get("generate") or {})
            generate_shapes(data_dir, **gen)
        items = [Item(attrs.image_id, path, objects_label([o.to_dict() for o in attrs.objects]), [o.to_dict() for o in attrs.objects], attrs) for path, attrs in load_dataset(data_dir)]
        return items[: int(cfg["limit"])] if cfg.get("limit") else items

    def tx_system_prompt(self) -> str:
        return TX_PROMPT.read_text(encoding="utf-8")

    def rx_system_prompt(self) -> str:
        return RX_PROMPT.read_text(encoding="utf-8")

    def parse(self, text: str) -> ParsedReconstruction:
        result = parse_reconstruction(text, self.max_objects)
        return ParsedReconstruction(result.objects_as_dicts(), list(result.errors))

    def empty_reconstruction(self) -> list[dict[str, str]]:
        return []

    def render(self, reconstruction: list[dict[str, str]], size: tuple[int, int]) -> Image.Image:
        return render([ShapeObject(**o) for o in reconstruction], size)

    def score(self, source: Image.Image, reconstruction_image: Image.Image, item: Item, reconstruction: list[dict[str, str]]) -> dict[str, Any]:
        metrics = self.scorer.score(source, reconstruction_image, item.target, reconstruction)
        return {"success": bool(metrics["exact_match"]), "task_score": float(metrics["attribute_score"]), **metrics}

    def error_tags(self, item: Item, reconstruction: list[dict[str, str]], metrics: Mapping[str, Any], rx_valid: bool) -> list[str]:
        tags = [] if rx_valid else [MALFORMED]
        if not metrics["count_correct"]:
            tags.append("wrong_count")
        for key in ATTRIBUTES:
            if metrics[f"{key}_accuracy"] < 1.0:
                tags.append(f"wrong_{key}")
        return tags or [NO_ERROR]

    def describe_target(self, item: Item) -> str:
        return f"{len(item.target)} shape(s): {objects_label(item.target)}"

    def describe_reconstruction(self, reconstruction: list[dict[str, str]]) -> str:
        return f"{len(reconstruction)} shape(s): {objects_label(reconstruction)}"

    def leak_terms(self, item: Item, reconstruction: list[dict[str, str]], received_message: str) -> list[str]:
        """True attribute values Rx could only know from the ground truth.

        A value is a leak if it belongs to the source, Rx did not produce it, and it does not
        appear in the message Rx received (feedback quoting the message is fine).
        """
        message = received_message.lower()
        produced = {o[k] for o in reconstruction for k in ATTRIBUTES}
        terms: list[str] = []
        for obj in item.target:
            for key in ATTRIBUTES:
                value = obj[key]
                variants = _VARIANTS.get(value, (value,))
                if value in produced or any(v in message for v in variants):
                    continue
                terms.extend(v for v in variants if v not in terms)
        return terms
