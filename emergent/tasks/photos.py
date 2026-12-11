"""Stage 2: photos with generative reconstruction.

Tx sees a photo and writes a message. Rx reads only the message and writes a prompt
for a text-to-image model (``emergent.imagegen``), which draws the reconstruction.
Rx answers in free text: there is no closed answer vocabulary (in stage 1 the 5-cell
position grid was the main source of failures and framed the language).

Dataset (``data_dir``): ``metadata.json`` with ``[{"image_id", "file", "category",
"attributes": {...}, "caption", "checked", "source": {...license data...}}]`` and the
photos under ``images/``. Built by ``scripts/stage2_photos.py``. The category, attributes
and caption are used only to analyse errors; the agents never see them.

Scoring (``score``) uses the image embedders of ``evaluation.similarity``: for each, the
cosine similarity between the source and the reconstruction, the rank of the source
among all dataset photos, the chance-level floor, and whether the most similar photo
has the source's category. With the first (primary) embedder:

* ``success``: the source is rank 1, i.e. the reconstruction is closer to its own source
  than to any other photo in the dataset;
* ``task_score`` = 1 - (rank - 1) / (n - 1), in [0, 1];
* ``similarity``, ``similarity_rank``, ``category_accuracy`` (1.0 / 0.0) for the CSV.

``render`` calls the generator with the episode seed and records what the generator read
of the prompt (``last_render``); ``score`` adds those fields to the metrics.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import Any, Mapping

from PIL import Image

from emergent.evaluation.similarity import SimilarityIndex, build_embedder
from emergent.imagegen import ImageGenerator, build_image_generator

from .base import AMBIGUOUS, MALFORMED, NO_ERROR, Item, ParsedReconstruction

_PROMPTS = Path(__file__).with_name("prompts")
_PREFIX = re.compile(r"^\s*(?:image\s+)?(?:generator\s+)?prompt\s*[:\-]\s*", re.IGNORECASE)


def clean_prompt(text: str) -> str:
    """Rx's reply as a prompt: no code fences, no 'Prompt:' label, no wrapping quotes, whitespace collapsed."""
    lines = [line for line in (text or "").strip().splitlines() if not line.strip().startswith("```")]
    prompt = " ".join(" ".join(lines).split())
    prompt = _PREFIX.sub("", prompt)
    if len(prompt) >= 2 and prompt[0] == prompt[-1] and prompt[0] in "\"'“”":
        prompt = prompt[1:-1].strip()
    return prompt.strip("“”").strip()


def load_photo_metadata(data_dir: str | Path) -> list[dict[str, Any]]:
    path = Path(data_dir) / "metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: build the photo dataset with scripts/stage2_photos.py")
    return json.loads(path.read_text(encoding="utf-8"))


class PhotosTask:
    """Plugin for the stage-2 photo dataset."""

    name = "photos"
    stage = 2
    error_tags_vocabulary = ("not_identified", "wrong_category", AMBIGUOUS, MALFORMED, NO_ERROR)
    verifiable_tags = ("not_identified", "wrong_category", MALFORMED)
    generative = True  # Rx's output is turned into an image by a generator (see the runner's outcome images)
    seeded_render = True
    rx_backend_task = "rx_prompt"
    rx_reply_instruction = "Reply with the image prompt only."
    rx_retry_instruction = "Your reply was empty. Reply again with ONLY the prompt for the image generator."
    memory_text = {
        "role_tx": "You are the TRANSMITTER in a cooperative reconstruction game: you see a photo and write a text message; your partner, the RECEIVER, only reads your message and must recreate the photo by writing a prompt for an image generator.",
        "role_rx": "You are the RECEIVER in a cooperative reconstruction game: you never see the photo; you read the TRANSMITTER's text message and recreate the photo by writing a prompt for an image generator.",
        "specifics": "objects, colours, places or scenes",
        "lesson_rx": "what the transmitter's words meant and how the image generator turns your prompts into pictures",
    }
    outcome_captions = {
        "tx_source": "the photo you described in this episode",
        "tx_recon": "the image generated from the receiver's prompt, which the receiver wrote from your message",
        "rx_source": "the photo the transmitter was describing in this episode (you see it only now, after your answer)",
        "rx_recon": "the image the generator drew from your prompt",
    }

    def __init__(self, imagegen: Mapping[str, Any] | None = None, similarity: list[Any] | None = None, generator: ImageGenerator | None = None) -> None:
        self.imagegen_cfg = dict(imagegen or {"type": "mock"})
        self.similarity_cfg = list(similarity or ["colour"])
        self.generator = generator
        self.index: SimilarityIndex | None = None
        self.items: list[Item] = []
        self.last_render: dict[str, Any] = {}

    # ---- dataset ----
    def load(self, cfg: Mapping[str, Any]) -> list[Item]:
        data_dir = Path(cfg["data_dir"])
        records = load_photo_metadata(data_dir)
        unchecked = sum(1 for r in records if not r.get("checked"))
        if unchecked:
            warnings.warn(f"{unchecked} of {len(records)} photos in {data_dir} have unchecked labels (used for analysis only)", stacklevel=2)
        items = [Item(r["image_id"], data_dir / r["file"], r["category"], {"category": r["category"], "attributes": r.get("attributes", {}), "caption": r.get("caption", "")}, r)
                 for r in records]
        if cfg.get("categories"):
            items = [i for i in items if i.label in set(cfg["categories"])]
        # the similarity index always covers the whole (category-filtered) dataset, even when ``limit`` runs fewer items
        self.items = items
        if self.generator is None:
            self.generator = build_image_generator(self.imagegen_cfg)
        embedders = [build_embedder(spec) for spec in self.similarity_cfg]
        self.index = SimilarityIndex.build(embedders, [(i.item_id, i.label, Image.open(i.image_path).convert("RGB")) for i in items])
        return items[: int(cfg["limit"])] if cfg.get("limit") else items

    def describe_setup(self) -> dict[str, Any]:
        """Generator and embedders, for the run manifest."""
        embedders = [getattr(e, "describe", lambda e=e: {"name": e.name})() for e in (self.index.embedders if self.index else [])]
        return {"imagegen": self.generator.describe() if self.generator else self.imagegen_cfg, "similarity": embedders,
                "primary_similarity": self.index.primary if self.index else None, "n_candidates": len(self.items)}

    # ---- prompts ----
    def tx_system_prompt(self) -> str:
        return (_PROMPTS / "photos_tx.txt").read_text(encoding="utf-8")

    def rx_system_prompt(self) -> str:
        return (_PROMPTS / "photos_rx.txt").read_text(encoding="utf-8")

    # ---- reconstruction ----
    def parse(self, text: str) -> ParsedReconstruction:
        prompt = clean_prompt(text)
        return ParsedReconstruction(prompt, [] if prompt else ["empty prompt"])

    def empty_reconstruction(self) -> str:
        return ""

    def render(self, reconstruction: str, size: tuple[int, int], seed: int = 0) -> Image.Image:
        size = (512, 512)  # the generator's native size; the similarity is size-independent
        if not reconstruction:
            self.last_render = {"prompt_tokens": 0, "prompt_truncated": False, "prompt_used": "", "imagegen_seconds": 0.0, "imagegen_seed": seed}
            return Image.new("RGB", size, (128, 128, 128))
        if self.generator is None:
            self.generator = build_image_generator(self.imagegen_cfg)
        result = self.generator.generate(reconstruction, seed, size)
        self.last_render = {"prompt_tokens": result.prompt_tokens, "prompt_truncated": result.truncated, "prompt_used": result.prompt_used,
                            "imagegen_seconds": round(result.seconds, 4), "imagegen_seed": seed}
        return result.image

    # ---- evaluation ----
    def score(self, source: Image.Image, reconstruction_image: Image.Image, item: Item, reconstruction: str) -> dict[str, Any]:
        if self.index is None:
            raise RuntimeError("PhotosTask.load must run before score")
        sims = self.index.score(reconstruction_image, item.item_id)
        p = self.index.primary
        rank, n = sims[f"{p}_rank"], sims["n_candidates"]
        valid = bool(reconstruction)
        return {
            "success": valid and rank == 1,
            "task_score": (1.0 - (rank - 1) / (n - 1) if n > 1 else 1.0) if valid else 0.0,
            "similarity": sims[f"{p}_similarity"], "similarity_rank": rank, "similarity_floor": sims[f"{p}_floor"],
            "category_accuracy": 1.0 if sims[f"{p}_category_match"] else 0.0, "primary_similarity": p,
            **sims, **self.last_render,
        }

    def error_tags(self, item: Item, reconstruction: str, metrics: Mapping[str, Any], rx_valid: bool) -> list[str]:
        tags = [] if rx_valid else [MALFORMED]
        if metrics["similarity_rank"] > 1:
            tags.append("not_identified")
        if metrics["category_accuracy"] < 1.0:
            tags.append("wrong_category")
        return tags or [NO_ERROR]

    def describe_target(self, item: Item) -> str:
        t = item.target
        attrs = ", ".join(f"{k}: {v}" for k, v in t["attributes"].items())
        return f"a photo of a {t['category']}" + (f" ({attrs})" if attrs else "") + (f": {t['caption']}" if t["caption"] else "")

    def describe_reconstruction(self, reconstruction: str) -> str:
        return f'an image generated from the prompt "{reconstruction}"' if reconstruction else "(no prompt)"

    def leak_terms(self, item: Item, reconstruction: str, received_message: str) -> list[str]:
        """Label words (category, attribute values) that Rx did not write and did not receive."""
        seen = f"{received_message} {reconstruction}".lower()
        values = [item.target["category"], *map(str, item.target["attributes"].values())]
        return [v for v in dict.fromkeys(values) if v and v.lower() not in seen]
