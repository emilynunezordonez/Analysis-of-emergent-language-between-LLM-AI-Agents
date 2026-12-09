"""Objective image similarity between a source photo and its reconstruction (stage 2).

An embedder maps an image to a unit vector; similarity is the cosine between the
source's and the reconstruction's vectors. Raw cosines are hard to read (two unrelated
photos are never at 0), so every score also comes with:

* ``rank``: the position of the true source among all dataset photos, ordered by
  similarity to the reconstruction (1 = the reconstruction is closer to its own source
  than to any other photo);
* ``floor``: the mean similarity of the reconstruction to the *other* photos (chance level);
* ``category_match``: whether the most similar photo has the source's category.

Embedders:

* ``colour``: colour histograms on a 2 x 2 grid (no model; for tests and dry runs);
* ``clip``: CLIP image features (default ``openai/clip-vit-base-patch32``), more semantic;
* ``dinov2``: DINOv2 CLS features (default ``facebook/dinov2-small``), more visual/structural.

The first embedder listed in ``evaluation.similarity`` is the primary one: it defines
``success`` (rank 1) and ``task_score`` (rank-based, in [0, 1]).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
from PIL import Image


class ImageEmbedder(Protocol):
    name: str

    def embed(self, images: Sequence[Image.Image]) -> np.ndarray: ...  # (n, d), rows of unit length


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norms == 0, 1.0, norms)


class ColourEmbedder:
    """4 x 4 x 4 RGB histogram per quadrant (256 dims), square-rooted. Deterministic and dependency-free."""

    name = "colour"

    def embed(self, images: Sequence[Image.Image]) -> np.ndarray:
        rows = []
        for image in images:
            a = np.asarray(image.convert("RGB").resize((128, 128)), dtype=np.int64) // 64
            feats = []
            for qy in (slice(0, 64), slice(64, 128)):
                for qx in (slice(0, 64), slice(64, 128)):
                    q = a[qy, qx].reshape(-1, 3)
                    feats.append(np.bincount(q[:, 0] * 16 + q[:, 1] * 4 + q[:, 2], minlength=64))
            rows.append(np.sqrt(np.concatenate(feats)))
        return _unit(np.stack(rows))


class HFEmbedder:
    """CLIP or DINOv2 through transformers (weights are downloaded from Hugging Face on first use)."""

    DEFAULTS = {"clip": "openai/clip-vit-base-patch32", "dinov2": "facebook/dinov2-small"}

    def __init__(self, kind: str, model_id: str | None = None, device: str | None = None) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

        if kind not in self.DEFAULTS:
            raise ValueError(f"unknown embedder {kind!r}; use colour, clip or dinov2")
        self._torch = torch
        self.kind = kind
        self.model_id = model_id or self.DEFAULTS[kind]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if kind == "clip":
            self._processor = CLIPProcessor.from_pretrained(self.model_id)
            self._model = CLIPModel.from_pretrained(self.model_id)
        else:
            self._processor = AutoImageProcessor.from_pretrained(self.model_id)
            self._model = AutoModel.from_pretrained(self.model_id)
        self._model.to(self.device).eval()
        self.name = kind

    def embed(self, images: Sequence[Image.Image]) -> np.ndarray:
        out = []
        for start in range(0, len(images), 16):
            batch = [im.convert("RGB") for im in images[start:start + 16]]
            inputs = self._processor(images=batch, return_tensors="pt").to(self.device)
            with self._torch.inference_mode():
                if self.kind == "clip":
                    feats = self._model.get_image_features(pixel_values=inputs["pixel_values"])
                else:
                    feats = self._model(**inputs).last_hidden_state[:, 0]
            out.append(feats.float().cpu().numpy())
        return _unit(np.concatenate(out))

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "model_id": self.model_id, "device": self.device}


def build_embedder(spec: str | Mapping[str, Any]) -> ImageEmbedder:
    """``"colour"``, ``"clip"``, ``"dinov2"``, or ``{"name": "clip", "model_id": ...}``."""
    if isinstance(spec, str):
        spec = {"name": spec}
    name = spec["name"]
    if name == "colour":
        return ColourEmbedder()
    return HFEmbedder(name, spec.get("model_id"), spec.get("device"))


@dataclass
class SimilarityIndex:
    """Embeddings of every dataset photo for each embedder, computed once per run."""

    embedders: list[ImageEmbedder]
    item_ids: list[str]
    categories: list[str]
    matrices: dict[str, np.ndarray]

    @classmethod
    def build(cls, embedders: Sequence[ImageEmbedder], items: Sequence[tuple[str, str, Image.Image]]) -> "SimilarityIndex":
        ids = [i for i, _, _ in items]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate item ids in the similarity index")
        images = [im for _, _, im in items]
        return cls(list(embedders), ids, [c for _, c, _ in items], {e.name: e.embed(images) for e in embedders})

    @property
    def primary(self) -> str:
        return self.embedders[0].name

    def score(self, reconstruction: Image.Image, source_id: str) -> dict[str, Any]:
        """Per embedder: ``<name>_similarity``, ``<name>_rank``, ``<name>_floor``, ``<name>_category_match``, ``<name>_nearest``."""
        src = self.item_ids.index(source_id)
        n = len(self.item_ids)
        out: dict[str, Any] = {"n_candidates": n}
        for embedder in self.embedders:
            vec = embedder.embed([reconstruction])[0]
            sims = self.matrices[embedder.name] @ vec
            order = np.argsort(-sims, kind="stable")
            rank = int(np.where(sims > sims[src])[0].size) + 1  # ties count in the source's favour
            others = np.delete(sims, src)
            nearest = src if rank == 1 else int(order[0])  # rank > 1: some photo is strictly closer than the source
            name = embedder.name
            out[f"{name}_similarity"] = round(float(sims[src]), 6)
            out[f"{name}_rank"] = rank
            out[f"{name}_floor"] = round(float(others.mean()), 6) if others.size else None
            out[f"{name}_nearest"] = self.item_ids[nearest]
            out[f"{name}_category_match"] = self.categories[nearest] == self.categories[src]
        return out
