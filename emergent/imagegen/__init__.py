"""Text-to-image generators: how Rx's text becomes the reconstructed image (stage 2).

Rx writes a prompt; the generator draws it. The generator is part of the receiving
side, not of the language being studied: it is fixed, deterministic for a given seed,
and logged (model, steps, seed, how many prompt tokens it actually read).

* ``mock``: a deterministic picture made from colour and category words in the prompt
  (no model, no GPU; for tests and dry runs).
* ``diffusers``: a Hugging Face diffusers pipeline, by default SD-Turbo
  (``stabilityai/sd-turbo``, 512 x 512, 1-4 steps, no guidance), which fits on a 16 GB
  T4 next to the 4-bit Qwen model.

CLIP-based generators read at most 77 tokens of the prompt (``max_prompt_tokens``);
anything after that is ignored. Each result records the prompt's CLIP token count and
the part that was actually read.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

from PIL import Image, ImageDraw


@dataclass
class GeneratedImage:
    image: Image.Image
    seconds: float
    prompt_tokens: int | None = None  # in the generator's own tokenizer
    truncated: bool = False
    prompt_used: str | None = None  # the part of the prompt the generator read
    info: dict[str, Any] = field(default_factory=dict)


class ImageGenerator(Protocol):
    name: str
    max_prompt_tokens: int | None

    def generate(self, prompt: str, seed: int, size: tuple[int, int]) -> GeneratedImage: ...

    def describe(self) -> dict[str, Any]: ...


_COLOURS = {
    "red": (200, 40, 40), "orange": (235, 140, 40), "yellow": (240, 210, 50), "green": (60, 160, 70), "blue": (50, 90, 200),
    "purple": (130, 60, 170), "pink": (235, 130, 180), "brown": (130, 85, 50), "black": (25, 25, 25), "white": (245, 245, 245),
    "grey": (130, 130, 130), "gray": (130, 130, 130), "silver": (190, 190, 200),
}
_SKY = {"sky", "outdoor", "outdoors", "street", "road", "field", "garden", "grass", "park"}


class MockImageGenerator:
    """Deterministic stand-in: background from scene words, a centred blob in the first colour word, noise from the seed."""

    name = "mock-imagegen"
    max_prompt_tokens = 77

    def generate(self, prompt: str, seed: int, size: tuple[int, int]) -> GeneratedImage:
        start = time.perf_counter()
        tokens = re.findall(r"\w+|[^\w\s]", prompt.lower())
        used_tokens = tokens[: self.max_prompt_tokens]
        words = [t for t in used_tokens if t.isalpha()]
        colours = [_COLOURS[w] for w in words if w in _COLOURS]
        image = Image.new("RGB", size, (110, 160, 220) if _SKY & set(words) else (200, 200, 200))
        draw = ImageDraw.Draw(image)
        w, h = size
        if words:
            draw.rectangle((0, int(h * 0.65), w, h), fill=(90, 130, 70) if {"grass", "garden", "field", "park"} & set(words) else (120, 120, 120))
            fill = colours[0] if colours else (90, 90, 90)
            digest = hashlib.sha256(" ".join(words).encode()).digest()
            r = int(min(w, h) * (0.2 + digest[0] / 255 * 0.15))
            draw.ellipse((w // 2 - r, h // 2 - r, w // 2 + r, h // 2 + r), fill=fill)
            if len(colours) > 1:
                draw.rectangle((w // 2 - r // 2, h // 2 - r // 3, w // 2 + r // 2, h // 2 + r // 3), fill=colours[1])
        jitter = seed % 7
        draw.point([((seed * 31 + i * 17) % w, (seed * 13 + i * 29) % h) for i in range(20 + jitter)], fill=(0, 0, 0))
        return GeneratedImage(image, time.perf_counter() - start, len(tokens), len(tokens) > self.max_prompt_tokens, " ".join(used_tokens), {"seed": seed})

    def describe(self) -> dict[str, Any]:
        return {"type": "mock", "name": self.name, "max_prompt_tokens": self.max_prompt_tokens}


class DiffusersGenerator:
    """A diffusers text-to-image pipeline (default SD-Turbo). Needs ``pip install diffusers`` and a GPU in practice."""

    def __init__(self, model_id: str = "stabilityai/sd-turbo", steps: int = 1, guidance_scale: float = 0.0, torch_dtype: str = "float16",
                 device: str | None = None, negative_prompt: str | None = None) -> None:
        try:
            import torch
            from diffusers import AutoPipelineForText2Image
        except ImportError as error:  # pragma: no cover - optional dependency
            raise ImportError("Install diffusers (requirements-model.txt) to use imagegen.type=diffusers") from error
        self._torch = torch
        self.model_id, self.steps, self.guidance_scale, self.negative_prompt = model_id, int(steps), float(guidance_scale), negative_prompt
        dtype = getattr(torch, torch_dtype) if torch_dtype != "auto" else None
        kwargs: dict[str, Any] = {"torch_dtype": dtype} if dtype is not None else {}
        if torch_dtype == "float16":
            kwargs["variant"] = "fp16"
        try:
            self._pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kwargs)
        except (OSError, ValueError):  # no fp16 variant published for this model
            kwargs.pop("variant", None)
            self._pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kwargs)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._pipe.to(self.device)
        self._pipe.set_progress_bar_config(disable=True)
        tokenizer = getattr(self._pipe, "tokenizer", None)
        self._tokenizer = tokenizer
        self.max_prompt_tokens = int(tokenizer.model_max_length) - 2 if tokenizer is not None else None  # minus start/end tokens
        self.name = f"diffusers:{model_id}"

    def _count(self, prompt: str) -> tuple[int | None, bool, str]:
        if self._tokenizer is None:
            return None, False, prompt
        ids = self._tokenizer(prompt, add_special_tokens=False)["input_ids"]
        used = ids[: self.max_prompt_tokens]
        return len(ids), len(ids) > self.max_prompt_tokens, self._tokenizer.decode(used)

    def generate(self, prompt: str, seed: int, size: tuple[int, int]) -> GeneratedImage:
        count, truncated, used = self._count(prompt)
        generator = self._torch.Generator(device=self.device).manual_seed(int(seed))
        kwargs: dict[str, Any] = {"prompt": prompt, "num_inference_steps": self.steps, "guidance_scale": self.guidance_scale,
                                  "width": size[0], "height": size[1], "generator": generator}
        if self.negative_prompt and self.guidance_scale > 1.0:
            kwargs["negative_prompt"] = self.negative_prompt
        start = time.perf_counter()
        with self._torch.inference_mode():
            image = self._pipe(**kwargs).images[0]
        return GeneratedImage(image.convert("RGB"), time.perf_counter() - start, count, truncated, used, {"seed": int(seed), "steps": self.steps})

    def describe(self) -> dict[str, Any]:
        return {"type": "diffusers", "model_id": self.model_id, "steps": self.steps, "guidance_scale": self.guidance_scale,
                "max_prompt_tokens": self.max_prompt_tokens, "device": self.device}


def build_image_generator(cfg: Mapping[str, Any]) -> ImageGenerator:
    kind = cfg.get("type", "mock")
    if kind == "mock":
        return MockImageGenerator()
    if kind == "diffusers":
        return DiffusersGenerator(cfg.get("model_id", "stabilityai/sd-turbo"), int(cfg.get("steps", 1)), float(cfg.get("guidance_scale", 0.0)),
                                  cfg.get("torch_dtype", "float16"), cfg.get("device"), cfg.get("negative_prompt"))
    raise ValueError(f"unknown imagegen type {kind!r}; use mock or diffusers")


__all__ = ["DiffusersGenerator", "GeneratedImage", "ImageGenerator", "MockImageGenerator", "build_image_generator"]
