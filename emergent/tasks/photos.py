"""Stage 2 placeholder: photos (cars, bikes, houses, flowers, animals, ...). NOT IMPLEMENTED YET.

It is registered so that ``dataset.name: photos`` gives a clear error instead of
silently falling back to shapes. It also records the intended design, so stage 2
needs only this file and a config:

* ``load``: read ``<data_dir>/metadata.json`` with ``[{"image_id", "file", "label", "attributes": {...}}]``.
  ``target`` would be ``{"category": "car", "attributes": {"colour": "red", ...}, "caption": "..."}``.
* reconstruction format: a JSON scene description that Rx writes, for example
  ``{"category": ..., "attributes": {...}, "caption": ...}``. It could also be SVG,
  or a prompt for a text-to-image model rendered by ``render``.
* ``score``: ``success`` = category correct (plus key attributes), ``task_score`` from
  attribute agreement. Pixel SSIM/MSE are reported if ``render`` produces an image,
  and an embedding similarity (e.g. CLIP) could be added.
* ``error_tags_vocabulary``: ``wrong_category``, ``wrong_colour``, ``wrong_count``,
  ``missing_attribute``, ``ambiguous_message``, ``malformed_output``, ``none``.
* ``leak_terms``: target category and attribute words not in the received message.
"""

from __future__ import annotations

from typing import Any, Mapping


class PhotosTask:
    name = "photos"
    stage = 2

    def __init__(self, **_: Any) -> None:
        pass

    def load(self, cfg: Mapping[str, Any]) -> list:
        raise NotImplementedError("The stage-2 photo task is not built yet (stage 1 must be validated first); see emergent/tasks/photos.py for the planned design.")
