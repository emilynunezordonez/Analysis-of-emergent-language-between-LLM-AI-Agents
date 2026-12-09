"""Pluggable task/dataset registry. Select with ``dataset.name`` in the config."""

from __future__ import annotations

from typing import Any, Callable, Mapping

from .base import AMBIGUOUS, MALFORMED, NO_ERROR, Item, ParsedReconstruction, Task

TASK_REGISTRY: dict[str, Callable[..., Task]] = {}


def register_task(name: str) -> Callable[[Callable[..., Task]], Callable[..., Task]]:
    def decorator(factory: Callable[..., Task]) -> Callable[..., Task]:
        TASK_REGISTRY[name] = factory
        return factory

    return decorator


@register_task("shapes")
def _shapes(**params: Any) -> Task:
    from .shapes import ShapesTask

    return ShapesTask(**params)


@register_task("photos")
def _photos(**params: Any) -> Task:
    from .photos import PhotosTask

    return PhotosTask(**params)  # type: ignore[return-value]


def build_task(dataset_cfg: Mapping[str, Any], rx_cfg: Mapping[str, Any] | None = None, cfg: Mapping[str, Any] | None = None) -> Task:
    """``cfg`` (the whole config) gives the photos task its ``imagegen`` and ``evaluation.similarity`` sections."""
    name = dataset_cfg.get("name", "shapes")
    if name not in TASK_REGISTRY:
        raise ValueError(f"unknown dataset {name!r}; registered: {sorted(TASK_REGISTRY)}")
    if name == "shapes":
        params: dict[str, Any] = {"max_objects": int((rx_cfg or {}).get("max_objects", 10))}
    elif name == "photos":
        params = {"imagegen": (cfg or {}).get("imagegen"), "similarity": ((cfg or {}).get("evaluation") or {}).get("similarity")}
    else:
        params = {}
    return TASK_REGISTRY[name](**params)


__all__ = ["AMBIGUOUS", "MALFORMED", "NO_ERROR", "Item", "ParsedReconstruction", "Task", "TASK_REGISTRY", "build_task", "register_task"]
