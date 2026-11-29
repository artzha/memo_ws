"""Multimodal frontier-model planners for the MEMO robot navigation interface."""

from __future__ import annotations

from typing import Any

from .settings import DEFAULT_MODELS, ModelSelection, resolve_model, resolve_selection

__all__ = [
    "APIKeyUnavailable",
    "DEFAULT_MODELS",
    "ModelSelection",
    "NavAgentRuntime",
    "PlanResult",
    "resolve_model",
    "resolve_selection",
]

_RUNTIME_EXPORTS = frozenset(("APIKeyUnavailable", "NavAgentRuntime", "PlanResult"))


def __getattr__(name: str) -> Any:
    """Lazy-load runtime symbols so stdlib-only host scripts can import navagent.settings."""
    if name in _RUNTIME_EXPORTS:
        from . import runtime

        return getattr(runtime, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
