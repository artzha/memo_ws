"""Shared constants, workspace path discovery, and provider/model selection."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re


DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-6.2-sol",
    "anthropic": "claude-sonnet-5-5",
    "gemini": "gemini-4-hydrogen",
}
HOSTED_PROVIDERS: frozenset[str] = frozenset(DEFAULT_MODELS)

POLICY_PORT: int = 8003
MEMO_POLICY_PORT: int = 8001
DASHBOARD_PORT: int = 10273
DEFAULT_POLICY_TIMEOUT_S: float = 60.0

MEMO_ACTION_NAME: str = "/memo/motion_plan"
VLM_PLAN_TOPIC: str = "/memo/vlm_plan"

_MODEL_ID_PATTERN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._:/@-]{0,255}")


@dataclass(frozen=True)
class ModelSelection:
    """Validated provider and model selection for a navigation session."""

    provider: str
    model: str

    @property
    def is_hosted(self) -> bool:
        return self.provider in HOSTED_PROVIDERS

    @property
    def backend_port(self) -> int:
        return MEMO_POLICY_PORT if self.provider == "memo" else POLICY_PORT


def workspace_root() -> Path:
    """Resolve the active ROS workspace root.

    Prefers ``ROS_WORKSPACE``. When unset (for example during standalone host
    execution), walks upward from this package looking for a workspace root
    containing ``config/name`` or ``data/``, falling back to ``Path.cwd()``.
    """
    configured = os.environ.get("ROS_WORKSPACE")
    if configured:
        return Path(configured)
    here = Path(__file__).resolve()
    for ancestor in here.parents:
        if (ancestor / "config" / "name").is_file() or (ancestor / "data").is_dir():
            return ancestor
    return Path.cwd()


def resolve_selection(
    provider: str | None = None,
    model: str | None = None,
) -> ModelSelection:
    """Resolve and validate the provider and model from explicit args or env."""
    configured_provider = os.environ.get("NAVAGENT_PROVIDER")
    selected = (provider or configured_provider or "gemini").lower()
    if model is None and (not configured_provider or selected == configured_provider.lower()):
        model = os.environ.get("NAVAGENT_MODEL") or None

    if selected == "memo":
        if model:
            raise ValueError(
                "The MEMO control uses the checkpoint in the installed MEMO configuration. "
                "Unset NAVAGENT_MODEL."
            )
        return ModelSelection(provider=selected, model="installed MEMO checkpoint")

    if selected not in DEFAULT_MODELS:
        raise ValueError("Choose openai, anthropic, gemini, or memo as the NavAgent provider.")

    resolved_model = model or DEFAULT_MODELS[selected]
    if not _MODEL_ID_PATTERN.fullmatch(resolved_model):
        raise ValueError("Supply a provider model ID using letters, numbers, or . _ : / @ -.")
    return ModelSelection(provider=selected, model=resolved_model)


def resolve_model(
    provider: str | None = None,
    model: str | None = None,
) -> tuple[str, str]:
    """Return ``(provider, model)`` for the selected navigation backend."""
    selection = resolve_selection(provider, model)
    return selection.provider, selection.model
