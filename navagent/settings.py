"""One provider and model for the duration of a navigation run."""

import os
import re


DEFAULT_MODELS = {
    "openai": "gpt-6.2-sol",
    "anthropic": "claude-sonnet-5-5",
    "gemini": "gemini-4-hydrogen",
}


def resolve_model(provider=None, model=None):
    configured_provider = os.environ.get("NAVAGENT_PROVIDER")
    selected = (provider or configured_provider or "gemini").lower()
    if model is None and (not configured_provider or selected == configured_provider.lower()):
        model = os.environ.get("NAVAGENT_MODEL") or None
    if selected == "memo":
        if model:
            raise ValueError("The MEMO control uses the checkpoint in the installed MEMO configuration. Unset NAVAGENT_MODEL.")
        return selected, "installed MEMO checkpoint"
    if selected not in DEFAULT_MODELS:
        raise ValueError("Choose openai, anthropic, gemini, or memo as the NavAgent provider.")
    model = model or DEFAULT_MODELS[selected]
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/@-]{0,255}", model):
        raise ValueError("Supply a provider model ID using letters, numbers, or . _ : / @ -.")
    return selected, model
