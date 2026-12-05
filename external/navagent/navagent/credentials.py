"""Environment-only credential lookup and validation for NavAgent (never persisted to disk)."""

from __future__ import annotations

import os


MAX_KEY_BYTES: int = 2048

ENV_KEYS: dict[str, tuple[str, ...]] = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
}


def validate_api_key(key: object) -> str:
    """Validate a single-line ASCII HTTP header token without echoing secrets."""
    if (
        not isinstance(key, str)
        or not 1 <= len(key) <= MAX_KEY_BYTES
        or not key.isascii()
        or not key.isprintable()
        or " " in key
    ):
        raise ValueError("Enter a single-line API key without spaces.")
    return key


def read_api_key(provider: str) -> str | None:
    """Read a hosted provider's API key from environment variables only."""
    if provider not in ENV_KEYS:
        raise ValueError("This provider has no hosted API key.")
    for env_name in ENV_KEYS[provider]:
        if env_value := os.environ.get(env_name):
            return validate_api_key(env_value)
    return None
