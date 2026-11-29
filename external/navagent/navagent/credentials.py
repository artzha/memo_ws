"""Private, provider-specific credential storage for NavAgent."""

from __future__ import annotations

import os
from pathlib import Path
import stat
import tempfile

from .settings import workspace_root


MAX_KEY_BYTES: int = 2048
KEY_FILE_MODE: int = 0o600
KEY_DIR_MODE: int = 0o700
LEGACY_GEMINI_KEY_RELPATH: tuple[str, str] = ("gemini_navigation", "api_key")

ENV_KEYS: dict[str, tuple[str, ...]] = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
}


def key_path(provider: str) -> Path:
    """Return the owner-only credential file path for ``provider``."""
    if provider not in ENV_KEYS:
        raise ValueError("This provider has no hosted API key.")
    return workspace_root() / "data" / "navagent" / f"{provider}_api_key"


def _validate_key(key: object) -> str:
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


def _read_private_file(path: Path) -> str:
    """Read an owner-only regular file without following symlinks."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stored:
        info = os.fstat(stored.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
            raise PermissionError("The saved API key must be a private regular file.")
        raw = stored.read(MAX_KEY_BYTES + 3)
    try:
        key = raw.decode("ascii").removesuffix("\n").removesuffix("\r")
    except UnicodeDecodeError:
        raise ValueError("The saved API key is invalid.") from None
    return _validate_key(key)


def read_api_key(provider: str, path: str | Path | None = None) -> str | None:
    """Prefer the provider's saved key, then its legacy path or environment."""
    default = key_path(provider)
    candidates = [default if path is None else Path(path)]
    if provider == "gemini" and path is None:
        candidates.append(default.parent.parent.joinpath(*LEGACY_GEMINI_KEY_RELPATH))

    for candidate in candidates:
        try:
            return _read_private_file(candidate)
        except FileNotFoundError:
            continue

    for env_name in ENV_KEYS[provider]:
        if env_value := os.environ.get(env_name):
            return _validate_key(env_value)
    return None


def save_api_key(provider: str, key: str, path: str | Path | None = None) -> None:
    """Atomically replace the private key file so concurrent reads see a complete key."""
    validated = _validate_key(key)
    target = key_path(provider) if path is None else Path(path)
    target.parent.mkdir(mode=KEY_DIR_MODE, parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".api_key.")
    try:
        with os.fdopen(fd, "wb") as stored:
            os.fchmod(stored.fileno(), KEY_FILE_MODE)
            stored.write(validated.encode("ascii") + b"\n")
            stored.flush()
            os.fsync(stored.fileno())
        os.replace(tmp_name, target)
    finally:
        Path(tmp_name).unlink(missing_ok=True)
