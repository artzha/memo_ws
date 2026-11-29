"""Private, provider-specific credentials for the NavAgent dashboard and policy."""

import os
from pathlib import Path
import stat
import tempfile


MAX_KEY_BYTES = 2048
ENV_KEYS = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
}


def key_path(provider):
    if provider not in ENV_KEYS:
        raise ValueError("This provider has no hosted API key.")
    workspace = os.environ.get("ROS_WORKSPACE") or Path(__file__).resolve().parents[1]
    return Path(workspace) / "data" / "navagent" / f"{provider}_api_key"


def _validate(key):
    # The key is sent verbatim in an HTTP header. Reject whitespace, control
    # characters and non-ASCII without echoing the supplied string in errors.
    if (not isinstance(key, str) or not 1 <= len(key) <= MAX_KEY_BYTES
            or not key.isascii() or not key.isprintable() or " " in key):
        raise ValueError("Enter a single-line API key without spaces.")
    return key


def _read_file(path):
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
    return _validate(key)


def read_api_key(provider, path=None):
    """Prefer the provider's saved key, then its historical path or environment."""
    default = key_path(provider)
    paths = [default if path is None else Path(path)]
    if provider == "gemini" and path is None:
        paths.append(default.parent.parent / "gemini_navigation" / "api_key")
    for candidate in paths:
        try:
            return _read_file(candidate)
        except FileNotFoundError:
            continue
    for name in ENV_KEYS[provider]:
        if key := os.environ.get(name):
            return _validate(key)
    return None


def save_api_key(provider, key, path=None):
    """Replace the private key atomically so simultaneous policy reads see a complete key."""
    key = _validate(key)
    default = key_path(provider)
    path = default if path is None else Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".api_key.")
    try:
        with os.fdopen(fd, "wb") as stored:
            os.fchmod(stored.fileno(), 0o600)
            stored.write(key.encode("ascii") + b"\n")
            stored.flush()
            os.fsync(stored.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
