"""Token usage normalization, pricing lookup, cost estimation, and latency aggregation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import logging
import math
import os
import re
from typing import Any


logger = logging.getLogger(__name__)

TOKEN_FIELDS: tuple[str, ...] = (
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
    "total_tokens",
)

# Standard USD per 1M tokens: (input, cached_input, output, optional cache_write).
# Override or extend at runtime via NAVAGENT_PRICING_JSON or NavAgentRuntime(prices=...).
@dataclass(frozen=True)
class ModelPricing:
    """Per-1M-token USD pricing rates for one model."""

    input_per_1m: float
    cached_input_per_1m: float
    output_per_1m: float
    cache_write_per_1m: float | None = None

    @classmethod
    def from_value(cls, value: Any) -> ModelPricing:
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            inp = float(value["input"])
            cached = float(value.get("cached_input", value.get("cached", inp)))
            out = float(value["output"])
            write = value.get("cache_write")
            return cls(
                input_per_1m=inp,
                cached_input_per_1m=cached,
                output_per_1m=out,
                cache_write_per_1m=None if write is None else float(write),
            )
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) in (3, 4):
            inp, cached, out = (float(value[0]), float(value[1]), float(value[2]))
            write = float(value[3]) if len(value) == 4 and value[3] is not None else None
            return cls(
                input_per_1m=inp,
                cached_input_per_1m=cached,
                output_per_1m=out,
                cache_write_per_1m=write,
            )
        raise ValueError(f"Unsupported pricing entry: {value!r}")


DEFAULT_PRICING: dict[str, ModelPricing] = {
    # Gemini models (USD / 1M tokens: input, cached input, output incl. thoughts).
    "gemini-3.7-flash": ModelPricing(0.75, 0.075, 3.75),
    "gemini-3-flash-preview": ModelPricing(0.50, 0.10, 3.00),
    "gemini-2.5-flash": ModelPricing(0.30, 0.03, 2.50),
    "gemini-2.5-pro": ModelPricing(1.25, 0.125, 10.00),
    "gemini-2.0-flash": ModelPricing(0.10, 0.025, 0.40),
    # OpenAI models (USD / 1M tokens: input, cached input, output incl. reasoning).
    "gpt-6.1-terra": ModelPricing(1.00, 0.05, 5.00),
    "gpt-6-luna": ModelPricing(0.10, 0.01, 0.50),
    "gpt-5": ModelPricing(1.25, 0.125, 10.00),
    "gpt-5-mini": ModelPricing(0.25, 0.025, 2.00),
    "gpt-4o": ModelPricing(2.50, 1.25, 10.00),
    "gpt-4o-mini": ModelPricing(0.15, 0.075, 0.60),
    # Anthropic models (USD / 1M tokens: input, cache read, output, cache write).
    "claude-sonnet-4-5": ModelPricing(3.00, 0.30, 15.00, 3.75),
    "claude-sonnet-4": ModelPricing(3.00, 0.30, 15.00, 3.75),
    "claude-opus-4-1": ModelPricing(15.00, 1.50, 75.00, 18.75),
    "claude-opus-4": ModelPricing(15.00, 1.50, 75.00, 18.75),
    "claude-haiku-4-5": ModelPricing(1.00, 0.10, 5.00, 1.25),
    "claude-3-7-sonnet": ModelPricing(3.00, 0.30, 15.00, 3.75),
    "claude-3-5-sonnet": ModelPricing(3.00, 0.30, 15.00, 3.75),
    "claude-3-5-haiku": ModelPricing(0.80, 0.08, 4.00, 1.00),
}

# Match common date/revision snapshot suffixes (e.g. -20250929, -2026-01-15, -001, -rev2).
_SNAPSHOT_SUFFIX_RE = re.compile(
    r"(?:-\d{4}-\d{2}-\d{2}|-\d{8}|-\d{3}|-rev\d+|-snapshot|-latest)$",
    re.IGNORECASE,
)


def zero_usage() -> dict[str, int]:
    """Return a zeroed normalized token usage dictionary."""
    return {field: 0 for field in TOKEN_FIELDS}


def _nonneg_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return parsed if parsed > 0 else 0


def normalize_usage(raw: Mapping[str, Any] | None) -> dict[str, int]:
    """Normalize a partial usage dict into the canonical ``TOKEN_FIELDS`` schema."""
    if not isinstance(raw, Mapping):
        return zero_usage()
    inp = _nonneg_int(raw.get("input_tokens"))
    out = _nonneg_int(raw.get("output_tokens"))
    cached = _nonneg_int(raw.get("cached_tokens"))
    cache_write = _nonneg_int(raw.get("cache_write_tokens"))
    reasoning = _nonneg_int(raw.get("reasoning_tokens"))
    total = _nonneg_int(raw.get("total_tokens"))
    if total == 0 and (inp or out):
        total = inp + out
    return {
        "input_tokens": inp,
        "output_tokens": out,
        "cached_tokens": cached,
        "cache_write_tokens": cache_write,
        "reasoning_tokens": reasoning,
        "total_tokens": total,
    }


def merge_usage(usages: Sequence[Mapping[str, Any] | None]) -> dict[str, int]:
    """Sum normalized token usage dictionaries across turns or plans."""
    totals = zero_usage()
    for entry in usages:
        if not isinstance(entry, Mapping):
            continue
        norm = normalize_usage(entry)
        for field in TOKEN_FIELDS:
            totals[field] += norm[field]
    return totals


def load_pricing_overrides(
    explicit: Mapping[str, Any] | None = None,
) -> dict[str, ModelPricing]:
    """Build the active pricing table from defaults, ``NAVAGENT_PRICING_JSON``, and explicit overrides."""
    table = dict(DEFAULT_PRICING)
    env_raw = os.environ.get("NAVAGENT_PRICING_JSON")
    if env_raw:
        try:
            parsed = json.loads(env_raw)
            if isinstance(parsed, Mapping):
                for model_name, spec in parsed.items():
                    table[str(model_name).strip().lower()] = ModelPricing.from_value(spec)
        except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Ignoring invalid NAVAGENT_PRICING_JSON: %s", exc)
    if explicit:
        for model_name, spec in explicit.items():
            table[str(model_name).strip().lower()] = ModelPricing.from_value(spec)
    return table


def lookup_pricing(
    model: str | None,
    *,
    served_model: str | None = None,
    pricing: Mapping[str, ModelPricing] | None = None,
) -> ModelPricing | None:
    """Resolve ``ModelPricing`` by exact model ID or stripped snapshot suffix."""
    table = pricing if pricing is not None else DEFAULT_PRICING
    candidates: list[str] = []
    for name in (served_model, model):
        if isinstance(name, str) and name.strip():
            lowered = name.strip().lower()
            candidates.append(lowered)
            stripped = _SNAPSHOT_SUFFIX_RE.sub("", lowered)
            if stripped and stripped != lowered:
                candidates.append(stripped)
    for key in candidates:
        if key in table:
            return table[key]
    return None


def estimate_cost_usd(
    provider: str,
    model: str,
    usage: Mapping[str, Any] | None,
    *,
    served_model: str | None = None,
    pricing: Mapping[str, ModelPricing] | None = None,
    cache_hit: bool = False,
) -> float | None:
    """Estimate request cost in USD, returning ``0.0`` on cache hits or ``None`` if unpriced."""
    if cache_hit:
        return 0.0
    if not isinstance(usage, Mapping):
        return None
    rate = lookup_pricing(model, served_model=served_model, pricing=pricing)
    if rate is None:
        return None

    norm = normalize_usage(usage)
    n_in = norm["input_tokens"]
    n_cached = min(norm["cached_tokens"], n_in)
    n_write = min(norm["cache_write_tokens"], max(0, n_in - n_cached))
    n_uncached = max(0, n_in - n_cached - n_write)
    n_out = norm["output_tokens"]

    # Default cache-write multiplier when not explicitly specified (1.25x input rate).
    write_rate = rate.cache_write_per_1m if rate.cache_write_per_1m is not None else rate.input_per_1m * 1.25
    cost = (
        n_uncached * rate.input_per_1m
        + n_cached * rate.cached_input_per_1m
        + n_write * write_rate
        + n_out * rate.output_per_1m
    ) / 1_000_000.0
    return round(cost, 8) if math.isfinite(cost) else None


def flat_usage_fields(usage: Mapping[str, Any] | None) -> dict[str, int]:
    """Return canonical top-level integer token fields for status/JSONL/MCAP payloads."""
    return normalize_usage(usage)
