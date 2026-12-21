"""Validity checks for dirty inputs."""
from typing import Any
import math, re

DEFAULT_MISSING_TOKENS = ("", "?", "nan", "null", "none", "n/a")


def _missing(raw: str, spec: dict) -> bool:
    tokens = spec.get("missing_tokens", DEFAULT_MISSING_TOKENS)
    return raw.strip().casefold() in {str(t).strip().casefold() for t in tokens}


def _plain_number(raw: Any) -> float | None:
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _number(raw: str, spec: dict) -> tuple[float | None, bool]:
    """Parse ordinary numbers or explicitly declared units/percentages.

    The boolean denotes an explicitly declared decoration that was removed.
    It does not authorize silently replacing ordinary numeric strings.
    """
    value = _plain_number(raw)
    if value is not None:
        return value, False
    stripped = raw.strip()
    if spec.get("percent_allowed", False) and stripped.endswith("%"):
        value = _plain_number(stripped[:-1])
        if value is not None:
            return value / 100.0, True
    suffixes = sorted(spec.get("unit_suffixes", []), key=len, reverse=True)
    for suffix in suffixes:
        if suffix and stripped.casefold().endswith(suffix.casefold()):
            value = _plain_number(stripped[: -len(suffix)])
            if value is not None:
                return value, True
    return None, False


def _numeric_allowed(value: float, spec: dict) -> bool:
    if not math.isfinite(value):
        return False
    if spec.get("integer", False) and not math.isclose(
        value, round(value), rel_tol=0.0, abs_tol=1e-9
    ):
        return False
    if "min" in spec and value < float(spec["min"]):
        return False
    if "max" in spec and value > float(spec["max"]):
        return False
    if "domain" in spec:
        domain = [_plain_number(v) for v in spec["domain"]]
        if not any(v is not None and value == v for v in domain):
            return False
    return True


def _valid(raw: str, spec: dict) -> bool:
    if _missing(raw, spec):
        return False
    if spec.get("kind", "categorical") == "numeric":
        value, _ = _number(raw, spec)
        return value is not None and _numeric_allowed(value, spec)
    return "domain" not in spec or raw in {str(v) for v in spec["domain"]}
