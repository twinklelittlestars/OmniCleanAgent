def is_missing(value: str, spec: dict) -> bool:
    tokens = spec.get("missing_tokens", ["", "?", "nan", "null", "none", "n/a"])
    return str(value).strip().casefold() in {str(t).strip().casefold() for t in tokens}
