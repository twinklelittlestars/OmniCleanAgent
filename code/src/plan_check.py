"""Dirty profile -> real model plan -> local column/parameter validation."""
import json

FAMILIES = {
    "C01": (
        "basic type/format/domain/missing/distribution",
        "TDDA/Rexpy/pandas; nonempty columns. Observed bounds are not hard business limits.",
    ),
    "C02": (
        "semantic-domain consistency",
        "AutoTest pretrained semantic constraints; requires matching domain and available pretrained resources.",
    ),
    "C03": (
        "FD/approximate FD/partial-value Pattern FD",
        "Desbordante Pyro; repeated categorical determinants. Partial-value Pattern FD is separate, not ordinary approximate FD.",
    ),
    "C04": (
        "conditional FD",
        "Desbordante FDFirst; sufficiently supported conditions and repeated groups.",
    ),
    "C05": (
        "unique column combination",
        "Desbordante PyroUCC exact/approximate keys; Provider repeated across measures is not duplicate entity evidence.",
    ),
    "C06": (
        "denial constraints",
        "Desbordante FastADC; complete-case rows and comparable column predicates; statistical rules only.",
    ),
    "C07": (
        "matching dependencies",
        "Desbordante HyMD; configured string similarities; similarity alone does not justify merging records.",
    ),
    "C08": (
        "order dependencies",
        "Desbordante Order; meaningful ordered attributes, not CSV row order.",
    ),
    "C09": (
        "association rules",
        "mlxtend fpgrowth; categorical transactions, supported combinations. Avoid identifier one-hot explosion.",
    ),
}
# Bounded adapter parameters; rule-specific discovery retains these exact settings.
PARAMS = {
    "max_lhs": {"type": "integer", "minimum": 1, "maximum": 2},
    "min_support": {"type": "integer", "minimum": 2, "maximum": 1000},
    "min_confidence": {"type": "number", "minimum": 0.5, "maximum": 1},
    "max_error": {"type": "number", "minimum": 0, "maximum": 0.2},
    "max_rules": {"type": "integer", "minimum": 1, "maximum": 100},
    "sample_rows": {"type": "integer", "minimum": 30, "maximum": 1000},
}
SCHEMA = {
    "type": "object",
    "properties": {
        "rules": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "rule_type": {"type": "string", "enum": list(FAMILIES)},
                    "columns": {"type": "array", "minItems": 1, "items": {"type": "string"}},
                    "reason": {"type": "string"},
                    "parameters": {
                        "type": "object",
                        "properties": PARAMS,
                        "required": list(PARAMS),
                        "additionalProperties": False,
                    },
                },
                "required": ["rule_type", "columns", "reason", "parameters"],
                "additionalProperties": False,
            },
        },
        "excluded": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "rule_type": {"type": "string", "enum": list(FAMILIES)},
                    "reason": {"type": "string"},
                },
                "required": ["rule_type", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["rules", "excluded"],
    "additionalProperties": False,
}


def validate(plan, columns):
    import jsonschema

    jsonschema.validate(plan, SCHEMA)
    seen = set()
    for x in plan["rules"]:
        if (
            not x["columns"]
            or len(set(x["columns"])) != len(x["columns"])
            or set(x["columns"]) - set(columns)
        ):
            raise ValueError("Invalid input columns")
        if x["rule_type"] in seen:
            raise ValueError("Duplicate family selection")
        seen.add(x["rule_type"])
        if x["parameters"]["max_rules"] > 20 or x["parameters"]["sample_rows"] > 300:
            raise ValueError("Pre-registered family budget: max_rules<=20, sample_rows<=300")
        if x["rule_type"] not in {"C01", "C02"} and len(x["columns"]) < 2:
            raise ValueError("Multi-column family requires >=2 columns")
    excluded = [x["rule_type"] for x in plan["excluded"]]
    if (
        len(excluded) != len(set(excluded))
        or seen & set(excluded)
        or seen | set(excluded) != set(FAMILIES)
    ):
        raise ValueError("Each of nine families must be selected or excluded exactly once")
    return plan


def validate_profile(plan, profile):
    return validate(plan, profile["columns"])
