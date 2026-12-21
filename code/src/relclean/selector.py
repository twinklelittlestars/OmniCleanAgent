"""Schema validation for a proposed edit."""
from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, InvalidOperation

import pandas as pd


from .io import is_missing


def validate_candidate(
    proposal: dict, dirty: pd.DataFrame, schema: dict, *, indexed: bool = False
) -> tuple[bool, str]:
    required = ["row_id", "column", "old_value", "new_value", "method", "source_group"]
    if any(not isinstance(proposal.get(key), str) for key in required):
        return False, "missing_or_nonstring_required_field"
    col = proposal["column"]
    if col not in schema["columns"]:
        return False, "unknown_or_id_column"
    table = dirty if indexed else dirty.set_index("__rid__")
    rid = proposal["row_id"]
    if rid not in table.index:
        return False, "unknown_row_id"
    if proposal["old_value"] != table.at[rid, col]:
        return False, "stale_old_value"
    value, spec = proposal["new_value"], schema["columns"][col]
    if not proposal["source_group"]:
        return False, "empty_source_group"
    if is_missing(value, spec):
        return False, "missing_candidate_not_a_known_value"
    if (
        spec["kind"] != "numeric"
        and spec.get("domain") is not None
        and value not in {str(v) for v in spec["domain"]}
    ):
        return False, "outside_declared_domain"
    if spec["kind"] == "numeric":
        try:
            number = Decimal(value)
        except InvalidOperation:
            return False, "invalid_numeric"
        if not number.is_finite():
            return False, "nonfinite_numeric"
        if spec.get("domain") is not None:
            allowed = []
            for item in spec["domain"]:
                try:
                    numeric_item = Decimal(str(item))
                    if numeric_item.is_finite():
                        allowed.append(numeric_item)
                except InvalidOperation:
                    continue
            if number not in allowed:
                return False, "outside_declared_domain"
        if spec.get("integer") and number != number.to_integral_value():
            return False, "nonintegral_numeric"
        if "min" in spec and number < Decimal(str(spec["min"])):
            return False, "below_declared_minimum"
        if "max" in spec and number > Decimal(str(spec["max"])):
            return False, "above_declared_maximum"
    return True, "valid"
