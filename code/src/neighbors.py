"""Contextual KNN proposals and donor evidence."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_MISSING_TOKENS = ("", "?", "nan", "null", "none", "n/a")
METHOD_NAMES = ("impute_mixed_knn",)


@dataclass
class MethodResult:
    frame: pd.DataFrame
    proposals: list[dict]
    diagnostics: dict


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


def _canonical_number(value: float) -> str:
    if value == 0:
        return "0"
    if value.is_integer():
        return str(int(value))
    # This preserves ordinary dataset precision without binary float artifacts.
    return format(value, ".15g")


def _mode(values: list[str]) -> tuple[str | None, int]:
    if not values:
        return None, 0
    counts = Counter(values)
    chosen = min(counts, key=lambda raw: (-counts[raw], raw))
    return chosen, counts[chosen]


def _render_number(value: float, spec: dict, observed: list[str]) -> str | None:
    if spec.get("integer", False):
        # Half away from zero, rather than an accidental platform/string cast.
        value = float(math.floor(value + 0.5) if value >= 0 else math.ceil(value - 0.5))
    if not _numeric_allowed(value, spec):
        # A median can fall outside a discrete permitted domain.  Use the
        # closest observed valid value, with deterministic tie handling.
        possible = [
            (abs(num - value), raw, num)
            for raw in observed
            for num, _ in [_number(raw, spec)]
            if num is not None and _numeric_allowed(num, spec)
        ]
        if not possible:
            return None
        _, _, value = min(possible)
    plain_matches = [raw for raw in observed if _plain_number(raw) == value and _valid(raw, spec)]
    if plain_matches and not spec.get("normalize_numeric", False):
        return _mode(plain_matches)[0]
    if spec.get("normalize_numeric", False):
        return _canonical_number(value)
    # Reuse the common *ordinary* donor format when it does not round away
    # information.  No unit suffix or percentage is inferred from frequencies.
    scales = []
    for raw in observed:
        matched = re.fullmatch(r"[+-]?\d+(?:\.(\d+))?", raw.strip())
        if matched:
            scales.append(len(matched.group(1) or ""))
    if scales:
        counts = Counter(scales)
        scale = min(counts, key=lambda n: (-counts[n], n))
        rendered = f"{value:.{scale}f}"
        if _plain_number(rendered) == value:
            return rendered
    return _canonical_number(value)


class _Context:
    def __init__(self, dirty: pd.DataFrame, schema: dict, method: str, seed: int):
        if not isinstance(dirty, pd.DataFrame):
            raise TypeError("dirty must be a pandas DataFrame")
        if not dirty.columns.is_unique:
            raise ValueError("duplicate DataFrame columns are not supported")
        self.id_column = schema.get("id_column", "__rid__")
        if self.id_column not in dirty.columns:
            raise ValueError(f"missing immutable row ID column: {self.id_column}")
        identifiers = dirty[self.id_column]
        if identifiers.isna().any() or identifiers.duplicated().any():
            raise ValueError("row IDs must be non-null and unique")
        self.columns = [c for c in dirty.columns if c != self.id_column]
        declared = schema.get("columns", {})
        if set(declared) != set(self.columns):
            raise ValueError("schema columns must exactly match the data columns, excluding row ID")
        self.specs = {}
        for column in self.columns:
            spec = dict(declared[column])
            if "missing_tokens" not in spec and "missing_tokens" in schema:
                spec["missing_tokens"] = schema["missing_tokens"]
            if spec.get("kind", "categorical") not in {"numeric", "categorical"}:
                raise ValueError(f"unsupported kind for {column}")
            if "min" in spec and "max" in spec and float(spec["min"]) > float(spec["max"]):
                raise ValueError(f"min exceeds max for {column}")
            if not all(isinstance(value, str) for value in dirty[column]):
                raise TypeError(f"{column}: values must be strings (load CSV with dtype=str)")
            self.specs[column] = spec
        self.schema = schema
        self.original = dirty
        self.frame = dirty.copy(deep=True)
        self.method = method
        self.seed = int(seed)
        self.options = schema.get("method_options", {}).get(method, {})
        self.ids = identifiers.tolist()
        self.values = {c: dirty[c].to_numpy(dtype=object, copy=True) for c in self.columns}
        self.valid = {
            c: np.array([_valid(v, self.specs[c]) for v in self.values[c]], dtype=bool)
            for c in self.columns
        }
        self.missing = {
            c: np.array([_missing(v, self.specs[c]) for v in self.values[c]], dtype=bool)
            for c in self.columns
        }
        self.positions = {c: dirty.columns.get_loc(c) for c in self.columns}
        self.proposals: list[dict] = []
        self.applied = 0
        self.extra: dict = {}

    def dependency(self, row: int, column: str) -> dict:
        identifier = self.ids[row]
        if isinstance(identifier, np.generic):
            identifier = identifier.item()
        return {"row_id": identifier, "column": column}

    def propose(
        self,
        row: int,
        column: str,
        value: str,
        source_group: str,
        evidence: dict,
        dependencies: list[dict] | None = None,
        confidence: float | None = None,
        apply: bool = True,
    ) -> dict | None:
        old = self.values[column][row]
        if value == old and not self.options.get("include_retention", False):
            return None
        if not isinstance(value, str) or not _valid(value, self.specs[column]):
            raise ValueError(f"internal error: invalid candidate for {column}: {value!r}")
        proposal = {
            **self.dependency(row, column),
            "old_value": old,
            "new_value": value,
            "method": self.method,
            "source_group": source_group,
            "evidence": {**evidence, "selected": bool(apply)},
            "dependencies": dependencies or [],
        }
        if confidence is not None:
            proposal["confidence"] = float(confidence)
        self.proposals.append(proposal)
        if apply:
            self.frame.iat[row, self.positions[column]] = value
            self.applied += 1
        return proposal

    def finish(self) -> MethodResult:
        return MethodResult(
            self.frame,
            self.proposals,
            {
                "method": self.method,
                "seed": self.seed,
                "input_rows": len(self.original),
                "data_columns": len(self.columns),
                "candidate_proposals": len(self.proposals),
                "applied_changes": self.applied,
                "evidence_source": "input stage snapshot and declared schema only",
                "confidence_is_calibrated": False,
                "tie_handling": "deterministic; raw text then original row position as applicable",
                **self.extra,
            },
        )


def _column_fill(context: _Context, column: str) -> tuple[str | None, dict]:
    spec = context.specs[column]
    observed = context.values[column][context.valid[column]].tolist()
    evidence = {"donor_count": len(observed), "dependency_scope": "whole_column_aggregate"}
    if not observed:
        return None, evidence
    if spec.get("kind", "categorical") == "numeric":
        median = float(np.median([_number(raw, spec)[0] for raw in observed]))
        evidence.update({"aggregation": "median", "median": median})
        return _render_number(median, spec, observed), evidence
    value, support = _mode(observed)
    evidence.update({"aggregation": "mode", "support": support})
    return value, evidence


def impute_mixed_knn(dirty: pd.DataFrame, schema: dict, *, seed: int = 0) -> MethodResult:
    """Gower-style mixed distance; median/mode of k nearest valid donors.

    Categorical differences are equality mismatches, including numeric-looking
    nominal strings. Numeric differences are scaled by dirty-data valid range.
    Only jointly valid predictor cells contribute to a distance. No index/row ID
    is used. No-comparison cases explicitly fall back to a column aggregate.
    """
    context = _Context(dirty, schema, "impute_mixed_knn", seed)
    k = int(context.options.get("k", 5))
    min_shared = int(context.options.get("min_shared_features", 1))
    if k < 1 or min_shared < 1:
        raise ValueError("k and min_shared_features must be positive")
    numeric, ranges = {}, {}
    for column in context.columns:
        if context.specs[column].get("kind", "categorical") == "numeric":
            vals = np.array(
                [
                    _number(v, context.specs[column])[0] if good else np.nan
                    for v, good in zip(context.values[column], context.valid[column])
                ],
                dtype=float,
            )
            numeric[column] = vals
            good = vals[context.valid[column]]
            ranges[column] = float(np.max(good) - np.min(good)) if len(good) else 0.0
    fallbacks, no_donors = 0, 0
    query_audit = []
    from soft_context import derived

    repair_cells = {tuple(c) for c in context.options.get("repair_cells", [])}
    for column in context.columns:
        spec = context.specs[column]
        if not spec.get("impute", True):
            continue
        predictors = [
            c
            for c in context.columns
            if c not in derived(schema, column)
            and context.specs[c].get("use_as_predictor", True)
            and context.valid[c].any()
        ]
        for row in np.flatnonzero(
            context.missing[column]
            | np.array([(str(i), column) in repair_cells for i in context.ids])
        ):
            row = int(row)
            distance_sum = np.zeros(len(dirty), dtype=float)
            shared = np.zeros(len(dirty), dtype=int)
            query_predictors = []
            for predictor in predictors:
                if not context.valid[predictor][row]:
                    continue
                query_predictors.append(predictor)
                good = context.valid[predictor]
                if predictor in numeric:
                    scale = ranges[predictor]
                    difference = (
                        np.abs(numeric[predictor][good] - numeric[predictor][row]) / scale
                        if scale > 0
                        else np.zeros(np.count_nonzero(good))
                    )
                else:
                    difference = (
                        context.values[predictor][good] != context.values[predictor][row]
                    ).astype(float)
                distance_sum[good] += difference
                shared[good] += 1
            eligible = context.valid[column] & (shared >= min_shared)
            eligible[row] = False  # A nonempty target cannot be its own donor.
            scope = context.options.get("context_donors")
            if scope is not None:
                allowed = set(scope.get(column, {}).get(str(context.ids[row]), []))
                eligible &= np.array([str(i) in allowed for i in context.ids])
            qa = {
                "row_id": str(context.ids[row]),
                "column": column,
                "missing": bool(context.missing[column][row]),
                "eligible": int(eligible.sum()),
                "reason": None,
            }
            query_audit.append(qa)
            donors = np.flatnonzero(eligible)
            if not len(donors) and (scope is not None or not context.missing[column][row]):
                qa["reason"] = "no_compatible_context_donor"
                no_donors += 1
                continue  # No global-only guess for a nonempty conflict.
            if not len(donors):
                value, evidence = _column_fill(context, column)
                if value is None:
                    no_donors += 1
                    continue
                fallbacks += 1
                context.propose(
                    row,
                    column,
                    value,
                    "dirty_column_statistics",
                    {**evidence, "fallback": "no_comparable_neighbor", "k": k},
                )
                continue
            distances = distance_sum[donors] / shared[donors]
            ordered = np.lexsort((donors, -shared[donors], distances))
            # Include the entire equal-distance/equal-coverage boundary shell.
            # Physical row order must not select which equally close evidence counts.
            boundary = donors[ordered[min(k, len(donors)) - 1]]
            boundary_distance = distance_sum[boundary] / shared[boundary]
            selected = [
                int(p)
                for p in donors
                if distance_sum[p] / shared[p] < boundary_distance
                or (
                    distance_sum[p] / shared[p] == boundary_distance
                    and shared[p] >= shared[boundary]
                )
            ]
            selected.sort(
                key=lambda p: (
                    distance_sum[p] / shared[p],
                    -shared[p],
                    str(context.values[column][p]),
                )
            )
            selected_distances = [float(distance_sum[p] / shared[p]) for p in selected]
            observed = [context.values[column][p] for p in selected]
            evidence = {
                "k": k,
                "selected_neighbor_count": len(selected),
                "eligible_neighbor_count": len(donors),
                "distance": "mean normalized numeric difference and nominal mismatch",
                "neighbor_row_ids": [context.dependency(p, column)["row_id"] for p in selected],
                "neighbor_distances": selected_distances,
                "neighbor_shared_features": [int(shared[p]) for p in selected],
                "dependency_scope": "query and selected neighbors; search also reads other eligible rows",
            }
            if spec.get("kind", "categorical") == "numeric":
                median = float(np.median([_number(raw, spec)[0] for raw in observed]))
                value = _render_number(median, spec, observed)
                evidence.update({"aggregation": "neighbor_median", "median": median})
                confidence = 1.0 - float(np.mean(selected_distances))
            else:
                counts = Counter(observed)
                support = max(counts.values())
                leaders = [v for v, n in counts.items() if n == support]
                value = leaders[0] if len(leaders) == 1 else None
                evidence.update({"aggregation": "neighbor_mode", "support": support})
                confidence = support / len(observed)
            if value is None:
                qa["reason"] = "equal_support_values"
                no_donors += 1
                continue
            qa["value"] = value
            qa["retention"] = value == context.values[column][row]
            cells = {(row, p) for p in query_predictors}
            for neighbor in selected:
                cells.add((neighbor, column))
                cells.update((neighbor, p) for p in query_predictors if context.valid[p][neighbor])
            dependencies = [context.dependency(r, c) for r, c in sorted(cells)]
            context.propose(
                row,
                column,
                value,
                "dirty_neighbor_context",
                evidence,
                dependencies,
                confidence=max(0.0, min(1.0, confidence)),
            )
    context.extra.update(
        {
            "query_audit": query_audit,
            "k": k,
            "min_shared_features": min_shared,
            "global_fallback_count": fallbacks,
            "missing_cells_without_valid_donors": no_donors,
            "dependency_lists_are_complete_for_neighbor_search": False,
        }
    )
    return context.finish()
