"""Soft detection only. Apply archived parameters on the scoped dirty table."""

from pathlib import Path
import os, csv, json
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein


def md(batch, r, frame, schema):
    cols = batch["entry"]["columns"]
    good = np.ones(len(frame), dtype=bool)
    for c in cols:
        good &= ~frame[c].str.lower().isin(schema[c]["missing_tokens"]).values
    a = frame.loc[good].reset_index(drop=True)
    assert len(a) == batch["complete_rows"]

    def matrix(i):
        v = a[cols[i]].tolist()
        return process.cdist(
            v, v, scorer=Levenshtein.normalized_similarity, dtype=np.float64, workers=1
        )

    match = np.triu(np.ones((len(a), len(a)), bool), 1)
    for i, b in enumerate(r["lhs_bounds"]):
        if b > 0:
            match &= matrix(i) >= b
    i, b = r["rhs"]
    n = int(match.sum())
    bad = match & (matrix(i) < b)
    x, y = np.where(bad)
    ids = set(a.loc[list(set(x) | set(y)), "__rid__"])
    return n, int(bad.sum()), ids


def qualify(batch, r, locations, frame, schema):
    family = r["family"]
    p = batch["entry"]["parameters"]
    v = r["verification"]
    n = batch["complete_rows"]
    cols = r["participating_columns"]
    if not cols or any(
        c not in schema
        or not schema[c].get("use_as_predictor", True)
        and not schema[c].get("impute", True)
        for c in cols
    ):
        return "protected_or_empty_scope"
    if not locations:
        return "no_current_violation"
    if r.get("hard", False):
        raise ValueError("unexpected hard constraint")
    if family == "C01":
        if r.get("kind") != "regex":
            return "descriptive_schema_only"
        n = v["full_rows"]
        if len(locations) / max(1, n) > p["max_error"]:
            return "format_error"
    elif family == "C03":
        n = v["support"]
        if r.get("kind") == "pfd":
            if v["violation_fraction"] > p["max_error"]:
                return "pattern_error"
        elif v["majority_confidence"] < p["min_confidence"] or v["g1_error"] > p["max_error"]:
            return "fd_quality"
    elif family == "C04":
        n = v["support"]
        if not v["holds"] or v["confidence"] < p["min_confidence"]:
            return "cfd_quality"
    elif family == "C05":
        if not v["accepted"] or v["pair_error"] > p["max_error"]:
            return "key_error"
        return "uniqueness_audit_only"
    elif family == "C06":
        if r.get("kind") == "unary_comparison":
            n = v["scope_rows"]
            if v["error"] > p["max_error"]:
                return "unary_error"
        elif (
            not v["native_presence_agrees"]
            or v["independent_ordered_pairs"] / max(1, n * (n - 1)) > p["max_error"]
        ):
            return "dc_conflict_or_error"
    elif family == "C07":
        n, bad, ids = md(batch, r, frame, schema)
        if ids != {i for i, c in locations}:
            return "md_location_disagreement"
        if bad / max(1, n) > p["max_error"] or 1 - bad / max(1, n) < p["min_confidence"]:
            return "md_quality"
    elif family == "C09":
        n = round(v["support"] * v["full_rows"])
        if v["confidence"] < p["min_confidence"]:
            return "association_quality"
    else:
        return "no_reviewed_filter"
    return "soft_suspect" if n >= p["min_support"] else "support"
