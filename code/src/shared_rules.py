"""Dirty-only shared discovery and snapshot-local statistical detection."""
import copy, itertools, time
from collections import Counter
import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from tools_adapter import _valid, sha
from rule_scope import columns
from verification import Monitor

DISCOVERY = {
    "max_pairs": 256,
    "max_rules": 20,
    "min_repeat_rows": 3,
    "scope": "all schema predictor columns; pairwise complete cases",
    "selection": "RHS round-robin, confidence descending; existing C03 confidence/error/support retained",
}


def prepare(frame, schema, results):
    start = time.monotonic()
    rs = copy.deepcopy(results)
    old = next(x for x in rs if x["family"] == "C03")
    p = old["entry"]["parameters"]
    cols = [
        c
        for c, s in schema["columns"].items()
        if s.get("use_as_predictor", True) and any(_valid(v, s) for v in frame[c])
    ]
    audit = []
    eligible = []
    for a, b in list(itertools.permutations(cols, 2))[: DISCOVERY["max_pairs"]]:
        mask = frame[a].map(lambda v: _valid(v, schema["columns"][a])) & frame[b].map(
            lambda v: _valid(v, schema["columns"][b])
        )
        f = frame.loc[mask, [a, b]]
        n = len(f)
        groups = f.groupby(a)[b]
        sizes = groups.size()
        counts = f.groupby([a, b]).size()
        conf = sum(int(v.value_counts().max()) for _, v in groups) / max(n, 1)
        error = float(((sizes * sizes).sum() - (counts * counts).sum()) / max(n * (n - 1), 1))
        repeat = int(sizes[sizes >= 3].sum())
        ok = (
            n >= p["min_support"]
            and conf >= p["min_confidence"]
            and error <= p["max_error"]
            and repeat >= 3
        )
        record = {
            "lhs": [a],
            "rhs": b,
            "support": n,
            "confidence": conf,
            "pair_error": error,
            "repeat_rows": repeat,
            "eligible": ok,
        }
        audit.append(record)
        if ok:
            eligible.append(record)
    buckets = {
        c: sorted(
            [r for r in eligible if r["rhs"] == c], key=lambda r: (-r["confidence"], r["lhs"])
        )
        for c in cols
    }
    chosen = []
    while len(chosen) < DISCOVERY["max_rules"] and any(buckets.values()):
        for c in cols:
            if buckets[c] and len(chosen) < DISCOVERY["max_rules"]:
                chosen.append(buckets[c].pop(0))
    rules = [
        {
            "id": f"V8FD:{i}",
            "family": "C03",
            "kind": "fd",
            "tool": "bounded singleton FD discovery with full pairwise validation",
            "lhs": r["lhs"],
            "rhs": r["rhs"],
            "hard": False,
            "verification": r,
        }
        for i, r in enumerate(chosen)
    ]
    if rules:
        rs.append({"family": "C03", "entry": {"columns": cols}, "rules": rules, "violations": []})
    return rs, {
        "policy": DISCOVERY,
        "thresholds": p,
        "original_fd_count": sum(r.get("kind") != "pfd" for r in old["rules"]),
        "original_pfd_count": sum(r.get("kind") == "pfd" for r in old["rules"]),
        "original_scope": old["entry"]["columns"],
        "original_complete_rows": old.get("complete_rows"),
        "hypotheses": audit,
        "selected": rules,
        "seconds": time.monotonic() - start,
        "reference_read": False,
    }


def detect(frame, schema, results):
    start = time.monotonic()
    found = {}
    audit = []
    checker = Monitor([], schema)
    f = frame.set_index("__rid__")
    positions = {str(v): i for i, v in enumerate(frame["__rid__"])}
    for result in results:
        familycols = result["entry"]["columns"]
        for r in result["rules"]:
            cs = columns(r, familycols)
            good = pd.Series(True, index=f.index)
            for c in cs:
                good &= f[c].map(lambda v: _valid(v, schema["columns"][c]))
            sub = f[good]
            bad = []
            if len(sub):
                if r["family"] == "C03" and r.get("kind") != "pfd":
                    bad = sub.index[
                        sub.groupby(r["lhs"])[r["rhs"]].transform("nunique") > 1
                    ].tolist()
                elif r["family"] == "C06" and r.get("kind") != "unary_comparison":
                    from dc_verification import locate

                    ids, _ = locate(sub, r["expression"])
                    bad = [sub.index[i] for i in sorted(ids)]
                elif r["family"] == "C04" and r["rhs"][1] is None:
                    part = sub
                    for col, val in r["lhs"]:
                        if val is not None:
                            part = part[part[col] == val]
                    bad = part.index[
                        part.groupby([col for col, val in r["lhs"]])[r["rhs"][0]].transform(
                            "nunique"
                        )
                        > 1
                    ].tolist()
                elif r["family"] == "C05":
                    bad = sub.index[sub.duplicated(r["key_columns"], keep=False)].tolist()
                elif r["family"] == "C07":
                    ok = np.ones((len(sub), len(sub)), dtype=bool)
                    for i, b in enumerate(r["lhs_bounds"]):
                        if b > 0:
                            ok &= (
                                process.cdist(
                                    sub[familycols[i]].tolist(),
                                    sub[familycols[i]].tolist(),
                                    scorer=Levenshtein.normalized_similarity,
                                    dtype=np.float64,
                                    workers=1,
                                )
                                >= b
                            )
                    i, b = r["rhs"]
                    ok &= (
                        process.cdist(
                            sub[familycols[i]].tolist(),
                            sub[familycols[i]].tolist(),
                            scorer=Levenshtein.normalized_similarity,
                            dtype=np.float64,
                            workers=1,
                        )
                        < b
                    )
                    bad = sub.index[ok.any(axis=1) | ok.any(axis=0)].tolist()
                elif r["family"] == "C01":
                    c = r["column"]
                    d = r.get("observed_constraints", {})
                    mask = pd.Series(False, index=sub.index)
                    if r.get("kind") == "regex":
                        mask = ~sub[c].str.match(r["pattern"])
                    else:
                        if "min_length" in d:
                            mask |= sub[c].str.len() < d["min_length"]
                        if "max_length" in d:
                            mask |= sub[c].str.len() > d["max_length"]
                        if "allowed_values" in d:
                            mask |= ~sub[c].isin(d["allowed_values"])
                        if schema["columns"][c]["kind"] == "numeric":
                            mask |= pd.to_numeric(sub[c], errors="coerce").isna()
                    bad = sub.index[mask].tolist()
                elif r.get("kind") == "pfd":
                    from patterns import pattern_match

                    bad = sub.index[
                        sub[r["lhs"][0]].map(
                            lambda v: pattern_match(v, r["lhs_pattern"], r["lhs_mode"])
                        )
                        & ~sub[r["rhs"]].map(
                            lambda v: pattern_match(v, r["rhs_pattern"], r["rhs_mode"])
                        )
                    ].tolist()
                elif r["family"] == "C09":

                    def matches(item):
                        c, v = item.split("::", 1)
                        if c in r.get("numeric_bins", {}):
                            return (
                                pd.cut(
                                    pd.to_numeric(sub[c], errors="coerce"),
                                    r["numeric_bins"][c],
                                    include_lowest=True,
                                ).astype(str)
                                == v
                            )
                        return sub[c] == v

                    mask = pd.Series(True, index=sub.index)
                    for item in r["antecedents"]:
                        mask &= matches(item)
                    bad = sub.index[mask & ~matches(r["consequent"])].tolist()
                else:
                    bad = [i for i in sub.index if checker.count(sub, r, cs, i) > 0]
            for row in bad:
                for c in cs:
                    k = (positions[str(row)], c)
                    found.setdefault(k, []).append(r["id"])
            audit.append(
                {
                    "rule_id": r["id"],
                    "family": r["family"],
                    "kind": r.get("kind"),
                    "participating_columns": cs,
                    "validated_rows": len(sub),
                    "suspect_rows": len(bad),
                }
            )
    from soft_context import build

    soft = build(frame, schema)
    for x in soft["cells"]:
        found.setdefault((x["row_index"], x["column"]), []).extend(x["rule_ids"])
    return {
        "soft_context": soft,
        "snapshot_sha256": sha(frame),
        "cells": [
            {"row_index": i, "row_id": str(frame.iloc[i]["__rid__"]), "column": c, "rule_ids": ids}
            for (i, c), ids in sorted(found.items())
        ],
        "rules": audit,
        "seconds": time.monotonic() - start,
        "authority": "statistical suspect only, never confirm_wrong",
        "reference_read": False,
    }


def compile_constraints(results, cols, encoding=None):
    encoding = encoding or {}
    compiled = []
    audit = []
    for t in results:
        for r in t["rules"]:
            cs = columns(r, t["entry"]["columns"])
            reason = "predicate unsupported by categorical equality DC compiler"
            dc = None
            if not set(cs) <= set(cols):
                reason = "participating columns excluded from native typed input"
            elif r["family"] == "C03" and r.get("kind") != "pfd":
                dc = "t1&t2&" + "&".join(
                    [f"EQ(t1.{c},t2.{c})" for c in r["lhs"]] + [f'IQ(t1.{r["rhs"]},t2.{r["rhs"]})']
                )
            elif r["family"] == "C05":
                # HoloClean pair featurizer excludes identical tuple IDs, so equality-key DC is valid.
                dc = "t1&t2&" + "&".join(f"EQ(t1.{c},t2.{c})" for c in r["key_columns"])
            elif (
                r["family"] == "C09"
                and not r.get("numeric_bins")
                and all(c in encoding for c in cs)
            ):
                predicates = []
                for item in r["antecedents"]:
                    c, v = item.split("::", 1)
                    token = encoding[c].get(v, "__unobserved_constant__")
                    predicates.append(f"EQ(t1.{c},'{token}')")
                c, v = r["consequent"].split("::", 1)
                token = encoding[c].get(v, "__unobserved_constant__")
                predicates.append(f"IQ(t1.{c},'{token}')")
                dc = "t1&" + "&".join(predicates)
            elif r.get("kind") == "pfd":
                reason = "partial-value pattern dependency is not ordinary FD"
            if dc:
                compiled.append(dc)
            audit.append(
                {
                    "rule_id": r["id"],
                    "family": r["family"],
                    "kind": r.get("kind"),
                    "columns": cs,
                    "constraint": dc,
                    "status": "converted" if dc else "unsupported",
                    "reason": None if dc else reason,
                    "detection": "snapshot revalidated regardless of DC support",
                }
            )
    return compiled, audit
