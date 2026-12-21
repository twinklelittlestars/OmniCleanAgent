"""Bounded dirty-only hypotheses. Never a constraint, vote, or wrong oracle."""
import re, copy, hashlib, json
from collections import Counter, defaultdict

POLICY = {
    "version": "v13-soft-1",
    "min_group": 3,
    "min_repeated_target": 2,
    "max_contexts_per_target": 1,
    "max_context_columns": 32,
    "max_group_rows": 256,
    "date_policy": "exact raw embedded-date signature; absent date is separate, not imputed",
    "selection": "most distinct repeated non-temporal values, lexical column tie; no reference or confidence cutoff",
}
DATE = re.compile(r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{4})\b")
CLOCK = re.compile(r"\d{1,2}:\d{2}")


def valid(v, s):
    return str(v).strip().lower() not in {
        str(x).lower() for x in s.get("missing_tokens", ["", "nan", "null", "none", "?"])
    }


def derived(s, target):
    out = {target}
    changed = True
    while changed:
        changed = False
        for c, sp in s["columns"].items():
            parents = sp.get("derived_from", sp.get("source_columns", []))
            parents = [parents] if isinstance(parents, str) else parents
            if set(parents) & out and c not in out:
                out.add(c)
                changed = True
    return out


def build(frame, schema):
    cols = schema["columns"]
    ids = frame["__rid__"].astype(str).tolist()
    values = {c: frame[c].astype(str).tolist() for c in cols}
    temporal = {c for c in cols if any(CLOCK.search(v) or DATE.search(v) for v in values[c])}
    qualifiers = [
        c
        for c, s in cols.items()
        if s.get("role") in {"date", "version", "event", "event_id", "event_date"}
        or re.search(r"(^|_)(date|version|event_id)($|_)", c)
    ]
    ranked = []
    for c, s in cols.items():
        if (
            s.get("kind") == "numeric"
            or not s.get("use_as_predictor", True)
            or c in temporal
            or c in qualifiers
        ):
            continue
        counts = Counter(v for v in values[c] if valid(v, s))
        repeated = sum(3 <= n <= POLICY["max_group_rows"] for n in counts.values())
        if len(counts) < 2 or len(counts) >= len(frame) or not repeated:
            continue
        ranked.append((-repeated, c))
    ranked = sorted(ranked)[: POLICY["max_context_columns"]]
    witnesses = []
    cells = {}
    contexts = {}
    donors = {}
    audit = []
    for target, sp in cols.items():
        if not sp.get("impute", True):
            continue
        excluded = derived(schema, target)
        keys = [c for _, c in ranked if c not in excluded][: POLICY["max_contexts_per_target"]]
        contexts[target] = keys
        for c in keys:
            groups = defaultdict(list)
            # Dates are compatibility guards, not target-derived predictors or votes.
            for i in range(len(frame)):
                if not valid(values[c][i], cols[c]):
                    continue
                signature = tuple((q, values[q][i]) for q in qualifiers if q not in excluded)
                dates = tuple(sorted({d for tc in temporal for d in DATE.findall(values[tc][i])}))
                groups[(values[c][i], signature, dates)].append(i)
            for (value, scope, dates), rows in sorted(groups.items()):
                if not POLICY["min_group"] <= len(rows) <= POLICY["max_group_rows"]:
                    continue
                for i in rows:
                    donors.setdefault(target, {})[ids[i]] = [ids[j] for j in rows if j != i]
                observed = [i for i in rows if valid(values[target][i], sp)]
                counts = Counter(values[target][i] for i in observed)
                if len(counts) < 2 or max(counts.values()) < POLICY["min_repeated_target"]:
                    continue
                wid = (
                    "soft:"
                    + hashlib.sha256(
                        json.dumps([target, c, value, scope, dates], sort_keys=True).encode()
                    ).hexdigest()[:20]
                )
                witnesses.append(
                    {
                        "id": wid,
                        "target": target,
                        "context_columns": [c],
                        "context_values": [value],
                        "event_scope": scope,
                        "raw_date_signature": dates,
                        "rows": [ids[i] for i in observed],
                        "raw_values": [values[target][i] for i in observed],
                        "source": "dirty snapshot repeated context",
                        "authority": "suspect only",
                        "event_identity_confirmed": False,
                    }
                )
                for i in observed:
                    cells.setdefault((i, target), []).append(wid)
        audit.append(
            {
                "column": target,
                "context_columns": keys,
                "reason": None if keys else "no eligible repeated non-temporal context",
            }
        )
    return {
        "policy": POLICY,
        "witnesses": witnesses,
        "cells": [
            {"row_index": i, "row_id": ids[i], "column": c, "rule_ids": ws}
            for (i, c), ws in sorted(cells.items())
        ],
        "contexts": contexts,
        "donors": donors,
        "audit": audit,
        "reference_read": False,
    }


def knn_schema(schema, detection):
    s = copy.deepcopy(schema)
    soft = detection["soft_context"]
    o = s.setdefault("method_options", {}).setdefault("impute_mixed_knn", {})
    o.update(
        {
            "repair_cells": [
                (x["row_id"], x["column"])
                for x in detection["cells"]
                if schema["columns"][x["column"]].get("impute", True)
            ],
            "include_retention": True,
            "context_donors": soft["donors"],
            "context_columns": soft["contexts"],
            "soft_context_policy": POLICY,
        }
    )
    return s
