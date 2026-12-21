"""Evidence eligibility outside the unchanged queue core; public development labels only."""
import json, math, time
from collections import defaultdict, Counter
from pathlib import Path
from autonomous import Route


def wilson_upper(k, n):
    z = 1.959963984540054
    p = k / n
    return (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (
        1 + z * z / n
    )


def apply(routes, frame, schema, trace, labels, out, variant):
    start = time.monotonic()
    values = {
        (str(r["__rid__"]), c): str(r[c])
        for r in frame.to_dict("records")
        for c in schema["columns"]
    }
    inferred = {
        (str(frame.iloc[x["row_index"]]["__rid__"]), x["column"], x["value"]) for x in trace
    }
    filtered = []
    removed = []
    for r in routes:
        try:
            v = r.produce({c: values[c] for c in r.inputs})
        except (ValueError, KeyError, TypeError, ZeroDivisionError):
            v = None
        if (
            r.group == "author:BClean"
            and v is not None
            and str(v) == values[r.target]
            and (*r.target, str(v)) not in inferred
        ):
            removed.append(
                {
                    "row_id": r.target[0],
                    "column": r.target[1],
                    "value": str(v),
                    "reason": "unchanged_without_author_inference",
                }
            )
            continue
        filtered.append(r)
    (out / "provenance_abstentions.json").write_text(json.dumps(removed))
    if variant == "D":
        return filtered, {
            "seconds": time.monotonic() - start,
            "provenance_abstentions": len(removed),
            "calibration_abstentions": 0,
        }
    # Enumerate eligible snapshot values, deduplicate each source/cell/value.
    proposals = set()
    cellvalues = defaultdict(set)
    for r in filtered:
        try:
            v = r.produce({c: values[c] for c in r.inputs})
        except (ValueError, KeyError, TypeError, ZeroDivisionError):
            v = None
        if v is None or r.group == "no_support":
            continue
        v = str(v)
        rid, col = r.target
        if v.strip().lower() in schema["columns"][col].get("missing_tokens", [""]):
            continue
        proposals.add((rid, col, r.group, v))
        cellvalues[r.target].add(v)
    truth = labels.set_index("__rid__")
    stats = defaultdict(lambda: [0, 0])
    for rid, col, g, v in sorted(proposals):
        if rid not in truth.index or col not in truth.columns:
            continue
        action = "keep" if v == values[rid, col] else "change"
        if action == "keep" and len(cellvalues[rid, col]) < 2:
            continue
        for key in [(g, col, action), (g, "*", action)]:
            stats[key][0] += int(v == truth.at[rid, col])
            stats[key][1] += 1
    decisions = {}
    audit = []
    for g, col, action in sorted(
        {(g, c, "keep" if v == values[r, c] else "change") for r, c, g, v in proposals}
    ):
        key = (g, col, action)
        k, n = stats[key]
        scope = "column"
        if n < 5:
            k, n = stats[g, "*", action]
            scope = "source"
        eligible = n >= (5 if scope == "column" else 20)
        upper = wilson_upper(k, n) if n else None
        reject = eligible and upper < 0.5
        decisions[key] = reject
        audit.append(
            {
                "group": g,
                "column": col,
                "action": action,
                "scope": scope,
                "correct": k,
                "n": n,
                "wilson_upper": upper,
                "reject": reject,
                "sample_sufficient": eligible,
            }
        )
    admitted = []
    abstentions = []
    for r in filtered:

        def produce(observed, route=r):
            v = route.produce(observed)
            if v is None:
                return None
            action = "keep" if str(v) == values[route.target] else "change"
            if action == "keep" and len(cellvalues[route.target]) < 2:
                return v
            return None if decisions.get((route.group, route.target[1], action), False) else v

        try:
            before = r.produce({c: values[c] for c in r.inputs})
            after = produce({c: values[c] for c in r.inputs})
            if before is not None and after is None:
                abstentions.append(
                    {
                        "row_id": r.target[0],
                        "column": r.target[1],
                        "group": r.group,
                        "value": str(before),
                    }
                )
        except (ValueError, KeyError, TypeError, ZeroDivisionError):
            pass
        admitted.append(
            Route(
                r.name,
                r.target,
                r.group,
                r.inputs,
                produce,
                {**r.provenance, "eligibility": "public-dev-negative-evidence-v18"},
            )
        )
    (out / "calibration.json").write_text(json.dumps(audit, indent=2))
    (out / "calibration_abstentions.json").write_text(json.dumps(abstentions))
    return admitted, {
        "seconds": time.monotonic() - start,
        "provenance_abstentions": len(removed),
        "calibration_abstentions": len(abstentions),
        "public_dev_rows": len(labels),
        "in_sample_development": True,
    }
