"""Optional-null proposal eligibility. No label or reference input; no extra votes."""
import json, time
from collections import defaultdict, Counter
from autonomous import Route


def qualify(routes, frame, schema, out):
    start = time.monotonic()
    values = {
        (str(r["__rid__"]), c): str(r[c])
        for r in frame.to_dict("records")
        for c in schema["columns"]
    }

    def missing(cell):
        return values[cell].strip().casefold() in {
            str(x).strip().casefold()
            for x in schema["columns"][cell[1]].get("missing_tokens", [""])
        }

    def required(cell):
        s = schema["columns"][cell[1]]
        return s.get("required") is True or s.get("nullable") is False

    # Only already-admitted, independently executable frozen proposals corroborate.
    # A still-pending relational path is not treated as available support.
    independent = defaultdict(set)
    for r in routes:
        if r.inputs or r.group == "no_support" or not missing(r.target):
            continue
        try:
            v = r.produce({})
        except (ValueError, TypeError, KeyError, ZeroDivisionError):
            v = None
        if v is not None:
            independent[r.target, str(v)].add(r.group)
    output = []
    audit = []
    for r in routes:
        # Existing actual rule paths keep their inputs and core availability checks.
        relationship = bool(r.provenance.get("rule_id"))

        def produce(observed, route=r, relationship=relationship):
            v = route.produce(observed)
            if v is None or not missing(route.target) or required(route.target) or relationship:
                return v
            return v if len(independent[route.target, str(v)]) >= 2 else None

        try:
            before = r.produce({c: values[c] for c in r.inputs})
            after = produce({c: values[c] for c in r.inputs})
        except (ValueError, TypeError, KeyError, ZeroDivisionError):
            before = after = None
        if before is not None and missing(r.target):
            audit.append(
                {
                    "row_id": r.target[0],
                    "column": r.target[1],
                    "source_group": r.group,
                    "value": str(before),
                    "accepted": after is not None,
                    "required": required(r.target),
                    "relationship_path": relationship,
                    "independent_groups": sorted(independent[r.target, str(before)]),
                    "reason": "required"
                    if required(r.target)
                    else "existing_relation_path"
                    if relationship
                    else "corroborated"
                    if after is not None
                    else "optional_missing_without_corroboration",
                    "input_scope": "original immutable snapshot; live rule inputs unchanged",
                }
            )
        output.append(
            Route(
                r.name,
                r.target,
                r.group,
                r.inputs,
                produce,
                {**r.provenance, "missing_basis_policy": "v19-optional-null"},
            )
        )
    (out / "missing_basis.json").write_text(json.dumps(audit, indent=2))
    return output, {
        "seconds": time.monotonic() - start,
        "accepted_paths": sum(x["accepted"] for x in audit),
        "abstained_paths": sum(not x["accepted"] for x in audit),
        "by_reason": dict(Counter(x["reason"] for x in audit)),
    }
