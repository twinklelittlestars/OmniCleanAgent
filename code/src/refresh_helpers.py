"""Bounded real local-tool refresh. No reference access, no changes to S/U or review."""
import json, time
from collections import Counter
from autonomous import Route, key
from integrated_pool import prepare_local, routes_for
from dynamic import replace_routes
from query_scope import queried
from rule_scope import columns
from tools_adapter import sha
from need import qualify


def save(p, x):
    p.write_text(json.dumps(x, indent=2, default=str))


def bind(route, refs, engine, generation, snapshot):
    # References are published values substituted into this invocation, not every
    # task the tool could have used. Unmodified original observations remain raw.
    refs = {c: v for c, v in refs.items() if c != route.target and c not in route.inputs}
    inputs = tuple(dict.fromkeys((*route.inputs, *refs)))

    def produce(observed):
        if any(engine.tasks[c].version != v for c, v in refs.items()):
            return None
        return route.produce({c: observed[c] for c in route.inputs})

    return Route(
        route.name,
        route.target,
        route.group,
        inputs,
        produce,
        {
            **route.provenance,
            "generation": generation,
            "input_snapshot": snapshot,
            "_snapshot_cells": list(refs),
            "snapshot_result_versions": {key(c): v for c, v in refs.items()},
            "actual_refresh": True,
        },
    )


def snapshot(engine, original, schema):
    frame = original.copy()
    refs = {}
    for i, row in frame.iterrows():
        for c in schema["columns"]:
            cell = (str(row["__rid__"]), c)
            t = engine.tasks.get(cell)
            if t and t.state == "committed" and engine.values[cell] != str(row[c]):
                frame.at[i, c] = engine.values[cell]
                refs[cell] = t.version
    return frame, refs


def inventory(routes, engine):
    rows = []
    for r in routes:
        if r.group == "no_support":
            continue
        try:
            v = r.produce({c: engine.values[c] for c in r.inputs})
        except (ValueError, TypeError, KeyError, ZeroDivisionError):
            v = None
        if v is not None:
            rows.append(
                {
                    "row_id": r.target[0],
                    "column": r.target[1],
                    "value": str(v),
                    "group": r.group,
                    "route": r.name,
                    "available": all(engine.available(c) for c in r.inputs),
                    "schema_valid": engine.check(r.target, str(v))[0],
                    "generation": r.provenance.get("generation", 0),
                    "inputs": len(r.inputs),
                }
            )
    return rows


def sig(rows):
    return {
        (r["row_id"], r["column"], r["value"], r["group"])
        for r in rows
        if r["available"] and r["schema_valid"]
    }
