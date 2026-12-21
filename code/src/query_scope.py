"""Absence outside a tool's query scope is not evidence withdrawal."""
import json
from pathlib import Path
import pandas as pd
from autonomous import Route, key
from tools_adapter import _missing


def queried(native, factory):
    frame = factory.dirty
    schema = factory.schema
    cols = schema["columns"]
    scopes = {}
    for r in native:
        group = r["source_group"]
        if r["tool"] == "missForest":
            scopes[group] = {
                (str(row["__rid__"]), c)
                for _, row in frame.iterrows()
                for c, s in cols.items()
                if s.get("impute", True) and _missing(row[c], s)
            }
        else:
            path = r.get("cache_source") or r.get("_result_path")
            seen = set()
            scope = None
            while path and path not in seen:
                seen.add(path)
                p = Path(path)
                table = p.parent / "inf_values_dom.csv"
                if table.exists():
                    q = pd.read_csv(table, dtype=str, keep_default_na=False)
                    scope = {
                        (str(frame.iloc[int(x["_tid_"])]["__rid__"]), x["attribute"])
                        for x in q.to_dict("records")
                    }
                    break
                record = json.loads(p.read_text()) if p.exists() else {}
                path = record.get("cache_source")
            scopes[group] = scope  # Unknown scope cannot justify withdrawing unqueried support.
    scopes["dirty_neighbor_context"] = {
        (str(row["__rid__"]), c)
        for _, row in frame.iterrows()
        for c, s in cols.items()
        if s.get("impute", True) and _missing(row[c], s)
    } | {
        tuple(c)
        for c in schema.get("method_options", {})
        .get("impute_mixed_knn", {})
        .get("repair_cells", [])
    }
    scopes["dirty_relational_rules"] = set(factory.detected)
    return scopes


def retain_unqueried(routes, native, factory, engine):
    scopes = queried(native, factory)
    present = {(r.target, r.group) for r in routes if r.group != "no_support"}
    kept = []
    for old in engine.routes:
        if old.group == "no_support" or (old.target, old.group) in present:
            continue
        scope = scopes.get(old.group)
        if scope is not None and old.target in scope:
            continue
        if not engine.route_viable(old):
            continue  # Check actual availability, versions, schema.
        kept.append(
            Route(
                old.name,
                old.target,
                old.group,
                old.inputs,
                old.produce,
                {
                    **old.provenance,
                    "carried_valid_unqueried": True,
                    "query_scope_status": "unknown" if scope is None else "not_queried",
                },
            )
        )
    for c, g in sorted({(r.target, r.group) for r in kept}):
        engine.emit(
            "unqueried_evidence_retained",
            task=key(c),
            source_group=g,
            reason="query_scope_unknown_prior_still_valid"
            if scopes.get(g) is None
            else "not_queried_and_prior_independent_evidence_still_valid",
        )
    return routes + kept
