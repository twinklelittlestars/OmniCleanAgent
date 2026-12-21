"""Remove only disproven placeholder task seeds before initial engine creation.

This layer does not rank, execute, confirm, or remove any real proposal. The
caller must pass routes AFTER provenance admission. Keep candidates, deferred
producers, explicit suspects, missing cells, actual trusted-result prerequisites
and previously created tasks are retained. Raw observations are never deleted.
"""
from __future__ import annotations
from collections import Counter
from copy import copy
import json
import time


def _cell(value):
    if isinstance(value, str):
        value = json.loads(value)
    return str(value[0]), str(value[1])


def _cells(value):
    if isinstance(value, dict):
        if "cells" in value:
            return _cells(value["cells"])
        return {_cell(c) for c in value}
    result = set()
    for item in value:
        result.add(
            (str(item["row_id"]), str(item["column"])) if isinstance(item, dict) else _cell(item)
        )
    return result


def prune_tasks(
    tasks,
    raw_routes,
    detection,
    original,
    schema,
    removed_provenance,
    *,
    required_result_inputs=(),
    existing_tasks=()
):
    """Return (task_set, routes, audit), keeping original route order/functions.

    ``raw_routes`` means the surviving source routes after policy.apply and
    need.qualify, before the runner adds uncovered no_candidate placeholders.
    This must be applied identically for Static and Agent. Do not use it to
    remove existing queue/review tasks during refresh.

    A route may retain an input in a removed task position: its original cell
    still exists and is read as a raw observation, not a published task result.
    This is allowed only after exact existing schema validation succeeds. An
    explicit requirement for a trusted result always prevents removal.
    """
    from relclean.selector import validate_candidate

    start = time.monotonic()
    tasks = {_cell(c) for c in tasks}
    routes = list(raw_routes)
    detected = _cells(detection)
    existing = _cells(existing_tasks)
    original = original.copy()
    original["__rid__"] = original["__rid__"].astype(str)
    indexed = original.set_index("__rid__")
    values = {(str(r), c): str(v) for r, row in indexed.iterrows() for c, v in row.items()}
    removed = {}
    for record in removed_provenance:
        if record.get("reason") != "unchanged_without_author_inference":
            continue
        cell = str(record["row_id"]), str(record["column"])
        # A copied/foreign snapshot receipt must not prune a current task.
        if cell in values and str(record["value"]) == values[cell]:
            removed[cell] = record
    real_targets = {
        r.target for r in routes if not (r.group == "no_support" and r.name == "no_candidate")
    }
    required = _cells(required_result_inputs)
    for route in routes:
        p = route.provenance
        if p.get("requires_trusted_result") is True:
            required.update(route.inputs)
        for field in (
            "required_result_inputs",
            "requires_trusted_inputs",
            "actual_result_inputs",
            "_snapshot_cells",
        ):
            if p.get(field):
                required.update(_cells(p[field]))
        for field in ("snapshot_result_versions", "live_result_versions"):
            if p.get(field):
                required.update(_cells(p[field]))
    pruned = set()
    protected = Counter()
    rows = []
    for cell in sorted(tasks & set(removed)):
        sp = schema["columns"][cell[1]]
        value = values[cell]
        if cell in existing:
            reason = "existing_task"
        elif cell in detected:
            reason = "explicit_detection"
        elif value.strip().casefold() in {
            str(x).strip().casefold() for x in sp.get("missing_tokens", [""])
        }:
            reason = "missing_cell"
        elif cell in real_targets:
            reason = "real_or_deferred_route"
        elif cell in required:
            reason = "actual_trusted_result_requirement"
        else:
            valid, _ = validate_candidate(
                {
                    "row_id": cell[0],
                    "column": cell[1],
                    "old_value": value,
                    "new_value": value,
                    "method": "schema",
                    "source_group": "schema",
                },
                indexed,
                schema,
                indexed=True,
            )
            reason = (
                "validated_original_observation_only"
                if valid
                else "original_value_not_schema_legal"
            )
        if reason == "validated_original_observation_only":
            pruned.add(cell)
        else:
            protected[reason] += 1
        rows.append(
            {
                "row_id": cell[0],
                "column": cell[1],
                "removed_task_seed": cell in pruned,
                "reason": reason,
            }
        )
    cleaned = []
    converted_inputs = set()
    dropped_placeholders = 0
    for route in routes:
        if route.target in pruned:
            assert route.group == "no_support" and route.name == "no_candidate"
            dropped_placeholders += 1
            continue
        raw_inputs = set(route.inputs) & pruned
        if raw_inputs:
            converted_inputs.update(raw_inputs)
            provenance = dict(route.provenance)
            if "live_target_inputs" in provenance:
                provenance["live_target_inputs"] = [
                    c for c in provenance["live_target_inputs"] if _cell(c) not in raw_inputs
                ]
            provenance["raw_snapshot_target_inputs"] = {
                **provenance.get("raw_snapshot_target_inputs", {}),
                **{json.dumps(list(c), ensure_ascii=False): values[c] for c in sorted(raw_inputs)},
            }
            provenance["v29_task_scope_raw_observations"] = {
                json.dumps(list(c), ensure_ascii=False): {
                    "value": values[c],
                    "version": 0,
                    "kind": "original_raw_observation_not_task_result",
                }
                for c in sorted(raw_inputs)
            }
            route = copy(route)
            route.provenance = provenance
        cleaned.append(route)
    # This invariant protects keep/alternative/deferred proposals indiscriminately.
    before = [r for r in routes if not (r.group == "no_support" and r.name == "no_candidate")]
    after = [r for r in cleaned if not (r.group == "no_support" and r.name == "no_candidate")]
    assert len(before) == len(after)
    assert all(
        (a.name, a.target, a.group, a.inputs, a.produce)
        == (b.name, b.target, b.group, b.inputs, b.produce)
        for a, b in zip(before, after)
    )
    audit = {
        "version": "v29-provenance-orphan-only",
        "seconds": time.monotonic() - start,
        "initial_tasks": len(tasks),
        "retained_tasks": len(tasks - pruned),
        "removed_orphan_tasks": len(pruned),
        "disproved_placeholder_seed_cells": len(set(removed) & tasks),
        "protected_reasons": dict(protected),
        "real_routes_before": len(before),
        "real_routes_after": len(after),
        "real_route_functions_inputs_order_unchanged": True,
        "dropped_no_support_placeholders": dropped_placeholders,
        "raw_input_cells_restored": len(converted_inputs),
        "raw_input_cells": [list(c) for c in sorted(converted_inputs)],
        "decisions": rows,
        "reference_read": False,
        "S_U_priority_changed": False,
        "keep_proposal_removed": False,
        "scope": "before initial engine creation; preserve every existing task at refresh",
    }
    return tasks - pruned, cleaned, audit
