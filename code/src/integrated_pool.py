"""Current shared-rule local routes and KNN, with immutable donor provenance."""
import copy, json, time, hashlib
from collections import Counter
from candidates import Factory
from autonomous import Route, key
from tools_adapter import sha, save
from shared_rules import detect
from snapshot_rounds import guarded_routes
from rule_scope import columns


def prepare_local(frame, schema, rs, out):
    start = time.monotonic()
    detection = detect(frame, schema, rs)
    current = copy.deepcopy(rs)
    for r in current:
        r["violations"] = [
            {"row_id": x["row_id"], "column": x["column"]} for x in detection["cells"]
        ]
    from soft_context import knn_schema

    local_schema = knn_schema(schema, detection)
    factory = Factory(
        frame, local_schema, current, tools=["impute_mixed_knn", "verified_rule_repairs"]
    )
    factory.routes = [
        r for r in factory.routes if schema["columns"][r.target[1]].get("impute", True)
    ]
    save(out / "detection.json", detection)
    save(
        out / "local_summary.json",
        {
            "snapshot": sha(frame),
            "rules_sha256": hashlib.sha256(json.dumps(rs, sort_keys=True).encode()).hexdigest(),
            "routes": dict(Counter(r.name for r in factory.routes)),
            "groups": dict(Counter(r.group for r in factory.routes)),
            "seconds": time.monotonic() - start,
            "tools": factory.audit,
            "reference_read": False,
        },
    )
    save(out / "knn_candidates.json", factory.base)
    return factory, time.monotonic() - start


def routes_for(native, factory, engine, generation):
    routes = guarded_routes(native, engine, generation)
    taskcells = (
        {r.target for r in routes}
        | {r.target for r in factory.routes}
        | (set(engine.tasks) if engine else set())
    )
    rules = {r["id"]: (r, t["entry"]["columns"]) for t in factory.results for r in t["rules"]}
    for r in factory.routes:
        if r.name == "no_candidate":
            routes.append(r)
            continue
        if "rule_id" in r.provenance:
            rule, cols = rules[r.provenance["rule_id"]]
            readcols = (
                set(columns(rule, cols))
                if r.name in {"verified_fd", "verified_cfd", "verified_pfd_donor"}
                else set()
            )
            live = tuple(c for c in r.inputs if c in taskcells)
        else:
            readcols = set(factory.schema["columns"])
            live = ()
        # The mapping/KNN really read current snapshot columns; raw cells are frozen
        # evidence, only already published result versions become graph references.
        frozen = {c: factory.values[c] for c in r.inputs if c not in live}
        versions = (
            {
                c: t.version
                for c, t in engine.tasks.items()
                if t.state == "committed" and c[1] in readcols and c != r.target and c not in live
            }
            if engine
            else {}
        )
        refs = tuple(dict.fromkeys((*live, *versions)))

        def produce(observed, route=r, versions=versions, engine=engine, frozen=frozen):
            if engine and any(engine.tasks[c].version != v for c, v in versions.items()):
                return None
            return route.produce(
                {**frozen, **{c: observed[c] for c in route.inputs if c not in frozen}}
            )

        provenance = {
            **r.provenance,
            "generation": generation,
            "input_snapshot": factory.snapshot,
            "snapshot_columns_read": sorted(readcols),
            "snapshot_result_versions": {key(c): v for c, v in versions.items()},
            "live_target_inputs": [key(c) for c in live],
            "raw_snapshot_target_inputs": {key(c): v for c, v in frozen.items()},
            "_snapshot_cells": list(versions),
        }
        routes.append(Route(r.name, r.target, r.group, refs, produce, provenance))
    if engine:
        from query_scope import retain_unqueried

        routes = retain_unqueried(routes, native, factory, engine)
    return routes
