"""Refresh wiring only; the frozen S/U queue and feedback engine are unchanged."""
import json
from collections import defaultdict, Counter
from autonomous import Engine, Route, Task, key


def replace_routes(engine, routes):
    from support_review import capture, reconcile

    before = capture(engine)
    # Keep tasks visible even when a refreshed tool abstains.
    existing = {r.target for r in routes}
    routes = list(routes) + [
        Route("no_candidate", c, "no_support", (), lambda _: None)
        for c in engine.tasks
        if c not in existing
    ]
    fresh = Engine(
        engine.values,
        routes,
        engine.constraints,
        validate=engine.validate,
        mode=engine.mode,
        seconds=engine.seconds,
        trial_budget=engine.trial_budget,
        correction_budget=engine.correction_budget,
        monitor=engine.monitor,
    )
    tasks = dict(engine.tasks)
    for c, t in fresh.tasks.items():
        tasks.setdefault(c, t)
    keep = {
        k: engine.__dict__[k]
        for k in ["values", "events", "evidence", "actions", "started", "monitor", "log"]
    }
    engine.__dict__.update(fresh.__dict__)
    engine.__dict__.update(keep)
    engine.tasks = tasks
    engine.ordinal = {c: i for i, c in enumerate(tasks)}
    engine.dirty = set(tasks)
    engine.pending = {c for c, t in tasks.items() if t.state == "pending_review"}
    engine.constant_available = {
        c: engine.validate(c, v) for c, v in engine.values.items() if c not in tasks
    }
    for c, t in tasks.items():
        sources = [tuple(json.loads(x)) for x in t.reads]
        import loc

        loc.update(engine, c, sources)
    engine.stop = None
    reconcile(engine, before)


def routes_from(results, engine=None, version=0):
    routes = []
    for result in results:
        if result["status"] != "executed":
            continue
        cols = set(result["read_scope"]["columns"])
        reads = (
            tuple(c for c, t in engine.tasks.items() if t.state == "committed" and c[1] in cols)
            if engine
            else ()
        )
        for p in result["proposals"]:
            target = (str(p["row_id"]), p["column"])
            refs = tuple(c for c in reads if c != target)
            routes.append(
                Route(
                    result["tool"],
                    target,
                    p["source_group"],
                    refs,
                    lambda _, v=p["new_value"]: v,
                    {
                        "input_snapshot": result["input_sha256"],
                        "tool_generation": version,
                        "native_read_scope": result["read_scope"],
                        "live_result_versions": {key(c): engine.tasks[c].version for c in refs}
                        if engine
                        else {},
                    },
                )
            )
    return routes
