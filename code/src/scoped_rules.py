"""Precise published-result scope for frozen FD/CFD donor mappings.

Only adapter routes/indexes change. Source groups, S/U, checks and feedback
remain the frozen engine's responsibility. Raw observations never become
uncompleted-result prerequisites merely because a tool scanned their column.
"""
from collections import defaultdict
from autonomous import Route, key


def rule_views(factory):
    definitions = {r["id"]: r for x in factory.results for r in x["rules"]}
    views = {}
    for route in factory.routes:
        rid = route.provenance.get("rule_id")
        if route.name not in {"verified_fd", "verified_cfd"} or rid in views:
            continue
        definition = definitions[rid]
        defaults = route.produce.__defaults__
        assert (
            defaults and len(defaults) == 2 and isinstance(defaults[1], dict)
        ), "Factory mapping contract changed"
        lhs = (
            definition["lhs"]
            if definition["family"] == "C03"
            else [c for c, v in definition["lhs"]]
        )
        rhs = definition["rhs"] if definition["family"] == "C03" else definition["rhs"][0]
        conditions = (
            {}
            if definition["family"] == "C03"
            else {c: str(v) for c, v in definition["lhs"] if v is not None}
        )
        views[rid] = {
            "lhs": tuple(lhs),
            "rhs": rhs,
            "conditions": conditions,
            "mapping": defaults[1],
        }
    return views


def reachable_domains(factory, engine, native, views):
    """Conservative finite closure; uncertain domains fall back to every key.

    No confidence, S, evaluation score or label participates in reachability.
    The finite domains include raw/original values and every supplied proposal,
    even ones later rejected by admission. This only avoids unreachable branch
    allocation; it cannot remove a candidate the existing frozen route can emit.
    """
    domains = defaultdict(set)
    unknown = set()
    for c, v in factory.values.items():
        domains[c].add(str(v))
    for c, v in engine.values.items():
        domains[c].add(str(v))
    for c, t in engine.tasks.items():
        domains[c].add(str(t.original))
    for rec in native.values() if isinstance(native, dict) else native:
        for p in rec.get("proposals", []):
            domains[(str(p["row_id"]), p["column"])].add(str(p["new_value"]))
    for p in factory.base:
        domains[(str(p["row_id"]), p["column"])].add(str(p["new_value"]))
    # Existing independent/carry routes can contain suggestions outside the
    # current Factory. If a non-FD dynamic producer cannot be enumerated safely,
    # use an unknown domain rather than prune its future output.
    fresh_pairs = {(r.target, r.group) for r in factory.routes if r.group != "no_support"}
    for r in list(engine.routes) + list(factory.routes):
        if r.group == "no_support":
            continue
        if r.provenance.get("rule_id") in views:
            if (r.target, r.group) in fresh_pairs:
                continue
            # An unqueried older live rule may be carried. Its mapping domain
            # is not the current Factory mapping, so never prune its outputs.
            unknown.add(r.target)
            continue
        if r.inputs and not r.provenance.get("immutable_training_snapshot"):
            unknown.add(r.target)
            continue
        try:
            v = r.produce({c: engine.values.get(c, factory.values.get(c)) for c in r.inputs})
        except (ValueError, TypeError, KeyError, ZeroDivisionError):
            v = None
        if v is not None:
            domains[r.target].add(str(v))
    fd = [r for r in factory.routes if r.provenance.get("rule_id") in views]
    iterations = 0
    fallback = False
    while True:
        iterations += 1
        changed = False
        for r in fd:
            view = views[r.provenance["rule_id"]]
            cells = [(r.target[0], c) for c in view["lhs"]]
            if any(c in unknown for c in cells) and r.target not in unknown:
                unknown.add(r.target)
                changed = True
            values = {
                str(v)
                for k, v in view["mapping"].items()
                if all(c in unknown or str(x) in domains[c] for c, x in zip(cells, k))
            }
            new = values - domains[r.target]
            if new:
                domains[r.target].update(new)
                changed = True
        if not changed:
            break
        if iterations >= 32:
            # A larger cyclic domain is not silently cut off. Every affected FD
            # target becomes unknown, so route allocation retains all map keys.
            unknown.update(
                c
                for r in fd
                for c in [(r.target[0], x) for x in views[r.provenance["rule_id"]]["lhs"]]
            )
            fallback = True
            break
    return (
        domains,
        unknown,
        {
            "closure_iterations": iterations,
            "unknown_input_cells": len(unknown),
            "closure_fallback_all_keys": fallback,
        },
    )


class GroupScopeIndex:
    def __init__(self, frame, refs, engine, views):
        self.engine = engine
        self.refs = dict(refs)
        self.views = views
        self.rows = {
            str(x["__rid__"]): {k: str(v) for k, v in x.items() if k != "__rid__"}
            for x in frame.to_dict("records")
        }
        self.members = {}
        self.version_refs = {}
        self.invalid = defaultdict(set)
        self.targets = defaultdict(lambda: defaultdict(set))
        self.rules_by_cell = defaultdict(set)
        self.invalidations = []
        for rid, v in views.items():
            members = defaultdict(list)
            for row, values in self.rows.items():
                if all(values[c] == x for c, x in v["conditions"].items()):
                    members[tuple(values[c] for c in v["lhs"])].append(row)
            self.members[rid] = members
            scoped = {}
            for k, rows in members.items():
                if k not in v["mapping"]:
                    continue
                cells = {(row, c) for row in rows for c in (*v["lhs"], v["rhs"])}
                scoped[k] = {c: version for c, version in refs.items() if c in cells}
            self.version_refs[rid] = scoped
            # Membership changes can affect a group the changed row did not
            # belong to before. The invalidation index tracks all actually
            # substituted published cells, separately from support graph edges.
            for c in refs:
                if c[1] in {*v["lhs"], v["rhs"]} and c[0] in self.rows:
                    self.rules_by_cell[c].add(rid)

    def note_change(self, cell):
        if cell not in self.refs:
            return set()
        task = self.engine.tasks.get(cell)
        if task and task.version == self.refs[cell] and task.state == "committed":
            return set()
        affected = set()
        for rid in self.rules_by_cell.get(cell, ()):
            v = self.views[rid]
            old = self.rows[cell[0]]
            now = {c: self.engine.values.get((cell[0], c), x) for c, x in old.items()}
            keys = set()
            for row in [old, now]:
                if all(str(row[c]) == x for c, x in v["conditions"].items()):
                    keys.add(tuple(str(row[c]) for c in v["lhs"]))
            keys = {k for k in keys if k in v["mapping"]} - self.invalid[rid]
            if not keys:
                continue
            self.invalid[rid].update(keys)
            for k in keys:
                affected.update(self.targets[rid][k])
            self.invalidations.append(
                {
                    "source": key(cell),
                    "rule_id": rid,
                    "invalidated_keys": [list(k) for k in sorted(keys)],
                    "reason": "published_group_membership_or_value_version_changed",
                    "confirmed_wrong": False,
                }
            )
        return affected


def bind_scoped(fresh, factory, frame, refs, engine, native, generation, snapshot, fallback_bind):
    views = rule_views(factory)
    index = GroupScopeIndex(frame, refs, engine, views)
    index.epoch = str(snapshot) + ":" + str(generation)
    domains, unknown, closure = reachable_domains(factory, engine, native, views)
    result = []
    stats = {
        "input_routes": len(fresh),
        "fd_routes": 0,
        "fd_key_branches": 0,
        "fd_empty_mappings": 0,
        "broad_published_refs": 0,
        "scoped_published_refs": 0,
        "knn_full_training_scope_preserved": 0,
        **closure,
    }
    for r in fresh:
        if r.group == "no_support":
            result.append(r)
            continue
        rid = r.provenance.get("rule_id")
        view = views.get(rid)
        if not view:
            # Preserve the actual global training/search dependency for KNN and
            # existing conservative treatment of unimplemented rule subtypes.
            readcols = set(factory.schema["columns"])
            if rid:
                from rule_scope import columns

                definition = next(
                    (rule, entry["entry"]["columns"])
                    for entry in factory.results
                    for rule in entry["rules"]
                    if rule["id"] == rid
                )
                readcols = set(columns(*definition))
            selected = {c: v for c, v in refs.items() if c[1] in readcols}
            result.append(fallback_bind(r, selected, engine, generation, snapshot))
            if r.group == "dirty_neighbor_context":
                stats["knn_full_training_scope_preserved"] += 1
            continue
        stats["fd_routes"] += 1
        row = r.target[0]
        cells = [(row, c) for c in view["lhs"]]
        possible = [
            k
            for k in view["mapping"]
            if all(c in unknown or str(x) in domains[c] for c, x in zip(cells, k))
        ]
        if not possible:
            # This route genuinely cannot emit any value under the finite
            # current producer pool. Keep an explicit abstaining route.
            stats["fd_empty_mappings"] += 1
            result.append(
                Route(
                    r.name,
                    r.target,
                    r.group,
                    r.inputs,
                    lambda _: None,
                    {**r.provenance, "scope": "no_reachable_mapping_key"},
                )
            )
            continue
        for mapkey in possible:
            selected = {
                c: v
                for c, v in index.version_refs[rid].get(mapkey, {}).items()
                if c != r.target and c not in r.inputs
            }
            inputs = tuple(dict.fromkeys((*r.inputs, *selected)))
            stats["fd_key_branches"] += 1
            stats["broad_published_refs"] += sum(
                c[1] in {*view["lhs"], view["rhs"]} and c != r.target and c not in r.inputs
                for c in refs
            )
            stats["scoped_published_refs"] += len(selected)
            index.targets[rid][mapkey].add(r.target)
            frozen = {c: factory.values[c] for c in cells if c not in r.inputs}

            def produce(
                observed, r=r, rid=rid, mapkey=mapkey, selected=selected, cells=cells, frozen=frozen
            ):
                if tuple(str(frozen[c] if c in frozen else observed[c]) for c in cells) != mapkey:
                    return None
                if mapkey in index.invalid[rid]:
                    return None
                if any(engine.tasks[c].version != v for c, v in selected.items()):
                    return None
                return r.produce({c: observed[c] for c in r.inputs})

            result.append(
                Route(
                    r.name,
                    r.target,
                    r.group,
                    inputs,
                    produce,
                    {
                        **r.provenance,
                        "generation": generation,
                        "input_snapshot": snapshot,
                        "actual_refresh": True,
                        "scope": "FD/CFD actual donor group",
                        "mapping_key": list(mapkey),
                        "scope_epoch": index.epoch,
                        "snapshot_result_versions": {key(c): v for c, v in selected.items()},
                        "_snapshot_cells": list(selected),
                        "scope_invalidation": "published membership/value changes indexed separately; no extra support vote",
                    },
                )
            )
    stats["output_routes"] = len(result)
    return result, index, stats


def install_scope_index(engine, index, routes=None):
    engine.local_scope_index = index
    previous = getattr(engine, "local_scope_indices", {})
    active = {
        r.provenance.get("scope_epoch") for r in (routes if routes is not None else engine.routes)
    }
    engine.local_scope_indices = {epoch: i for epoch, i in previous.items() if epoch in active}
    engine.local_scope_indices[index.epoch] = index
    if getattr(engine, "scope_change_hook_installed", False):
        return
    engine.scope_change_hook_installed = True
    original = engine.changed
    pending = []
    active = [False]

    def changed(cell):
        original(cell)
        pending.append(cell)
        if active[0]:
            return
        active[0] = True
        try:
            while pending:
                source = pending.pop()
                affected = set()
                for current in getattr(engine, "local_scope_indices", {}).values():
                    affected.update(current.note_change(source))
                if not affected:
                    continue
                before = {
                    c: set(getattr(engine.tasks[c], "support_groups", set()))
                    for c in affected
                    if c in engine.tasks and engine.tasks[c].state == "committed"
                }
                for c in affected:
                    engine.rank_cache.pop(c, None)
                    engine.dirty.add(c)
                engine.emit(
                    "local_mapping_scope_invalidated",
                    source=key(source),
                    affected_tasks=len(affected),
                    confirmed_wrong=False,
                )
                from support_review import reconcile

                reconcile(engine, before)
        finally:
            active[0] = False

    engine.changed = changed
