"""Event-maintained existing FD/CFD candidates; no new rule, vote or S/U.

Rules retain Factory thresholds (3 donors, .9, unique majority). A query excludes
its own row and falls back to original observations for genuinely self-derived
published donors. Every changed group is rebuilt before the next queue choice.
The original author/KNN snapshots and expensive Factory schedule are unchanged.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from collections.abc import Sequence
import hashlib, json, time
from pathlib import Path
from autonomous import Route, Task, key

MANAGED = {"verified_fd", "verified_cfd"}


def _raw(r):
    try:
        from cohort import unwrap_route

        return unwrap_route(r)
    except ImportError:
        return r


def _save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n")


class RouteIndex(Sequence):
    """Target-indexed live sequence. Local replacements never copy the full pool."""

    def __init__(self, by_target):
        self.by_target = by_target

    def __iter__(self):
        for routes in self.by_target.values():
            yield from routes

    def __len__(self):
        return sum(map(len, self.by_target.values()))

    def __getitem__(self, i):
        return list(self)[i]


class EventRules:
    def __init__(self, original, schema, results, routes, engine=None, out=None):
        self.started = time.monotonic()
        self.engine = engine
        self.schema = schema
        self.original = original.copy()
        self.original["__rid__"] = self.original["__rid__"].astype(str)
        self.indexed = self.original.set_index("__rid__")
        self.rows = {
            str(x["__rid__"]): {c: str(x[c]) for c in schema["columns"]}
            for x in self.original.to_dict("records")
        }
        self.current = {r: dict(v) for r, v in self.rows.items()}
        self.refs = {}
        self.lineage = {}
        self.version_lineage = {}
        self.out = Path(out) if out else None
        self.events = []
        self.counts = Counter()
        self.seconds = 0.0
        self.epoch = 0
        self.pending = set()
        self.in_flush = False
        self.valid_cache = {}
        self.rules = {}
        self.rules_by_col = defaultdict(set)
        for result in results:
            for rule in result.get("rules", []):
                if not (
                    (rule.get("family") == "C03" and rule.get("kind") != "pfd")
                    or rule.get("family") == "C04"
                ):
                    continue
                lhs = (
                    tuple(rule["lhs"])
                    if rule["family"] == "C03"
                    else tuple(c for c, v in rule["lhs"])
                )
                rhs = rule["rhs"] if rule["family"] == "C03" else rule["rhs"][0]
                if rhs in lhs or not schema["columns"].get(rhs, {}).get("impute", True):
                    continue
                conditions = (
                    {}
                    if rule["family"] == "C03"
                    else {c: str(v) for c, v in rule["lhs"] if v is not None}
                )
                rid = rule["id"]
                self.rules[rid] = {
                    "lhs": lhs,
                    "rhs": rhs,
                    "conditions": conditions,
                    "name": "verified_fd" if rule["family"] == "C03" else "verified_cfd",
                }
                for col in (*lhs, rhs):
                    self.rules_by_col[col].add(rid)
        self.base = defaultdict(list)
        self.retained_raw = defaultdict(dict)
        self.taskcells = {r.target for r in routes}
        for route in routes:
            route = _raw(route)
            if route.provenance.get("retained_raw_query_snapshot"):
                self._remember_raw(route)
            elif route.name not in MANAGED:
                self.base[route.target].append(route)
        self.members = {rid: defaultdict(set) for rid in self.rules}
        self.history = {rid: defaultdict(set) for rid in self.rules}
        self.domains = defaultdict(set)
        self.domain_rows = defaultdict(lambda: defaultdict(set))
        self.unknown = set()
        self.unknown_rows = defaultdict(set)
        self.entries = defaultdict(dict)
        self.target_rules = defaultdict(set)
        self.rule_targets = defaultdict(set)
        self.group_revision = Counter()
        self.group_hash = {}
        self.pending_groups = set()
        self.pending_pairs = set()
        self.changed_targets = set()
        for row, vals in self.rows.items():
            for col, value in vals.items():
                self._domain((row, col), value, schedule=False)
        self._seed_domains(routes)
        if engine is not None:
            for cell, task in engine.tasks.items():
                if (
                    task.state == "committed"
                    and str(engine.values[cell]) != self.rows[cell[0]][cell[1]]
                ):
                    self.current[cell[0]][cell[1]] = str(engine.values[cell])
                    self.refs[cell] = task.version
                    self._record_lineage(cell)
        for rid, v in self.rules.items():
            for row, vals in self.current.items():
                k = self._rowkey(rid, vals)
                if k is not None:
                    self.members[rid][k].add(row)
                    self.history[rid][k].add(row)
                old = self._rowkey(rid, self.rows[row])
                if old is not None:
                    self.history[rid][old].add(row)
            self.pending_groups.update((rid, k) for k in self.history[rid])
        self._calculate()
        self.seconds += time.monotonic() - self.started

    def _valid(self, cell, value):
        k = (cell, str(value))
        if k not in self.valid_cache:
            if self.engine is not None:
                ok = self.engine.validate(cell, str(value))
            else:
                from relclean.selector import validate_candidate

                p = {
                    "row_id": cell[0],
                    "column": cell[1],
                    "old_value": self.rows[cell[0]][cell[1]],
                    "new_value": str(value),
                    "method": "schema",
                    "source_group": "schema",
                }
                ok = validate_candidate(p, self.indexed, self.schema, indexed=True)[0]
            self.valid_cache[k] = bool(ok)
        return self.valid_cache[k]

    def _rowkey(self, rid, values):
        v = self.rules[rid]
        if not all(str(values[c]) == x for c, x in v["conditions"].items()):
            return None
        return tuple(str(values[c]) for c in v["lhs"])

    def _domain(self, cell, value, schedule=True):
        value = str(value)
        if value in self.domains[cell]:
            return
        self.domains[cell].add(value)
        self.domain_rows[cell[1]][value].add(cell[0])
        if schedule:
            for rid in self.rules_by_col.get(cell[1], ()):
                if cell[1] in self.rules[rid]["lhs"]:
                    self.pending_pairs.add((rid, cell[0]))

    def _seed_domains(self, routes):
        from finite_domains import declared_values

        vals = {(r, c): v for r, cols in self.rows.items() for c, v in cols.items()}
        for route in routes:
            route = _raw(route)
            if route.name in MANAGED or route.group == "no_support":
                continue
            finite = declared_values(route)
            if finite is not None:
                # Guards can temporarily reject this frozen proposal. Its
                # complete output domain is still the declared value, not an
                # arbitrary future value; guards and evidence remain intact.
                for value in finite:
                    self._domain(route.target, value, schedule=False)
                self.counts["finite_snapshot_domain_routes"] += 1
            try:
                value = route.produce({c: vals[c] for c in route.inputs})
            except (ValueError, TypeError, KeyError, ZeroDivisionError):
                value = None
            if value is not None:
                self._domain(route.target, str(value), schedule=False)
            # A dynamic nonmanaged producer may emit a future unseen value.
            # Preserve all mapping keys rather than prune a legitimate route.
            if (
                finite is None
                and route.inputs
                and not route.provenance.get("immutable_training_snapshot")
            ):
                self.unknown.add(route.target)
                self.unknown_rows[route.target[1]].add(route.target[0])

    def _matching_rows(self, rid, mapkey):
        v = self.rules[rid]
        sets = []
        for col, value in zip(v["lhs"], mapkey):
            sets.append(self.domain_rows[col].get(str(value), set()) | self.unknown_rows[col])
        return set.intersection(*sets) if sets else set(self.rows)

    def _matching_keys(self, rid, row):
        v = self.rules[rid]
        return [
            k
            for k in self.history[rid]
            if all(
                (row, c) in self.unknown or str(x) in self.domains[(row, c)]
                for c, x in zip(v["lhs"], k)
            )
        ]

    def _record_lineage(self, cell, seen=None):
        task = self.engine.tasks.get(cell)
        if not task:
            return set()
        token = (cell, task.version)
        if token in self.version_lineage:
            return self.version_lineage[token]
        seen = set() if seen is None else set(seen)
        if cell in seen:
            return {cell}
        seen.add(cell)
        ancestors = set()
        for text, ref in task.reads.items():
            parent = tuple(json.loads(text))
            ancestors.add(parent)
            old = (parent, ref["version"])
            if old in self.version_lineage:
                ancestors.update(self.version_lineage[old])
            elif (
                parent in self.engine.tasks and self.engine.tasks[parent].version == ref["version"]
            ):
                ancestors.update(self._record_lineage(parent, seen))
        self.version_lineage[token] = ancestors
        self.lineage[cell] = ancestors
        return ancestors

    def _entry(self, rid, mapkey, target_row):
        """Exact leave-one-out counts and actual published-version read scope."""
        v = self.rules[rid]
        target = (target_row, v["rhs"])
        counts = Counter()
        refs = {}
        donor_rows = []
        excluded = 0
        rows = self.history[rid].get(mapkey, set()) | self.members[rid].get(mapkey, set())
        self.counts["group_query_rows_scanned"] += len(rows)
        for row in sorted(rows):
            if row == target_row:
                self.counts["exclude_target_row"] += 1
                continue
            values = self.current[row]
            live = {c: self.refs[(row, c)] for c in (*v["lhs"], v["rhs"]) if (row, c) in self.refs}
            derived = any(target in self.lineage.get((row, c), set()) for c in live)
            if derived:
                values = self.rows[row]
                live = {}
                excluded += 1
                self.counts["exclude_self_derived_donor"] += 1
                self.counts["self_derived_original_fallback"] += 1
            actual = self._rowkey(rid, values)
            # Result-backed membership exclusions consume LHS versions only.
            for col, version in live.items():
                if actual == mapkey or col in v["lhs"]:
                    refs[(row, col)] = version
            if actual != mapkey:
                continue
            if not all(self._valid((row, c), values[c]) for c in (*v["lhs"], v["rhs"])):
                continue
            counts[values[v["rhs"]]] += 1
            donor_rows.append(row)
        order = counts.most_common()
        total = sum(counts.values())
        if (
            not order
            or order[0][1] < 3
            or order[0][1] / total < 0.9
            or (len(order) > 1 and order[0][1] <= order[1][1])
        ):
            return None
        return {
            "value": str(order[0][0]),
            "refs": refs,
            "donors": len(donor_rows),
            "count": order[0][1],
            "total": total,
            "excluded_self_derived": excluded,
        }

    def _update_pair_key(self, rid, row, mapkey):
        v = self.rules[rid]
        target = (row, v["rhs"])
        pair = (rid, row)
        entry = self._entry(rid, mapkey, row)
        if entry is not None:
            # Keep Factory's task discovery condition. An unrelated valid raw
            # value is not made a pending task merely for reading its column.
            currentkey = self._rowkey(rid, self.current[row])
            if target not in self.taskcells and not (
                currentkey == mapkey and entry["value"] != self.current[row][v["rhs"]]
            ):
                entry = None
        old = self.entries[pair].get(mapkey)
        if entry is None:
            self.entries[pair].pop(mapkey, None)
        else:
            self.entries[pair][mapkey] = entry
            self.target_rules[target].add(rid)
            self.rule_targets[rid].add(row)
            if target not in self.taskcells:
                self.taskcells.add(target)
                self.counts["new_rule_tasks"] += 1
                for nextid in self.rules_by_col.get(target[1], ()):
                    if target[1] in self.rules[nextid]["lhs"]:
                        self.pending_pairs.add((nextid, row))
            self._domain(target, entry["value"])
        if old != entry:
            self.changed_targets.add(target)
            if old is None and entry is not None:
                self.counts["candidate_key_added"] += 1
            elif old is not None and entry is None:
                self.counts["candidate_key_withdrawn"] += 1
            else:
                self.counts["candidate_key_updated"] += 1
            if self.engine is not None:
                self._event(
                    "event_rule_candidate_delta",
                    rule_id=rid,
                    task=key(target),
                    mapping_key=list(mapkey),
                    old_value=old["value"] if old else None,
                    new_value=entry["value"] if entry else None,
                    old_published_refs=len(old["refs"]) if old else 0,
                    new_published_refs=len(entry["refs"]) if entry else 0,
                    confirmed_wrong=False,
                )

    def _calculate(self):
        # Finite observed/candidate values; no scores or truth in closure.
        while self.pending_groups or self.pending_pairs:
            if self.pending_groups:
                rid, mapkey = min(self.pending_groups)
                self.pending_groups.remove((rid, mapkey))
                self.group_revision[(rid, mapkey)] += 1
                self.counts["group_recomputations"] += 1
                rows = self.history[rid].get(mapkey, set()) | self.members[rid].get(mapkey, set())
                self.group_hash[(rid, mapkey)] = hashlib.sha256(
                    json.dumps(
                        [
                            (
                                r,
                                {
                                    c: self.current[r][c]
                                    for c in (*self.rules[rid]["lhs"], self.rules[rid]["rhs"])
                                },
                            )
                            for r in sorted(rows)
                        ],
                        sort_keys=True,
                    ).encode()
                ).hexdigest()
                targets = self._matching_rows(rid, mapkey) | {
                    r for r in self.rule_targets[rid] if mapkey in self.entries[(rid, r)]
                }
                for row in sorted(targets):
                    self._update_pair_key(rid, row, mapkey)
            else:
                rid, row = min(self.pending_pairs)
                self.pending_pairs.remove((rid, row))
                for mapkey in self._matching_keys(rid, row):
                    self._update_pair_key(rid, row, mapkey)

    def _routes(self, target):
        result = list(self.base.get(target, ()))
        for rid in sorted(self.target_rules.get(target, ())):
            v = self.rules[rid]
            pairs = self.entries[(rid, target[0])]
            buckets = defaultdict(dict)
            lhs = tuple((target[0], c) for c in v["lhs"])
            live = tuple(c for c in lhs if c in self.taskcells)
            frozen = {c: self.rows[c[0]][c[1]] for c in lhs if c not in live}
            for mapkey, entry in pairs.items():
                selected = {
                    c: ver for c, ver in entry["refs"].items() if c not in live and c != target
                }
                signature = tuple(sorted(selected.items()))
                buckets[signature][mapkey] = entry
            for signature, mapping in buckets.items():
                selected = dict(signature)
                inputs = tuple(dict.fromkeys((*live, *selected)))

                def produce(observed, mapping=mapping, lhs=lhs, frozen=frozen, selected=selected):
                    if self.engine is not None and any(
                        c not in self.engine.tasks
                        or self.engine.tasks[c].state != "committed"
                        or self.engine.tasks[c].version != version
                        for c, version in selected.items()
                    ):
                        return None
                    mk = tuple(str(frozen[c] if c in frozen else observed[c]) for c in lhs)
                    entry = mapping.get(mk)
                    return entry["value"] if entry else None

                keys = sorted(mapping)
                provenance = {
                    "rule_id": rid,
                    "event_rule": "v29-exact-group-leave-one-out",
                    "generation": self.epoch,
                    "target_self_donor_excluded": True,
                    "self_derived_published_donors_fall_back_to_original": True,
                    "snapshot_sha256": hashlib.sha256(
                        json.dumps(
                            [(list(k), self.group_hash.get((rid, k))) for k in keys], sort_keys=True
                        ).encode()
                    ).hexdigest(),
                    "mapping_keys": [list(k) for k in keys],
                    "snapshot_result_versions": {key(c): ver for c, ver in selected.items()},
                    "live_target_inputs": [key(c) for c in live],
                    "raw_snapshot_target_inputs": {key(c): x for c, x in frozen.items()},
                    "_snapshot_cells": list(selected),
                    "support_threshold": {"minimum_donors": 3, "fraction": 0.9, "unique_top": True},
                    "source_group_unchanged": True,
                }
                result.append(
                    Route(v["name"], target, "dirty_relational_rules", inputs, produce, provenance)
                )
        result.extend(self.retained_raw.get(target, {}).values())
        if not result:
            result = [
                Route(
                    "no_candidate",
                    target,
                    "no_support",
                    (),
                    lambda _: None,
                    {"event_rule_retained_task": True},
                )
            ]
        return result

    def all_routes(self):
        return [route for target in sorted(self.taskcells) for route in self._routes(target)]

    def _event(self, event, **data):
        rec = {
            "event": event,
            "epoch": self.epoch,
            "phase": "initial" if self.epoch == 0 else "dynamic",
            **data,
        }
        self.events.append(rec)
        if self.out:
            self.out.mkdir(parents=True, exist_ok=True)
            with (self.out / "event_rules.jsonl").open("a") as h:
                h.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if self.engine is not None:
            self.engine.emit(event, epoch=self.epoch, **data)

    def note(self, cell):
        # Retain actual read ancestry even when an intermediate column is not
        # itself a rule input; no group work is charged for unrelated columns.
        self.pending.add(cell)

    def _sync(self):
        cells = sorted(self.pending)
        self.pending.clear()
        affected_rows = set()
        before = {}
        for cell in cells:
            row, col = cell
            task = self.engine.tasks.get(cell)
            old = (
                self.current[row][col],
                self.refs.get(cell),
                frozenset(self.lineage.get(cell, set())),
            )
            if task is not None and task.state == "committed":
                self._record_lineage(cell)
            active = (
                task is not None
                and task.state == "committed"
                and str(self.engine.values[cell]) != self.rows[row][col]
            )
            if active:
                value = str(self.engine.values[cell])
                version = task.version
                anc = self._record_lineage(cell)
            else:
                value = self.rows[row][col]
                version = None
                anc = set()
            if (value, version, frozenset(anc)) == old:
                continue
            if row not in before:
                before[row] = dict(self.current[row])
            self.current[row][col] = value
            if version is None:
                self.refs.pop(cell, None)
                self.lineage.pop(cell, None)
            else:
                self.refs[cell] = version
                self.lineage[cell] = set(anc)
            affected_rows.add(row)
            self.counts["published_input_updates"] += 1
        for row in sorted(affected_rows):
            columns = {c[1] for c in cells if c[0] == row}
            rids = set().union(*(self.rules_by_col[c] for c in columns))
            for rid in rids:
                oldkey = self._rowkey(rid, before[row])
                newkey = self._rowkey(rid, self.current[row])
                if oldkey is not None:
                    self.members[rid][oldkey].discard(row)
                    self.history[rid][oldkey].add(row)
                    self.pending_groups.add((rid, oldkey))
                if newkey is not None:
                    self.members[rid][newkey].add(row)
                    self.history[rid][newkey].add(row)
                    self.pending_groups.add((rid, newkey))
                # The changed row may influence a formerly visited group via
                # its now-published membership exclusion. No unrelated group.
                for k, history in self.history[rid].items():
                    if row in history:
                        self.pending_groups.add((rid, k))
        return len(affected_rows)

    def _remember_raw(self, route):
        # Preserve an actually established query, not every hypothetical raw
        # value. Its existing producer/version guards remain untouched.
        signature = hashlib.sha256(
            json.dumps(
                {
                    "name": route.name,
                    "group": route.group,
                    "target": route.target,
                    "inputs": route.inputs,
                    "snapshot": route.provenance.get("snapshot_sha256"),
                    "raw": route.provenance.get("raw_snapshot_target_inputs", {}),
                    "keys": route.provenance.get("mapping_keys", []),
                    "refs": route.provenance.get("snapshot_result_versions", {}),
                },
                sort_keys=True,
                default=str,
            ).encode()
        ).hexdigest()
        if signature in self.retained_raw[route.target]:
            return
        provenance = {
            **route.provenance,
            "retained_raw_query_snapshot": True,
            "retained_raw_query_reason": "discovering_a_new_task_does_not_withdraw_its_prior_independent_observation",
            "retained_raw_query_signature": signature,
            "current_input_query": False,
            "existing_version_guards_preserved": True,
        }
        self.retained_raw[route.target][signature] = Route(
            route.name, route.target, route.group, route.inputs, route.produce, provenance
        )
        self.counts["preserved_productive_raw_query_paths"] += 1

    def _preserve_new_task_raw_paths(self, targets):
        newtasks = self.taskcells - set(self.engine.tasks)
        if not newtasks:
            return
        cohort = getattr(self.engine, "admission_cohort", None)
        for target in sorted(targets):
            routes = (
                cohort.by_target.get(target, ())
                if cohort
                else self.engine.by_target.get(target, ())
            )
            for route in routes:
                route = _raw(route)
                if route.name not in MANAGED or route.provenance.get("retained_raw_query_snapshot"):
                    continue
                raw = {
                    tuple(json.loads(c))
                    for c in route.provenance.get("raw_snapshot_target_inputs", {})
                }
                if not raw & newtasks or not all(self.engine.available(c) for c in route.inputs):
                    continue
                try:
                    value = route.produce({c: self.engine.values[c] for c in route.inputs})
                except (ValueError, KeyError, TypeError, ZeroDivisionError):
                    value = None
                task = self.engine.tasks.get(target)
                if (
                    value is None
                    or (task and str(value) in task.banned)
                    or not self.engine.check(target, str(value))[0]
                ):
                    continue
                self._remember_raw(route)
                self._event(
                    "event_rule_raw_query_retained",
                    task=key(target),
                    newly_discovered_inputs=[key(c) for c in sorted(raw & newtasks)],
                    candidate=str(value),
                    source_group=route.group,
                    confirmed_wrong=False,
                )

    def _install_targets(self, targets):
        engine = self.engine
        targets = set(targets)
        self._preserve_new_task_raw_paths(targets)
        before = {
            c: set(getattr(engine.tasks[c], "support_groups", set()))
            for c in targets
            if c in engine.tasks and engine.tasks[c].state == "committed"
        }
        raw = {c: self._routes(c) for c in sorted(targets)}
        cohort = getattr(engine, "admission_cohort", None)
        wrapped = cohort.replace_targets(raw) if cohort else raw
        for target in sorted(wrapped):
            routes = wrapped[target]
            previous = engine.by_target.get(target, ())
            oldinputs = {c for r in previous for c in r.inputs}
            newinputs = {c for r in routes for c in r.inputs}
            hard = {
                c
                for constraint in engine.constraints_by_target.get(target, ())
                for c in constraint.inputs
            }
            for cell in oldinputs - newinputs - hard:
                engine.consumers[cell].discard(target)
            for cell in newinputs:
                engine.consumers[cell].add(target)
            if target not in engine.tasks:
                engine.tasks[target] = Task(target, engine.values[target])
                engine.ordinal[target] = len(engine.ordinal)
                engine.constant_available.pop(target, None)
                for consumer in engine.consumers[target]:
                    engine.rank_cache.pop(consumer, None)
                    engine.dirty.add(consumer)
            engine.by_target[target] = routes
            engine.rank_cache.pop(target, None)
            engine.dirty.add(target)
            engine.dirty.update(c for c in oldinputs | newinputs if c in engine.tasks)
        engine.routes = RouteIndex(engine.by_target)
        from support_review import reconcile

        reconcile(engine, before)

    def flush(self):
        if self.in_flush or not self.pending:
            return
        start = time.monotonic()
        self.in_flush = True
        try:
            changed = self._sync()
            if not changed:
                return
            self.epoch += 1
            self.changed_targets.clear()
            self._calculate()
            targets = set(self.changed_targets)
            if targets:
                self._install_targets(targets)
            self.counts["flushes"] += 1
            self.counts["targets_rebound"] += len(targets)
            self._event(
                "event_rule_refresh",
                changed_input_rows=changed,
                targets=len(targets),
                pending_followup=len(self.pending),
                confirmed_wrong=False,
            )
        finally:
            self.in_flush = False
            self.seconds += time.monotonic() - start

    def reset_after_batch(self, factory=None):
        """Keep this controller/hook, replace nonmanaged raw cohort after Factory."""
        start = time.monotonic()
        self.base = defaultdict(list)
        raw = getattr(self.engine, "admission_cohort", None)
        routes = raw.raw_routes if raw else list(self.engine.routes)
        for route in routes:
            route = _raw(route)
            if route.provenance.get("retained_raw_query_snapshot"):
                self._remember_raw(route)
            elif route.name not in MANAGED:
                self.base[route.target].append(route)
        self.taskcells.update(self.engine.tasks)
        self._seed_domains(routes)
        self.pending.update(c for c in self.engine.tasks if c[1] in self.rules_by_col)
        self._sync()
        self.changed_targets.clear()
        self.pending_groups.update((rid, k) for rid in self.rules for k in self.history[rid])
        self._calculate()
        targets = set(self.taskcells)
        self._install_targets(targets)
        self.counts["batch_resets"] += 1
        self.seconds += time.monotonic() - start

    def receipt(self):
        return {
            "version": "v29-event-FD-CFD",
            "rules": len(self.rules),
            "seconds": self.seconds,
            "counters": dict(self.counts),
            "epochs": self.epoch,
            "actual_group_versions": sum(self.group_revision.values()),
            "reference_read": False,
            "new_llm_calls": 0,
            "new_rules": 0,
            "source_groups_changed": False,
            "S_U_changed": False,
            "Factory_thresholds": {"minimum_donors": 3, "fraction": 0.9, "unique_top": True},
            "target_donor_excluded_initial_and_dynamic": True,
            "current_published_result_ancestors_excluded": True,
            "productive_original_query_paths_preserved_on_task_discovery": True,
            "queue_hook": "before each review/selection, after previous commit audit",
            "budget": "charged wall time; group/row operations counted; original two Factory builds remain separate",
        }


def prepare_initial(routes, original, schema, results, factory=None):
    start = time.monotonic()
    model = EventRules(original, schema, results, list(routes))
    prepared = model.all_routes()
    model.seconds = time.monotonic() - start
    receipt = model.receipt()
    receipt.update(input_routes=len(routes), output_routes=len(prepared))
    return prepared, receipt


def install(engine, original, schema, results, out, factory=None, native=None):
    start = time.monotonic()
    cohort = getattr(engine, "admission_cohort", None)
    raw = cohort.raw_routes if cohort else list(engine.routes)
    controller = EventRules(original, schema, results, raw, engine=engine, out=out)
    controller._install_targets(set(controller.taskcells))
    controller.changed_targets.clear()
    old_changed = engine.changed
    old_review = engine.review

    def changed(cell):
        old_changed(cell)
        controller.note(cell)

    def review():
        controller.flush()
        answer = old_review()
        controller.flush()
        return answer

    engine.changed = changed
    engine.review = review
    engine.event_rule_controller = controller
    controller.seconds += time.monotonic() - start - controller.seconds
    _save(Path(out) / "event_rules_install.json", controller.receipt())
    return controller
