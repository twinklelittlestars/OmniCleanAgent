"""Current-cohort admission, using frozen v18 E training and v19 need rules.

No score, reference, source weight, source-group change, S/U or new dependency.
Rejected wrappers are never reused as raw producers. Conflict eligibility is
computed simultaneously from actual available/legal pre-gate producers; the
learned E decision table is unchanged. Optional-null support uses the same two
independent zero-live-input sources, required and relationship exemptions.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time

from autonomous import Route, key


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")


def unwrap_route(route):
    """Strip only recognized old admission wrappers, never dependency binders."""
    seen = set()
    while id(route) not in seen:
        seen.add(id(route))
        direct = getattr(route, "admission_raw_route", None)
        if direct is not None:
            route = direct
            continue
        producer = route.produce
        filename = str(getattr(getattr(producer, "__code__", None), "co_filename", ""))
        defaults = getattr(producer, "__defaults__", ()) or ()
        eligibility = route.provenance.get("eligibility")
        recognized = (
            filename.endswith("/src/policy.py")
            and eligibility == "public-dev-negative-evidence-v18"
        )
        recognized |= (
            filename.endswith("/src/need.py")
            and route.provenance.get("missing_basis_policy") == "v19-optional-null"
        )
        recognized |= eligibility == "frozen-original-v18-calibration" and filename.endswith(
            "/refresh.py"
        )
        if recognized and defaults and isinstance(defaults[0], Route):
            route = defaults[0]
            continue
        break
    return route


def unwrap_routes(routes):
    return [unwrap_route(r) for r in routes]


class FrozenAdmissionCohort:
    def __init__(
        self, raw_routes, frame, schema, calibration, engine_getter, out=None, previous=None
    ):
        self.original = {
            (str(row["__rid__"]), c): str(row[c])
            for row in frame.to_dict("records")
            for c in schema["columns"]
        }
        self.frame = frame
        self.schema = schema
        self.indexed = frame.set_index("__rid__")
        self.decisions = {
            (x["group"], x["column"], x["action"]): bool(x["reject"]) for x in calibration
        }
        self.calibration = list(calibration)
        self.engine_getter = engine_getter
        self.out = Path(out) if out else None
        self.by_target = defaultdict(list)
        self.wrapped_by_target = {}
        for route in unwrap_routes(raw_routes):
            self.by_target[route.target].append(route)
        self.epoch = 0
        self._sessions = []
        self._assumed = []
        self.previous = dict(previous.previous) if previous else {}
        self.counts = Counter()
        self.events = []
        self.seconds = 0.0
        self._wrap_targets(self.by_target)

    @property
    def raw_routes(self):
        return [route for routes in self.by_target.values() for route in routes]

    @property
    def routes(self):
        return [route for routes in self.wrapped_by_target.values() for route in routes]

    def _wrap_targets(self, targets):
        for target in targets:
            wrapped_routes = []
            for route in self.by_target[target]:

                def produce(observed, raw=route):
                    return self._evaluate(raw.target, observed).get(id(raw))

                wrapped = Route(
                    route.name,
                    route.target,
                    route.group,
                    route.inputs,
                    produce,
                    {
                        **route.provenance,
                        "admission": "v29-current-cohort-frozen-E-and-need",
                        "independent_validation": False,
                        "source_groups_unchanged": True,
                    },
                )
                wrapped.admission_raw_route = route
                wrapped.admission_cohort = self
                wrapped_routes.append(wrapped)
            self.wrapped_by_target[target] = wrapped_routes

    def replace_targets(self, replacements):
        """Update only given target cohorts; return their wrapped paths.

        The caller updates actual engine route/dependency indexes using these
        paths. No whole-pool list is materialized on this incremental path.
        """
        for target, routes in replacements.items():
            fresh = unwrap_routes(routes)
            assert all(r.target == target for r in fresh)
            self.by_target[target] = fresh
        self._wrap_targets(replacements)
        self.invalidate(replacements)
        return {target: self.wrapped_by_target[target] for target in replacements}

    @contextmanager
    def session(self, assumed=None):
        self._sessions.append({})
        self._assumed.append(assumed)
        try:
            yield
        finally:
            self._assumed.pop()
            self._sessions.pop()

    @contextmanager
    def assumption(self, assumed):
        self._assumed.append(assumed)
        try:
            yield
        finally:
            self._assumed.pop()

    def invalidate(self, targets=None):
        self.epoch += 1
        for cache in self._sessions:
            cache.clear()
        engine = self.engine_getter()
        if engine is not None:
            for target in set(targets if targets is not None else self.by_target):
                engine.rank_cache.pop(target, None)
                if hasattr(engine, "dirty"):
                    engine.dirty.add(target)

    def replace_raw_routes(self, targets, new_raw_routes):
        """Replace complete target cohorts; caller installs returned full routes.

        Dependency indexes must be replaced by the caller's normal route-update
        path. This method never adds evidence edges or modifies trusted results.
        """
        targets = set(targets)
        fresh = unwrap_routes(new_raw_routes)
        assert all(r.target in targets for r in fresh)
        replacements = {target: [] for target in targets}
        for route in fresh:
            replacements[route.target].append(route)
        self.replace_targets(replacements)
        return self.routes

    def _legal(self, target, value, engine):
        if engine is not None:
            task = engine.tasks.get(target)
            if task and str(value) in task.banned:
                return False
            return bool(engine.check(target, str(value))[0])
        from relclean.selector import validate_candidate

        p = {
            "row_id": target[0],
            "column": target[1],
            "old_value": self.original[target],
            "new_value": str(value),
            "method": "schema",
            "source_group": "schema",
        }
        return bool(validate_candidate(p, self.indexed, self.schema, indexed=True)[0])

    def _missing(self, target, value):
        return str(value).strip().casefold() in {
            str(x).strip().casefold()
            for x in self.schema["columns"][target[1]].get("missing_tokens", [""])
        }

    def _evaluate(self, target, observed):
        started = time.monotonic()
        engine = self.engine_getter()
        assumed = self._assumed[-1] if self._assumed else None
        # A hypothetical U probe may substitute only its actual assumed input.
        overrides = (
            {assumed: str(observed[assumed])} if assumed is not None and assumed in observed else {}
        )
        cachekey = (target, assumed, tuple(sorted(overrides.items())), self.epoch)
        cache = self._sessions[-1] if self._sessions else None
        if cache is not None and cachekey in cache:
            return cache[cachekey]
        values = engine.values if engine is not None else self.original

        def available(cell):
            if cell in overrides:
                return True
            return (
                bool(engine.available(cell))
                if engine is not None
                else self._legal(cell, values[cell], None)
            )

        produced = []
        information_abstained = []
        reasons = {}
        input_state = []
        for route in self.by_target.get(target, ()):
            dependency_state = []
            for cell in route.inputs:
                task = engine.tasks.get(cell) if engine is not None else None
                dependency_state.append(
                    (
                        cell,
                        overrides.get(cell, values.get(cell)),
                        getattr(task, "state", "raw"),
                        getattr(task, "version", 0),
                        available(cell),
                    )
                )
            input_state.append((route.name, route.group, dependency_state))
            if route.group == "no_support" or not all(x[-1] for x in dependency_state):
                reasons[id(route)] = "inputs_unavailable"
                continue
            try:
                value = route.produce(
                    {cell: overrides.get(cell, values[cell]) for cell in route.inputs}
                )
            except (ValueError, KeyError, TypeError, ZeroDivisionError):
                value = None
            if value is None:
                reasons[id(route)] = "producer_abstention"
                continue
            value = str(value)
            if not self._legal(target, value, engine):
                reasons[id(route)] = "illegal_or_banned"
                continue
            verdict = self.projection_policy.check(target[1], self.original[target], value)
            if assumed is None:
                self.projection_policy.record(route, value, verdict, engine)
            if verdict["decision"] == "unknown":
                reasons[id(route)] = "projection_unknown:" + verdict["reason"]
                information_abstained.append((route, value))
                continue
            produced.append((route, value))
        # Exactly the v18 conflict meaning: distinct nonmissing values. Same
        # source may express disagreements, but never creates an extra group.
        alternatives = {v for _, v in produced if not self._missing(target, v)}
        admitted = []
        for route, value in produced:
            action = "keep" if value == self.original[target] else "change"
            reject = self.decisions.get((route.group, target[1], action), False)
            if action == "keep" and len(alternatives) < 2:
                reject = False
            if reject:
                reasons[id(route)] = "E_rejected_" + (
                    "contested_keep" if action == "keep" else "change"
                )
            else:
                admitted.append((route, value))
        independent = defaultdict(set)
        for route, value in admitted:
            if not route.inputs and self._missing(target, self.original[target]):
                independent[value].add(route.group)
        result = {}
        spec = self.schema["columns"][target[1]]
        required = spec.get("required") is True or spec.get("nullable") is False
        for route, value in admitted:
            if (
                self._missing(target, self.original[target])
                and not required
                and not route.provenance.get("rule_id")
                and len(independent[value]) < 2
            ):
                reasons[id(route)] = "optional_missing_without_corroboration"
            else:
                result[id(route)] = value
                reasons[id(route)] = "accepted"
        # Cache lifetime is one synchronous candidates() call. Raw producers are
        # re-evaluated outside it, so external scope/version guards cannot stale.
        if cache is not None:
            cache[cachekey] = result
        audit_produced = produced + information_abstained
        signature = {
            "epoch": self.epoch,
            "dependencies": input_state,
            "produced": [(r.name, r.group, v, reasons[id(r)]) for r, v in audit_produced],
        }
        if assumed is None:
            self._record(target, alternatives, audit_produced, result, reasons, signature, engine)
        self.seconds += time.monotonic() - started
        return result

    def _record(self, target, alternatives, produced, result, reasons, signature, engine):
        snapshot = {
            "alternatives": sorted(alternatives),
            "accepted": sorted({(r.group, v) for r, v in produced if id(r) in result}),
            "rejected": sorted(
                {(r.group, v, reasons[id(r)]) for r, v in produced if id(r) not in result}
            ),
            "signature": hashlib.sha256(
                json.dumps(signature, sort_keys=True, default=str).encode()
            ).hexdigest(),
        }
        old = self.previous.get(target)
        self.previous[target] = snapshot
        if old is None or old["signature"] == snapshot["signature"]:
            return
        olda = set(map(tuple, old["accepted"]))
        newa = set(map(tuple, snapshot["accepted"]))
        if olda == newa:
            return
        self.counts["eligibility_changed"] += 1
        old_optional = {
            (g, v)
            for g, v, reason in old["rejected"]
            if reason == "optional_missing_without_corroboration"
        }
        recovered = old_optional & newa
        if recovered:
            self.counts["new_corroboration_recovered_source_values"] += len(recovered)
        new_conflict = len(old["alternatives"]) < 2 <= len(snapshot["alternatives"])
        if new_conflict:
            self.counts["new_conflict_rechecked"] += 1
        event = {
            "event": "current_cohort_admission_changed",
            "task": key(target),
            "added_source_values": sorted(newa - olda),
            "withdrawn_source_values": sorted(olda - newa),
            "new_conflict": new_conflict,
            "new_corroboration_recovered": sorted(recovered),
            "input_signature": snapshot["signature"],
            "confirmed_wrong": False,
        }
        self.events.append(event)
        if self.out:
            self.out.mkdir(parents=True, exist_ok=True)
            with (self.out / "cohort_events.jsonl").open("a") as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        if engine is not None:
            engine.emit(event["event"], **{k: v for k, v in event.items() if k != "event"})

    def receipt(self):
        return {
            "raw_routes": len(self.raw_routes),
            "targets": len(self.by_target),
            "seconds": self.seconds,
            "events": dict(self.counts),
            "frozen_training_decisions": len(self.decisions),
            "training_statistics_changed": False,
            "thresholds_changed": False,
            "S_U_changed": False,
            "source_groups_changed": False,
            "references_read": False,
            "cache": "per-synchronous-candidate-call; raw version/scope guards reevaluated on every new call",
        }


def install(engine, cohort):
    """Cache only within one call; retain real hypothetical U route feasibility."""
    engine.admission_cohort = cohort
    cohort.invalidate()
    # A support-group audit iterates all paths for one target. Share one
    # synchronous evaluation, including calls made by existing reconcile().
    import support_review

    if not getattr(support_review, "current_cohort_group_hook_installed", False):
        original_groups = support_review.current_groups

        def current_groups(current_engine, cell):
            current = getattr(current_engine, "admission_cohort", None)
            if current is None:
                return original_groups(current_engine, cell)
            with current.session():
                return original_groups(current_engine, cell)

        support_review.current_groups = current_groups
        support_review.current_cohort_group_hook_installed = True
    if getattr(engine, "current_cohort_hooks_installed", False):
        return
    engine.current_cohort_hooks_installed = True
    original_candidates = engine.candidates
    original_viable = engine.route_viable

    def candidates(cell):
        current = engine.admission_cohort
        assumed = current._assumed[-1] if current._assumed else None
        with current.session(assumed):
            return original_candidates(cell)

    def route_viable(route, assumed=None):
        current = engine.admission_cohort
        with current.assumption(assumed):
            return original_viable(route, assumed)

    engine.candidates = candidates
    engine.route_viable = route_viable


def initial(routes, frame, schema, trace, labels, out, engine_getter, variant="E"):
    """Run exact frozen training once, then replace only stale admission wrappers."""
    from policy import apply

    start = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    trained, cost = apply(routes, frame, schema, trace, labels, out, variant)
    calibration = json.loads((out / "calibration.json").read_text()) if variant != "D" else []
    if variant == "D":
        save(out / "calibration.json", [])
    cohort = FrozenAdmissionCohort(
        unwrap_routes(trained), frame, schema, calibration, engine_getter, out
    )
    # Evaluate the initial raw snapshot for transparent availability diagnostics.
    for target in cohort.by_target:
        cohort._evaluate(target, {})
    overhead = time.monotonic() - start - cost["seconds"]
    cost["seconds"] += overhead
    cost.update(
        current_cohort_admission_seconds=overhead,
        policy="same frozen E decisions/current conflict and corroboration cohort",
    )
    save(out / "cohort_initial.json", cohort.receipt())
    return cohort.routes, cost, cohort


def refresh(raw_routes, frame, schema, calibration, out, engine_getter, previous=None):
    start = time.monotonic()
    cohort = FrozenAdmissionCohort(
        raw_routes, frame, schema, calibration, engine_getter, out, previous
    )
    engine = engine_getter()
    if engine is not None:
        install(engine, cohort)
    cost = {
        "seconds": time.monotonic() - start,
        "raw_routes": len(cohort.raw_routes),
        "policy": "same frozen E decisions/current cohort",
        "references_read": False,
    }
    return cohort.routes, cost, cohort
