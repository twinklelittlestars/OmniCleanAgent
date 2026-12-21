"""Reference-free route dependencies, S/U scheduling and automatic correction.

A route declares actual live input cells before it can produce a candidate.
Alternative routes are OR; inputs within a route are AND. Frozen donor evidence
is separate from live result reads. Learned statistical rules cannot confirm wrong.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import time

Cell = tuple[str, str]


def key(cell):
    return json.dumps(list(cell), ensure_ascii=False)


@dataclass
class Route:
    name: str
    target: Cell
    group: str
    inputs: tuple
    produce: object
    provenance: dict = field(default_factory=dict)


@dataclass
class HardConstraint:
    name: str
    target: Cell
    inputs: tuple
    predicate: object
    provenance: dict

    def __post_init__(self):
        if self.provenance.get("authority") != "public_schema":
            raise ValueError("Only explicit public schema may confirm a value wrong")


@dataclass
class Task:
    cell: Cell
    original: str
    state: str = "waiting"
    version: int = 0
    banned: set = field(default_factory=set)
    reads: dict = field(default_factory=dict)
    corrections: int = 0


class BaseEngine:
    def __init__(
        self,
        values,
        routes,
        constraints=(),
        validate=None,
        mode="agent",
        trial_budget=float("inf"),
        correction_budget=2,
        seconds=180,
        log=None,
        monitor=None,
    ):
        self.values = dict(values)
        self.routes = list(routes)
        self.constraints = list(constraints)
        self.validate = validate or (lambda cell, value: value != "")
        self.mode = mode
        self.trial_budget, self.correction_budget, self.seconds = (
            trial_budget,
            correction_budget,
            seconds,
        )
        self.tasks = {}
        self.by_target = defaultdict(list)
        for route in self.routes:
            if route.target in route.inputs:
                raise ValueError("Self-supporting route is prohibited")
            self.by_target[route.target].append(route)
            self.tasks.setdefault(route.target, Task(route.target, self.values[route.target]))
        self.events, self.evidence = [], []
        self.log = log
        self.monitor = monitor
        self.actions = 0
        self.started = time.monotonic()
        self.stop = None
        self.rank_cache = {}
        self.consumers = defaultdict(set)
        for route in self.routes:
            for source in route.inputs:
                self.consumers[source].add(route.target)
        for constraint in self.constraints:
            for source in constraint.inputs:
                self.consumers[source].add(constraint.target)

    def changed(self, cell):
        self.rank_cache.pop(cell, None)
        for consumer in self.consumers[cell]:
            self.rank_cache.pop(consumer, None)

    def emit(self, event, **data):
        record = {"sequence": len(self.events), "event": event, **data}
        self.events.append(record)
        if self.log:
            with open(self.log, "a") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    def candidates(self, cell):
        if cell in self.rank_cache:
            return self.rank_cache[cell]
        groups, evidence = defaultdict(set), defaultdict(list)
        for route in self.by_target[cell]:
            if not all(self.available(c) for c in route.inputs):
                continue
            # Capture precisely what the tool consumes, not entire columns.
            observed = {c: self.values[c] for c in route.inputs}
            try:
                value = route.produce(dict(observed))
            except (ValueError, TypeError, ZeroDivisionError) as exc:
                self.emit("route_error", task=key(cell), route=route.name, error=str(exc))
                continue
            if value is None:
                continue
            value = str(value)
            if value in self.tasks[cell].banned:
                continue
            ok, checks = self.check(cell, value)
            if not ok:
                continue
            refs = {
                key(c): {"value": v, "version": self.tasks[c].version if c in self.tasks else 0}
                for c, v in observed.items()
            }
            item = {
                "route": route.name,
                "source_group": route.group,
                "target": key(cell),
                "candidate": value,
                "reads": refs,
                "provenance": route.provenance,
            }
            groups[value].add(route.group)
            evidence[value].append(item)
        if getattr(self, "withdrawal_guard", False):
            self.live_votes[cell] = {v: frozenset(g) for v, g in groups.items()}
        counts = {v: len(g) for v, g in groups.items()}
        ordered = sorted(counts, key=lambda v: (-counts[v], v))
        if not ordered:
            self.rank_cache[cell] = (None, 0.0, [])
            return self.rank_cache[cell]
        first = counts[ordered[0]]
        second = counts[ordered[1]] if len(ordered) > 1 else 0
        self.rank_cache[cell] = (
            ordered[0],
            (first - second) / (first + second),
            evidence[ordered[0]],
        )
        return self.rank_cache[cell]

    def rollback(self, cell, checks):
        task = self.tasks[cell]
        if task.corrections >= self.correction_budget:
            self.stop = "correction_budget"
            return False
        old_version, bad = task.version, self.values[cell]
        self.pause_readers(cell, old_version)
        task.banned.add(bad)
        task.corrections += 1
        self.values[cell] = task.original
        task.version += 1
        task.state = "waiting"
        task.reads = {}
        self.changed(cell)
        self.emit(
            "automatic_wrong_rollback",
            task=key(cell),
            bad_value=bad,
            restored=task.original,
            invalid_version=old_version,
            checks=checks,
        )
        return True

    def artifacts(self):
        return {
            "stop_reason": self.stop,
            "actions": self.actions,
            "elapsed_seconds": time.monotonic() - self.started,
            "states": dict(Counter(t.state for t in self.tasks.values())),
            "tasks": {
                key(c): {
                    "state": t.state,
                    "version": t.version,
                    "value": self.values[c],
                    "banned": sorted(t.banned),
                    "reads": t.reads,
                    "routes": [
                        {
                            "name": r.name,
                            "group": r.group,
                            "required_inputs": [key(x) for x in r.inputs],
                            "unavailable": [key(x) for x in r.inputs if not self.available(x)],
                        }
                        for r in self.by_target[c]
                    ],
                }
                for c, t in self.tasks.items()
            },
            "evidence_support_graph": self.evidence,
            "result_dependency_graph": [
                {"source": s, "target": key(c), **read}
                for c, t in self.tasks.items()
                for s, read in t.reads.items()
            ],
            "events": self.events,
        }


import loc


class Engine(BaseEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.constraints_by_target = defaultdict(list)
        self.constraint_consumers = defaultdict(set)
        for c in self.constraints:
            self.constraints_by_target[c.target].append(c)
            for source in (*c.inputs, c.target):
                self.constraint_consumers[source].add(c.target)
        self.dirty = set(self.tasks)
        self.generations = Counter()
        self.utilities = Counter()
        self.unlockers = {}
        self.heap = []
        self.ordinal = {c: i for i, c in enumerate(self.tasks)}
        self.pending = set()
        self.readers = defaultdict(set)
        self.previous_reads = {}
        self.constant_available = {
            c: self.validate(c, v) for c, v in self.values.items() if c not in self.tasks
        }

    def available(self, cell, assumed=None):
        if cell == assumed:
            return True
        if cell in self.tasks:
            return self.tasks[cell].state == "committed"
        return self.constant_available.get(cell, False)

    def changed(self, cell):
        super().changed(cell)
        if hasattr(self, "dirty"):
            self.dirty.add(cell)
            self.dirty.update(self.consumers[cell])
            if self.monitor and hasattr(self.monitor, "update"):
                self.monitor.update(cell, self.values[cell])

    def check(self, cell, value):
        from collections import ChainMap

        if not self.validate(cell, value):
            return False, [{"check": "public_schema", "passed": False}]
        checks = []
        constraints = self.constraints_by_target.get(cell, ())
        if not constraints:
            return True, checks
        trial = ChainMap({cell: value}, self.values)
        for constraint in constraints:
            if not all(self.available(c) for c in constraint.inputs):
                checks.append(
                    {"check": constraint.name, "passed": None, "reason": "inputs_unavailable"}
                )
                continue
            ok = bool(constraint.predicate(trial))
            checks.append(
                {"check": constraint.name, "passed": ok, "authority": constraint.provenance}
            )
            if not ok:
                return False, checks
        return True, checks

    def emit(self, event, **data):
        super().emit(event, **data)
        if event in {"commit", "review_pass"}:
            cell = tuple(json.loads(data["task"]))
            sources = [tuple(json.loads(s)) for s in self.tasks[cell].reads]
            loc.update(self, cell, sources)
            self.pending.discard(cell)
        elif event == "pause_actual_reader":
            self.pending.add(tuple(json.loads(data["task"])))
        elif event == "automatic_wrong_rollback":
            self.pending.discard(tuple(json.loads(data["task"])))

    def pause_readers(self, source, version):
        frontier = [(source, version)]
        visited = set()
        while frontier:
            parent, old_version = frontier.pop()
            for cell in loc.locate(self, parent, True):
                task = self.tasks[cell]
                if (
                    cell == parent
                    or cell in visited
                    or task.state not in {"committed", "pending_review"}
                ):
                    continue
                read = task.reads.get(key(parent))
                if read is None or read["version"] != old_version:
                    continue
                visited.add(cell)
                task.state = "pending_review"
                self.changed(cell)
                self.emit(
                    "pause_actual_reader",
                    task=key(cell),
                    source=key(parent),
                    source_version=old_version,
                    retained_value=self.values[cell],
                )
                frontier.append((cell, task.version))

    def review(self):
        progress = False
        for cell in sorted(self.pending, key=self.ordinal.get):
            task = self.tasks[cell]
            if task.state != "pending_review" or not self.ready(cell):
                continue
            ok, checks = self.check(cell, self.values[cell])
            if self.monitor:
                self.monitor.trial(self.values, cell, self.values[cell], False)
            if not ok:
                progress |= self.rollback(cell, checks)
                continue
            value, S, evidence = self.candidates(cell)
            if S <= 0 or value != self.values[cell]:
                continue
            self.pause_readers(cell, task.version)
            task.version += 1
            task.reads = {k: v for e in evidence for k, v in e["reads"].items()}
            task.state = "committed"
            self.changed(cell)
            self.emit(
                "review_pass",
                task=key(cell),
                retained_value=value,
                version=task.version,
                checks=checks,
            )
            progress = True
        return progress

    def audit(self, changed):

        for cell in loc.locate(self, changed, False):
            task = self.tasks.get(cell)
            if task is None or task.state != "committed":
                continue
            ok, checks = self.check(cell, self.values[cell])
            self.emit("postcommit_recheck", task=key(cell), trigger=key(changed), checks=checks)
            if not ok:
                self.rollback(cell, checks)

    def run(self):
        import heapq

        while self.stop is None:
            if time.monotonic() - self.started >= self.seconds:
                self.stop = "wall_budget"
                break
            if self.actions >= self.trial_budget:
                self.stop = "trial_budget"
                break
            self.review()
            self.refresh_heap()
            while self.heap:
                _, generation, cell, value, S, U, evidence = heapq.heappop(self.heap)
                if generation == self.generations[cell] and self.tasks[cell].state == "waiting":
                    break
            else:
                self.stop = "fixed_point"
                break
            ok, checks = self.check(cell, value)
            if self.monitor:
                self.monitor.trial(self.values, cell, value, False)
            self.actions += 1
            self.emit("trial", task=key(cell), candidate=value, S=S, U=U, passed=ok, checks=checks)
            task = self.tasks[cell]
            if not ok:
                task.banned.add(value)
                self.changed(cell)
                continue
            self.pause_readers(cell, task.version)
            old = self.values[cell]
            self.values[cell] = value
            task.version += 1
            task.state = "committed"
            self.changed(cell)
            task.reads = {k: v for e in evidence for k, v in e["reads"].items()}
            self.evidence.extend(evidence)
            self.emit(
                "commit",
                task=key(cell),
                old=old,
                value=value,
                version=task.version,
                reads=task.reads,
            )
            self.audit(cell)
        return self.artifacts()
