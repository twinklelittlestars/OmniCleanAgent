"""Productive path readiness; original S/U, trust and feedback semantics."""
import os, withdrawal
import heapq, json, time
from collections import Counter
from autonomous import Engine, key


class PoolEngine(Engine):
    def __init__(self, *args, use_u=True, checkpoint=None, **kwargs):
        self.withdrawal_guard = True
        self.live_votes = {}
        self.deferred = {}
        self.use_u = use_u
        self.checkpoint = checkpoint
        self.blocked_before = set()
        super().__init__(*args, **kwargs)

    def route_viable(self, r, assumed=None):
        if not all(self.available(c, assumed) for c in r.inputs):
            return False
        vals = {c: self.values[c] for c in r.inputs}
        if assumed in r.inputs:
            if r.provenance.get("immutable_training_snapshot") or assumed in r.provenance.get(
                "_snapshot_cells", ()
            ):
                return False
            v, S, _ = self.candidates(assumed)
            if v is None or ((S <= 0 or withdrawal.defer(self, assumed, v, S))):
                return False
            vals[assumed] = v
        try:
            v = r.produce(vals)
        except (ValueError, TypeError, ZeroDivisionError, KeyError):
            return False
        if v is None or str(v) in self.tasks[r.target].banned:
            return False
        return self.check(r.target, str(v))[0]

    def ready(self, cell, assumed=None):
        if assumed is None:
            return self.candidates(cell)[0] is not None
        return any(self.route_viable(r, assumed) for r in self.by_target[cell])

    def refresh_heap(self):
        affected = {c for c in self.dirty if c in self.tasks}
        self.dirty.clear()
        # A newly supported predecessor changes whether its consumers can really unlock.
        affected |= {t for c in list(affected) for t in self.consumers[c] if t in self.tasks}
        priorities = set(affected)
        for cell in sorted(affected, key=self.ordinal.get):
            old = self.unlockers.get(cell, set())
            new = set()
            if self.tasks[cell].state == "waiting" and not self.ready(cell):
                for r in self.by_target[cell]:
                    missing = {c for c in r.inputs if not self.available(c)}
                    if len(missing) == 1:
                        c = next(iter(missing))
                        if c in self.tasks and c != cell and self.route_viable(r, c):
                            new.add(c)
            for c in old - new:
                self.utilities[c] -= 1
                priorities.add(c)
            for c in new - old:
                self.utilities[c] += 1
                priorities.add(c)
            self.unlockers[cell] = new
        for cell in sorted(priorities, key=self.ordinal.get):
            self.generations[cell] += 1
            if self.tasks[cell].state != "waiting" or not self.ready(cell):
                continue
            value, S, evidence = self.candidates(cell)
            if withdrawal.defer(self, cell, value, S, True) or S <= 0:
                continue
            U = self.utilities[cell]
            order = (-U, -S, key(cell))
            heapq.heappush(self.heap, (order, self.generations[cell], cell, value, S, U, evidence))

    def emit(self, event, **data):
        if event == "trial":
            c = tuple(json.loads(data["task"]))
            self.blocked_before = {
                t
                for t in self.consumers[c]
                if t in self.tasks and self.tasks[t].state == "waiting" and not self.ready(t)
            }
        if event == "commit":
            c = tuple(json.loads(data["task"]))
            groups = set()
            for e in reversed(self.evidence):
                if e["target"] != data["task"] or e["candidate"] != data["value"]:
                    break
                groups.add(e["source_group"])
            self.tasks[c].support_groups = groups
        if event == "review_pass":
            c = tuple(json.loads(data["task"]))
            v, S, evidence = self.candidates(c)
            self.tasks[c].support_groups = {e["source_group"] for e in evidence}
            self.evidence.extend(
                [{**e, "revalidated_result_version": self.tasks[c].version} for e in evidence]
            )
        super().emit(event, **data)
        if event == "commit":
            for t in sorted(self.blocked_before):
                if self.tasks[t].state == "waiting" and self.ready(t):
                    super().emit(
                        "actual_productive_unlock",
                        task=key(t),
                        source=data["task"],
                        source_version=data["version"],
                        candidate=self.candidates(t)[0],
                    )
            self.blocked_before = set()
            if self.checkpoint and self.actions in {100, 500, 1000, 2000, 5000}:
                self.checkpoint(self)
