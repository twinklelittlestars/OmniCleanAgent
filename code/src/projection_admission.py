"""Symmetric, version-aware numeric-prefix proposal admission before voting.

Frozen current-cohort logic is extended at the schema-valid producer boundary.
The protected engine, source groups, E/S/U and correction callbacks are unchanged.
"""
import hashlib
import inspect
import json
from pathlib import Path
import textwrap
import time
from collections import Counter
import source_admission as prior
from projection_policy import fit_templates, decide, POLICY_VERSION


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()


class ProjectionPolicy:
    def __init__(self, model, out, previous=None):
        self.model = model
        self.out = Path(out) if out else None
        self.cache = previous.cache if previous else {}
        self.seen = previous.seen if previous else set()
        self.counts = previous.counts if previous else Counter()
        self.seconds = previous.seconds if previous else 0.0

    def check(self, column, old, new):
        key = (column, old, new)
        if key not in self.cache:
            begin = time.monotonic()
            self.cache[key] = decide(self.model, column, old, new)
            self.seconds += time.monotonic() - begin
        return self.cache[key]

    def record(self, route, value, verdict, engine):
        if verdict["admission_detail"] == "pass_through":
            return
        versions = (
            [
                (cell, getattr(engine.tasks.get(cell), "version", 0), engine.values.get(cell))
                for cell in route.inputs
            ]
            if engine is not None
            else []
        )
        identity = (
            route.target,
            route.name,
            route.group,
            value,
            digest(versions),
            verdict["admission_detail"],
        )
        if identity in self.seen:
            return
        self.seen.add(identity)
        self.counts[verdict["admission_detail"]] += 1
        self.counts[verdict["admission_detail"] + ":" + route.group] += 1
        event = {
            "event": "projection_admission",
            "target": route.target,
            "source_group": route.group,
            "route": route.name,
            "new_value": value,
            "inputs_and_versions": versions,
            "verdict": verdict,
            "confirmed_wrong": False,
            "added_votes": 0,
        }
        if self.out:
            self.out.mkdir(parents=True, exist_ok=True)
            with (self.out / "projection_events.jsonl").open("a") as f:
                f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")

    def receipt(self):
        return {
            "policy_version": POLICY_VERSION,
            "semantic_sha256": digest(self.model),
            "counts": dict(self.counts),
            "cached_distinct_decisions": len(self.cache),
            "decision_seconds": self.seconds,
            "S_U_changed": False,
            "source_groups_changed": False,
            "source_votes_added": 0,
            "confirmed_wrong": False,
            "test_reference_read": False,
            "public_rows": self.model["public_row_count"],
            "independent_validation": False,
            "applied_before_conflict_and_corroboration": True,
        }


_current_model = None


class InformationCohort(prior.PairedCohort):
    def __init__(self, *args, **kwargs):
        previous = kwargs.get("previous", args[6] if len(args) > 6 else None)
        policy = getattr(previous, "projection_policy", None)
        out = kwargs.get("out", args[5] if len(args) > 5 else None)
        model = policy.model if policy else _current_model
        if model is None:
            raise RuntimeError("Original dirty/public-label projection model must be fitted first")
        self.projection_policy = ProjectionPolicy(model, out, policy)
        super().__init__(*args, **kwargs)

    def receipt(self):
        result = super().receipt()
        result["projection_admission"] = self.projection_policy.receipt()
        return result


prior.frozen.FrozenAdmissionCohort = InformationCohort
install = prior.install
unwrap_routes = prior.unwrap_routes
refresh = prior.refresh


def initial(
    routes,
    frame,
    schema,
    trace,
    labels,
    out,
    engine_getter,
    variant="E",
    dataset=None,
    native=None,
    root=None,
):
    global _current_model
    started = time.monotonic()
    _current_model = fit_templates(frame, schema, labels)
    model_seconds = time.monotonic() - started
    out = Path(out)
    save(out / "projection_model.json", _current_model)
    shared = out.parent / "projection_shared.json"
    if shared.exists():
        assert digest(json.loads(shared.read_text())) == digest(
            _current_model
        ), "Unequal public model between same-pool comparators"
    else:
        save(shared, _current_model)
    save(
        out / "projection_shared_receipt.json",
        {
            "semantic_sha256": digest(_current_model),
            "path": str(shared),
            "public_rows": len(labels),
            "independent_validation": False,
        },
    )

    wrapped, cost, cohort = prior.initial(
        routes, frame, schema, trace, labels, out, engine_getter, variant, dataset, native, root
    )
    cost["seconds"] += model_seconds
    cost["projection_model_seconds"] = model_seconds
    cost["projection_policy"] = POLICY_VERSION
    save(out / "policy_cost.json", cost)
    return wrapped, cost, cohort
