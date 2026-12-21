"""Add symmetric conflict eligibility to the frozen current-cohort interface."""
from pathlib import Path
import time
import cohort as frozen
from paired_admission import Policy, build, fp, save

Base = frozen.FrozenAdmissionCohort


class PairedCohort(Base):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        previous = kwargs.get("previous", args[6] if len(args) > 6 else None)
        prior = getattr(previous, "paired_policy", None)
        self.paired_policy = Policy(prior.model, self.out, prior) if prior else None

    def _evaluate(self, target, observed):
        base = super()._evaluate(target, observed)
        if self.paired_policy is None:
            return base
        cache = self._sessions[-1] if self._sessions else None
        key = ("v30_pair", id(base), self.epoch)
        if cache is not None and key in cache:
            return cache[key]
        result = self.paired_policy.filter(self, target, base)
        if cache is not None:
            cache[key] = result
        return result

    def receipt(self):
        result = super().receipt()
        result["paired_admission"] = self.paired_policy.receipt() if self.paired_policy else None
        return result


frozen.FrozenAdmissionCohort = PairedCohort
install = frozen.install
unwrap_routes = frozen.unwrap_routes
refresh = frozen.refresh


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
    routes, cost, cohort = frozen.initial(
        routes, frame, schema, trace, labels, out, engine_getter, variant
    )
    model = build(cohort, labels, dataset, native, out, root=root)
    # Costs are measured per run; decision content must match the shared model.
    shared = Path(out).parent / "paired_shared.json"
    identity = {k: v for k, v in model.items() if k != "seconds"}
    if shared.exists():
        import json

        existing = json.loads(shared.read_text())
        assert fp(existing) == fp(
            identity
        ), "Paired source-training input/decision mismatch between same-pool comparators"
    else:
        save(shared, identity)
    save(
        Path(out) / "paired_shared_receipt.json",
        {
            "path": str(shared),
            "semantic_sha256": fp(identity),
            "same20": True,
            "independent_validation": False,
        },
    )
    cohort.paired_policy = Policy(model, out)
    cohort.invalidate()
    cost["seconds"] += model["seconds"]
    cost["paired_training_seconds"] = model["seconds"]
    cost["paired_enabled_rules"] = model["enabled_rules"]
    save(Path(out) / "policy_cost.json", cost)
    return cohort.routes, cost, cohort
