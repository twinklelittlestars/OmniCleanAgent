"""Close terminal review propagation through the unchanged engine.run().

This adapter does not choose values, rebuild tools, add dependencies, or change
S/U. It re-enters the same frozen engine only after a queue fixed point with
pending review/propagation. Every actual review/check/version publication is
performed by that engine. Persistent unresolved ties are a valid fixed point.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time


def _token(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _state(engine):
    """A terminal-only signature; never evaluates candidates or their tools."""
    controller = getattr(engine, "event_rule_controller", None)
    cohort = getattr(engine, "admission_cohort", None)
    rows = [
        (
            cell,
            task.state,
            task.version,
            task.corrections,
            engine.values[cell],
            sorted(task.banned),
            task.reads,
        )
        for cell, task in sorted(engine.tasks.items())
    ]
    propagation = (
        {
            name: sorted(getattr(controller, name, ()), key=repr)
            for name in ("pending", "pending_groups", "pending_pairs")
        }
        if controller is not None
        else {}
    )
    payload = {
        "tasks": rows,
        "pending": sorted(engine.pending),
        "propagation": propagation,
        "rule_epoch": getattr(controller, "epoch", None),
        "cohort_epoch": getattr(cohort, "epoch", None),
    }
    return {
        "sha256": hashlib.sha256(_token(payload).encode()).hexdigest(),
        "pending_review": sum(t.state == "pending_review" for t in engine.tasks.values()),
        "propagation_queued": sum(map(len, propagation.values())),
        "rule_epoch": payload["rule_epoch"],
        "cohort_epoch": payload["cohort_epoch"],
        "actions": engine.actions,
    }


def install(engine, out, max_terminal_passes=64):
    """Return an in-memory receipt; install after the frozen event-rule hook.

    The same adapter and limit must be used by Agent and Static. No partial
    result is called a fixed point if the new finite closure budget expires.
    Existing wall/action/correction budgets and stop conditions take priority.
    """
    if hasattr(engine, "_v30_terminal_closure"):
        return engine._v30_terminal_closure
    if not isinstance(max_terminal_passes, int) or max_terminal_passes < 1:
        raise ValueError("max_terminal_passes must be a positive integer")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "terminal_closure.jsonl"
    original_run = engine.run
    receipt = {
        "adapter": "v30-terminal-review-closure",
        "max_terminal_passes": max_terminal_passes,
        "calls": 0,
        "extra_passes": 0,
        "seconds": 0.0,
        "outcomes": Counter(),
        "reference_read": False,
        "source_strategy_changed": False,
        "S_U_changed": False,
        "pending_cleared": False,
        "checks_skipped": False,
    }

    def save(record):
        with log.open("a") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        (out / "terminal_closure_summary.json").write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
        )

    def run():
        receipt["calls"] += 1
        result = original_run()
        if engine.stop != "fixed_point":
            return result
        start = time.monotonic()
        before = _state(engine)
        if not before["pending_review"] and not before["propagation_queued"]:
            receipt["seconds"] += time.monotonic() - start
            receipt["outcomes"]["no_pending_work"] += 1
            save({"call": receipt["calls"], "outcome": "no_pending_work", "state": before})
            return result
        for iteration in range(1, max_terminal_passes + 1):
            first_event = len(engine.events)
            engine.stop = None
            result = original_run()
            after = _state(engine)
            receipt["extra_passes"] += 1
            new_events = Counter(e["event"] for e in engine.events[first_event:])
            stable = before["sha256"] == after["sha256"]
            record = {
                "call": receipt["calls"],
                "terminal_pass": iteration,
                "before": before,
                "after": after,
                "semantic_state_unchanged": stable,
                "core_events": dict(new_events),
                "stop": engine.stop,
                "reference_read": False,
            }
            if engine.stop != "fixed_point":
                outcome = "existing_budget_or_stop"
            elif stable:
                outcome = "review_and_evidence_fixed_point"
            elif not after["pending_review"] and not after["propagation_queued"]:
                outcome = "pending_work_resolved"
            elif iteration == max_terminal_passes:
                engine.stop = "terminal_review_budget_exhausted"
                result = engine.artifacts()
                outcome = engine.stop
            else:
                outcome = "continue_actual_review_propagation"
            record["outcome"] = outcome
            receipt["outcomes"][outcome] += 1
            receipt["seconds"] += time.monotonic() - start
            save(record)
            if outcome != "continue_actual_review_propagation":
                return result
            before = after
            start = time.monotonic()
        raise AssertionError("bounded terminal closure did not terminate")

    engine.run = run
    engine._v30_terminal_closure = receipt
    return receipt
