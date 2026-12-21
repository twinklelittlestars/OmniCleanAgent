"""Withdrawn tool support is a review trigger, never a wrong-value oracle."""
from autonomous import key


def current_groups(engine, cell):
    value = engine.values[cell]
    groups = set()
    for r in engine.by_target[cell]:
        if not all(engine.available(c) for c in r.inputs):
            continue
        try:
            v = r.produce({c: engine.values[c] for c in r.inputs})
        except (ValueError, TypeError, KeyError, ZeroDivisionError):
            continue
        if v is not None and str(v) == value and engine.check(cell, str(v))[0]:
            groups.add(r.group)
    return groups


def capture(engine):
    return {
        c: set(getattr(t, "support_groups", set()))
        or {
            e["source_group"]
            for e in engine.evidence
            if e["target"] == key(c) and e["candidate"] == engine.values[c]
        }
        for c, t in engine.tasks.items()
        if t.state == "committed"
    }


def reconcile(engine, before):
    if not getattr(engine, "support_review_enabled", True):
        return
    changed = []
    # Determine all direct review targets before pausing any reader.
    for c, old in before.items():
        if engine.tasks[c].state != "committed":
            continue
        now = current_groups(engine, c)
        v, S, _ = engine.candidates(c)
        withdrawn = old - now
        if withdrawn:
            engine.emit(
                "support_refresh_checked",
                task=key(c),
                retained_value=engine.values[c],
                withdrawn_groups=sorted(withdrawn),
                remaining_groups=sorted(now),
                candidate=v,
                S=S,
                requires_pause=v != engine.values[c] or S <= 0,
                confirmed_wrong=False,
            )
        if withdrawn and (v != engine.values[c] or S <= 0):
            changed.append((c, old, now, withdrawn, v, S))
    for c, old, now, withdrawn, v, S in changed:
        task = engine.tasks[c]
        task.state = "pending_review"
        engine.pending.add(c)
        engine.changed(c)
        engine.emit(
            "support_withdrawal_review",
            task=key(c),
            retained_value=engine.values[c],
            withdrawn_groups=sorted(withdrawn),
            remaining_groups=sorted(now),
            candidate=v,
            S=S,
            reason="previous_support_withdrawn_without_current_unique_support",
            confirmed_wrong=False,
        )
        engine.pause_readers(c, task.version)
    # Existing review performs hard checks, retains the value on uncertainty,
    # and rolls back only on a failing independently authoritative constraint.
