"""Remember only actually deferred ties. Never change votes, S, U or the task value."""
from relclean.validity import _missing
from autonomous import key

import re
from functools import lru_cache


@lru_cache(maxsize=16384)
def is_clock(value):
    # Strict whole-value parsing only. Do not strip date, status or other text.
    return bool(
        re.fullmatch(
            r"(?:(?:0?[1-9]|1[0-2]):[0-5][0-9](?::[0-5][0-9])?\s*[ap]\.?m\.?|(?:[01]?[0-9]|2[0-3]):[0-5][0-9](?::[0-5][0-9])?)",
            value.strip(),
            re.I,
        )
    )


def defer(engine, cell, value, S, record=False):
    if not getattr(engine, "withdrawal_guard", False):
        return False
    t = engine.tasks[cell]
    old = engine.values[cell]
    if value is None or t.state != "waiting" or t.version != 0:
        return False
    if _missing(old, engine.monitor.schema["columns"][cell[1]]):
        return False
    if S == 0 and record:
        engine.deferred[cell] = (old, engine.live_votes.get(cell, {}))
        return False
    if S <= 0 or value == old or cell not in engine.deferred:
        return False
    prior, then = engine.deferred[cell]
    now = engine.live_votes.get(cell, {})
    if prior != old or value not in then or not now.get(value):
        return False
    if not now[value] <= then[value] or len(then[value]) != max(map(len, then.values())):
        return False
    rivals = [k for k in then if k != value and len(then[k]) == len(then[value])]
    if not rivals or not all(len(now.get(k, ())) < len(then[k]) for k in rivals):
        return False
    if not is_clock(old) or is_clock(value):
        return False
    if not engine.check(cell, old)[0]:
        return False
    if record:
        engine.emit(
            "withdrawal_only_deferred",
            task=key(cell),
            old=old,
            candidate=value,
            S=S,
            remaining_groups=sorted(now[value]),
            previous_groups=sorted(then[value]),
            rivals=rivals,
        )
    return True
