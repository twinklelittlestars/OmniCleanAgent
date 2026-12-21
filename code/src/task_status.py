from collections import Counter


def categories(engine):
    result = Counter()
    for cell, t in engine.tasks.items():
        if t.state == "committed":
            result["changed" if engine.values[cell] != t.original else "retained_confirmation"] += 1
        elif t.state == "pending_review":
            result["pending_review"] += 1
        elif not engine.ready(cell):
            result["dependency_wait"] += 1
        else:
            value, S, _ = engine.candidates(cell)
            result[
                "no_candidate" if value is None else "tie" if S == 0 else "ready_not_executed"
            ] += 1
    return {
        k: result[k]
        for k in [
            "changed",
            "retained_confirmation",
            "ready_not_executed",
            "no_candidate",
            "dependency_wait",
            "tie",
            "pending_review",
        ]
    }
