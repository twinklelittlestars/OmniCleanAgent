"""Missing time pairs only. Static donors, one required versioned input."""
from collections import defaultdict
import re, hashlib, json
from autonomous import Route

TIME = re.compile(r"(?<!\d)(?:[01]?\d|2[0-3]):[0-5]\d(?!\d)")
NAME = "conditional_clock_lookup"
GROUP = "dirty_neighbor_context"


def profile(rows, schema):
    cols = schema["columns"]
    sources = [
        c
        for c, s in cols.items()
        if s.get("role") == "source" or c.casefold() in ("source", "src", "source_id")
    ]
    clocks = [
        c
        for c, s in cols.items()
        if s.get("impute")
        and s.get("use_as_predictor")
        and not s.get("derived_from")
        and not s.get("source_columns")
        and sum(bool(TIME.search(r[c])) for r in rows.values()) > len(rows) * 0.1
    ]
    return sources, clocks


def derive(rows, schema, soft, tasks, raw, snapshot):
    sources, clocks = profile(rows, schema)
    if len(sources) != 1 or len(clocks) < 2:
        return []
    source = sources[0]
    spec = schema["columns"]

    def missing(c, v):
        return v.strip().lower() in spec[c].get("missing_tokens", [""])

    votes = defaultdict(lambda: defaultdict(set))
    for r in raw:
        i, c = r.target
        if c not in clocks or r.inputs or r.group == "no_support" or not missing(c, rows[i][c]):
            continue
        val = r.produce({})
        if val and TIME.search(str(val)):
            votes[i, c][str(val)].add(r.group)

    def strength(k):
        return max(map(len, votes[k].values()), default=0)

    routes = []
    for i, row in rows.items():
        if missing(source, row[source]):
            continue
        blank = [c for c in clocks if (i, c) in tasks and missing(c, row[c])]
        anchors = [x for x in blank if strength((i, x)) >= 2]
        for y in blank:
            if y in anchors:
                continue
            choices = []
            for x in anchors:
                scope = soft["contexts"].get(y)
                if (
                    not scope
                    or scope != soft["contexts"].get(x)
                    or any(z in (source, x, y) for z in scope)
                ):
                    continue
                donors = set(soft["donors"].get(y, {}).get(i, ())) & set(
                    soft["donors"].get(x, {}).get(i, ())
                )
                for value, groups in sorted(votes[i, x].items()):
                    if len(groups) < 2:
                        continue
                    ids = [
                        j
                        for j in sorted(donors)
                        if j != i
                        and rows[j][source] != row[source]
                        and not missing(source, rows[j][source])
                        and rows[j][x] == value
                        and not missing(y, rows[j][y])
                    ]
                    distinct = {rows[j][source] for j in ids}
                    answers = {rows[j][y] for j in ids}
                    if len(distinct) < 3 or len(answers) != 1:
                        continue
                    answer = next(iter(answers))
                    if not TIME.search(answer):
                        continue
                    if any(GROUP in g and v != answer for v, g in votes[i, y].items()):
                        continue
                    choices.append((len(distinct), len(groups), x, value, answer, ids))
            if not choices or len({t[4] for t in choices}) != 1:
                continue
            n, _, x, val, answer, ids = max(choices)
            q = (i, x)
            # The query abstains if the committed version publishes another value.
            def lookup(observed, k=q, index={val: answer}):
                return index.get(observed[k])

            proof = dict(
                kind="conditional_clock_consensus",
                source_column=source,
                context=soft["contexts"][y],
                input=x,
                match=val,
                target=y,
                result=answer,
                donor_rows=ids,
                distinct_sources=n,
                snapshot_sha256=snapshot,
                authority="soft local lookup only",
                event_identity_confirmed=False,
            )
            proof["rule_id"] = (
                "local-clock-"
                + hashlib.sha256(json.dumps(proof, sort_keys=True).encode()).hexdigest()
            )
            routes.append(Route(NAME, (i, y), GROUP, (q,), lookup, proof))
    return routes


def build(f, s, root, name, raw, tasks, prep, out):
    rows = {str(r["__rid__"]): r for r in f.to_dict("records")}
    sources, clocks = profile(rows, s)
    if len(sources) != 1 or len(clocks) < 2:
        return []
    soft = json.loads((root / "data/v16" / name / "detection.json").read_text()).get(
        "soft_context", {}
    )
    if not soft.get("contexts") or not soft.get("donors"):
        return []
    routes = derive(rows, s, soft, tasks, raw, prep["input_sha256"])
    (out / "live_rules.json").write_text(
        json.dumps([dict(target=r.target, proof=r.provenance) for r in routes], indent=2)
    )
    return routes
