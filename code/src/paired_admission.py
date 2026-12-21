"""Symmetric same20 conflict applicability. Original source votes, S/U unchanged."""
from __future__ import annotations
import hashlib, importlib.util, json, math, time
from collections import defaultdict, Counter
from pathlib import Path

ROOT = __import__("store").ROOT
import paired as utils

MIN_ENTITIES = 6
SEED = "20261212-v30-shared20-pair"
_UNARY = {}


def fp(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


def save(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, default=str) + "\n")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def context(route, value, old, model):
    p = route.provenance
    if (
        route.inputs
        or p.get("snapshot_result_versions")
        or p.get("actual_refresh")
        or p.get("input_snapshot") != model["snapshot"]
    ):
        return None
    if route.group not in model["sources"]:
        return None
    source = model["sources"][route.group]
    if p.get("v30_calibration_source") != source["identity"]:
        return None
    unary_id = "opaque"
    return {
        "group": route.group,
        "route": route.name,
        "action": "keep" if str(value) == str(old) else "change",
        "shape": [utils.lexical(old), utils.lexical(value)],
        "source": source["identity"],
        "program": source.get("program", "opaque"),
        "unary": unary_id,
        "snapshot": model["snapshot"],
    }


def pair_key(column, a, b):
    return fp([column, a, b])


def fit_rules(pairs):
    grouped = defaultdict(list)
    for r in pairs:
        grouped[r["key"], r["entity"]].append(r)
    selected = [min(rs, key=lambda r: fp([SEED, r["rid"], r["column"]])) for rs in grouped.values()]
    by = defaultdict(list)
    for r in selected:
        by[r["key"]].append(r)
    rules = []
    for k, rs in sorted(by.items()):
        l = sum(x["left_correct"] and not x["right_correct"] for x in rs)
        r = sum(x["right_correct"] and not x["left_correct"] for x in rs)
        n = l + r
        lo, hi = utils.bounds(l, n)
        winner = (
            "left"
            if n >= MIN_ENTITIES and r == 0 and lo > 0.5
            else "right"
            if n >= MIN_ENTITIES and l == 0 and hi < 0.5
            else None
        )
        stable = bool(winner)
        for held in rs:
            if not stable:
                break
            tr = [x for x in rs if x["entity"] != held["entity"]]
            a = sum(x["left_correct"] and not x["right_correct"] for x in tr)
            b = sum(x["right_correct"] and not x["left_correct"] for x in tr)
            low, high = utils.bounds(a, a + b)
            trainwin = (
                "left"
                if a + b >= 5 and b == 0 and low > 0.5
                else "right"
                if a + b >= 5 and a == 0 and high < 0.5
                else None
            )
            loser = "right" if winner == "left" else "left"
            stable &= trainwin == winner and not held[loser + "_correct"]
        first = rs[0]
        rules.append(
            {
                "key": k,
                "column": first["column"],
                "left": first["left"],
                "right": first["right"],
                "entities": len(rs),
                "left_only_correct": l,
                "right_only_correct": r,
                "neither_correct": len(rs) - n,
                "wilson_lower": lo,
                "wilson_upper": hi,
                "winner": winner,
                "loo_stable": bool(stable),
                "enabled": bool(winner and stable),
                "note": "same20 source-selection training; not independent author validation",
            }
        )
    return rules


def build(cohort, labels, dataset, native, out, root=ROOT):
    start = time.monotonic()
    root = Path(root)
    out = Path(out)
    truth = labels.set_index("__rid__")
    assert len(truth) <= 20 and truth.index.is_unique
    assert not (
        {r.group for r in cohort.raw_routes} & {"author:TabClean", "author:ZeroDC"}
    ), "Excluded complete-cleaner source restored"
    from tools_adapter import sha as frame_sha

    snapshot = frame_sha(cohort.frame)
    splitpath = root / "data/v16" / dataset / "split.json"
    split = json.loads(splitpath.read_text())
    entitycol = split["group_column"]
    assert not set(map(str, truth.index)) & set(map(str, split["test_rids"]))
    sources = {}
    for group in sorted({r.group for r in cohort.raw_routes}):
        if group in {rec["source_group"] for rec in native.values()}:
            record = next(rec for rec in native.values() if rec["source_group"] == group)
            if record and record["input_sha256"] == snapshot:
                sources[group] = {
                    "identity": fp(
                        {
                            k: record[k]
                            for k in [
                                "tool",
                                "source_group",
                                "input_sha256",
                                "proposals",
                                "read_scope",
                                "author_commit",
                                "shared_rules_sha256",
                                "schema_sha256",
                                "source_receipt",
                                "model_sha256",
                                "schema_sha256",
                            ]
                            if k in record
                        }
                    ),
                    "scope": "exact_immutable_component_snapshot",
                }
        elif group != "no_support":
            sources[group] = {
                "identity": fp(
                    [
                        group,
                        sha(__import__("store").SRC / "integrated_pool.py"),
                        sha(__import__("store").SRC / "event_rules.py"),
                    ]
                ),
                "scope": "exact_immutable_local_snapshot",
            }
    program_audit = []
    unary = {}
    reads = {str(splitpath): sha(splitpath)}
    model = {
        "snapshot": snapshot,
        "sources": sources,
        "unary": unary,
        "rules": [],
        "public_rows": len(truth),
        "extra_rows": 0,
        "new_llm_calls": 0,
        "new_training_calls": 0,
        "test_reference_read": False,
        "thresholds": {
            "min_entities": MIN_ENTITIES,
            "opposite_correct": 0,
            "wilson_z": 1.96,
            "loo_min": 5,
        },
        "protected_core_unchanged": True,
    }
    for route in cohort.raw_routes:
        if (
            route.group in sources
            and route.provenance.get("input_snapshot") == snapshot
            and not route.inputs
            and not route.provenance.get("snapshot_result_versions")
            and not route.provenance.get("actual_refresh")
        ):
            route.provenance["v30_calibration_source"] = sources[route.group]["identity"]
    observations = []
    for target, raws in sorted(cohort.by_target.items()):
        rid, c = target
        if (
            rid not in truth.index
            or c not in truth.columns
            or not cohort.schema["columns"][c].get("impute", True)
        ):
            continue
        accepted = cohort._evaluate(target, {})
        bygroup = defaultdict(list)
        for route in raws:
            if id(route) in accepted and not cohort._missing(target, accepted[id(route)]):
                bygroup[route.group].append((route, str(accepted[id(route)])))
        for group, items in sorted(bygroup.items()):
            if len({v for _, v in items}) != 1:
                continue
            route, value = min(items, key=lambda x: x[0].name)
            desc = context(route, value, cohort.original[target], model)
            if desc is None:
                continue
            observations.append(
                {
                    "rid": rid,
                    "column": c,
                    "entity": str(cohort.indexed.at[rid, entitycol]),
                    "descriptor": desc,
                    "value": value,
                    "correct": value == str(truth.at[rid, c]),
                }
            )
    bycell = defaultdict(list)
    for r in observations:
        bycell[r["rid"], r["column"]].append(r)
    pairs = []
    for (rid, c), rs in sorted(bycell.items()):
        for i, a in enumerate(rs):
            for b in rs[i + 1 :]:
                if a["descriptor"]["group"] == b["descriptor"]["group"] or a["value"] == b["value"]:
                    continue
                a, b = sorted(
                    [a, b], key=lambda z: (z["descriptor"]["group"], z["descriptor"]["route"])
                )
                pairs.append(
                    {
                        "rid": rid,
                        "column": c,
                        "entity": a["entity"],
                        "key": pair_key(c, a["descriptor"], b["descriptor"]),
                        "left": a["descriptor"],
                        "right": b["descriptor"],
                        "left_correct": a["correct"],
                        "right_correct": b["correct"],
                    }
                )
    model["rules"] = fit_rules(pairs)
    model["enabled_rules"] = sum(x["enabled"] for x in model["rules"])
    model["seconds"] = time.monotonic() - start
    model[
        "fit_scope"
    ] = "only shared20 rows and same-cell conflicts; entity-deduped; in-sample training with fixed leave-one-entity-out stability check, not independent author validation"
    save(out / "paired_model.json", model)
    save(out / "paired_development_pairs.json", pairs)
    save(out / "paired_program_audit.json", program_audit)
    save(
        out / "paired_read_receipt.json",
        {
            "files": reads,
            "labels_path": str(root / "data/v16_shared20" / dataset / "dev_labels.csv"),
            "labels_sha256": sha(root / "data/v16_shared20" / dataset / "dev_labels.csv"),
            "test_reference_read": False,
            "offline_gap_read": False,
        },
    )
    return model


class Policy:
    def __init__(self, model, out=None, previous=None):
        self.model = model
        self.active = {r["key"]: r for r in model["rules"] if r["enabled"]}
        self.scoped = {r["column"] for r in self.active.values()}
        self.out = Path(out) if out else None
        self.counts = Counter()
        self.seen = dict(previous.seen) if previous else {}
        self.seconds = 0.0

    def filter(self, cohort, target, base):
        if target[1] not in self.scoped or len(base) < 2:
            return base
        start = time.monotonic()
        raws = cohort.by_target.get(target, ())
        bygroup = defaultdict(list)
        for r in raws:
            if id(r) in base:
                bygroup[r.group].append((r, base[id(r)]))
        representatives = []
        for g, items in bygroup.items():
            if len({str(v) for _, v in items}) != 1:
                continue
            r, v = min(items, key=lambda x: x[0].name)
            d = context(r, v, cohort.original[target], self.model)
            if d is not None:
                representatives.append((g, str(v), d))
        edges = set()
        for i, (g, v, d) in enumerate(representatives):
            for h, w, e in representatives[i + 1 :]:
                if v == w:
                    continue
                a, b = sorted([d, e], key=lambda x: (x["group"], x["route"]))
                rule = self.active.get(pair_key(target[1], a, b))
                self.counts["pair_checks"] += 1
                if rule:
                    winner = rule[rule["winner"]]["group"]
                    loser = rule["right" if rule["winner"] == "left" else "left"]["group"]
                    edges.add((winner, loser, rule["key"]))
        incoming = {loser for _, loser, _ in edges}
        rejected = {loser for winner, loser, _ in edges if winner not in incoming}
        result = {id(r): base[id(r)] for r in raws if id(r) in base and r.group not in rejected}
        if rejected:
            self.counts["filtered_evaluations"] += 1
            sig = fp(
                [
                    sorted((r.group, str(base[id(r)])) for r in raws if id(r) in base),
                    sorted(rejected),
                    cohort.epoch,
                ]
            )
            if self.seen.get(target) != sig:
                self.seen[target] = sig
                self.counts["rejection_events"] += 1
                engine = cohort.engine_getter()
                event = {
                    "event": "paired_source_abstention",
                    "task": json.dumps(list(target), ensure_ascii=False),
                    "rejected_groups": sorted(rejected),
                    "rules": [k for a, b, k in sorted(edges) if a not in incoming],
                    "source_votes_added": 0,
                    "confirmed_wrong": False,
                    "input_snapshot": self.model["snapshot"],
                }
                if engine:
                    engine.emit(event["event"], **{k: v for k, v in event.items() if k != "event"})
                if self.out:
                    self.out.mkdir(parents=True, exist_ok=True)
                    with (self.out / "paired_events.jsonl").open("a") as f:
                        f.write(json.dumps(event, ensure_ascii=False) + "\n")
        self.seconds += time.monotonic() - start
        return result

    def receipt(self):
        return {
            "counts": dict(self.counts),
            "seconds": self.seconds,
            "enabled_rules": len(self.active),
            "model_sha256": fp(self.model),
            "source_votes_added": 0,
            "S_U_changed": False,
            "reference_read": False,
        }
