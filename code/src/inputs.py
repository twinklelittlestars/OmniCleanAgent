"""Data for one run. Only the evaluator has access to test.csv."""
from collections import defaultdict
import hashlib, json, lzma, time, shutil
import pandas as pd
from store import ROOT
from tools_adapter import sha
from data_profile import profile_table
from plan_check import validate_profile
from filter_rules import qualify
from shared_rules import prepare, detect
from semantic_program import fit, propose_with_audit


def digest(b):
    return hashlib.sha256(b).hexdigest()


def write(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def bootstrap(data, name):
    global pack
    pack = json.loads(lzma.decompress((data / "inputs.json.xz").read_bytes()))
    dst = ROOT / "data/v16" / name
    labels = ROOT / "data/v16_shared20" / name
    for path in [dst, labels]:
        path.mkdir(parents=True)
    for f in ("dirty.csv", "schema.json", "plan.json", "dev_labels.csv", "split.json"):
        if digest((data / f).read_bytes()) != pack["hashes"][f]:
            raise ValueError(f"Input mismatch: {f}")
        if f != "dev_labels.csv":
            shutil.copyfile(data / f, dst / f)
        shutil.copyfile(data / f, labels / f)
    s = json.loads((dst / "schema.json").read_bytes())
    frame = pd.read_csv(dst / "dirty.csv", dtype=str, keep_default_na=False)
    profile = profile_table(frame, s)
    plan = json.loads((dst / "plan.json").read_bytes())
    validate_profile(plan, profile)
    write(dst / "profile.json", profile)
    cols = s["columns"]
    spec = dict(
        family="C03",
        entry=dict(
            columns=[c for c in cols if cols[c]["impute"]],
            parameters=dict(min_support=3, min_confidence=0.95, max_error=0.01),
        ),
        rules=[],
        violations=[],
    )
    rules, _ = prepare(frame, s, [spec])

    def fd(r):
        if r["family"] == "C03" and r.get("kind") != "pfd":
            return tuple(sorted(r["lhs"])), r["rhs"]

    known = {fd(r) for batch in rules for r in batch["rules"] if fd(r)}
    for entry in sorted(plan["rules"], key=lambda e: e["rule_type"]):
        fam = entry["rule_type"]
        batch = pack["mining"][fam]
        assert batch["entry"] == entry and batch["status"] == "executed"
        locs = defaultdict(set)
        for v in batch["violations"]:
            if cols[v["column"]]["impute"]:
                locs[v["rule_id"]].add((v["row_id"], v["column"]))
        for raw in batch["rules"]:
            if (
                qualify(batch, raw, locs[raw["id"]], frame, cols) != "soft_suspect"
                or fd(raw) in known
            ):
                continue
            r = dict(raw, hard=False)
            scope = r["participating_columns"]
            if fam == "C07":
                full = entry["columns"]
                r["lhs_bounds"] = [r["lhs_bounds"][full.index(c)] for c in scope]
                j, b = r["rhs"]
                r["rhs"] = [scope.index(full[j]), b]
            if fam == "C03":
                r.setdefault("kind", "fd")
            rules.append(dict(family=fam, rules=[r], entry=dict(columns=scope), violations=[]))
    write(dst / "shared_rules.json", rules)
    det = detect(frame, s, rules)
    if digest((dst / "shared_rules.json").read_bytes()) != pack["rule_hash"]:
        raise ValueError("Rule mismatch")
    if digest(json.dumps(det["cells"], sort_keys=True).encode()) != pack["detection_hash"]:
        raise ValueError("Detection mismatch")
    write(dst / "detection.json", det)
    write(dst / "rule_cost.json", dict(seconds=pack["rule_seconds"]))


def load_initial(name, frame, schema):
    sources = pack["sources"]
    h = sha(frame)
    for rec in sources.values():
        if rec["input_sha256"] != h:
            raise ValueError("Component input mismatch")
    return sources, dict(
        input_sha256=h,
        costs={k: v["seconds"] for k, v in sources.items()},
        provenance={},
        trace_seconds=pack["trace_seconds"],
    )


def load_program(name, frame, schema):
    start = time.monotonic()
    labels = pd.read_csv(
        ROOT / "data/v16_shared20" / name / "dev_labels.csv", dtype=str, keep_default_na=False
    )
    model = fit(frame, schema, labels)
    props, _ = propose_with_audit(frame, schema, model)
    path = ROOT / "model.json"
    write(path, model)
    for q in props:
        q.update(source_group="tool:public_program", method="PublicProgram")
    return (
        dict(
            tool="PublicProgram",
            status="executed",
            source_group="tool:public_program",
            input_sha256=sha(frame),
            proposals=props,
            model_path=str(path),
            model_sha256=digest(path.read_bytes()),
            read_scope=dict(columns=list(frame.columns)),
        ),
        time.monotonic() - start,
    )


def annotate_routes(native, factory, engine, generation):
    """Carry program/model identity through the existing immutable raw routes."""
    from integrated_pool import routes_for

    routes = routes_for(native, factory, engine, generation)
    record = next((r for r in native if r["source_group"] == "tool:public_program"), None)
    if record:
        proposals = {
            (str(p["row_id"]), p["column"], str(p["new_value"])): p for p in record["proposals"]
        }
        for route in routes:
            if route.group != "tool:public_program":
                continue
            p = proposals.get((*route.target, str(route.produce({}))))
            assert p is not None
            route.provenance.update(
                program_model_sha256=record["model_sha256"],
                program_rule_ids=p["rule_ids"],
                training_snapshot=record["input_sha256"],
                proposal_input="original raw target value; no live result dependency",
                public_label_rows=20,
                external_agent_output=False,
            )
    return routes
