from collections import defaultdict
import hashlib, json, time, shutil
from zipfile import ZipFile
import pandas as pd
from src.experiments.store import ROOT
from src.experiments.tools_adapter import sha
from src.rules.data_profile import profile_table
from src.rules.plan_check import validate_profile
from src.rules.filter_rules import qualify
from src.rules.shared_rules import prepare, detect
from src.candidates.semantic_program import fit, propose_with_audit


def digest(b):
    return hashlib.sha256(b).hexdigest()


def write(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def check_training(frame, labels, split):
    ids = set(frame["__rid__"])
    given = set(labels["__rid__"])
    dev = set(map(str, split["dev_rids"]))
    test = set(map(str, split["test_rids"]))
    if len(ids) != len(frame) or list(labels) != list(frame):
        raise ValueError("Dirty row IDs must be unique and label columns must match")
    if len(given) != 20 or len(labels) != 20 or not given <= dev or not given <= ids:
        raise ValueError("Expected 20 distinct development IDs")
    if dev & test or not test <= ids:
        raise ValueError("Development and evaluation rows must be disjoint")


def bootstrap(data, name, mode):
    import os

    started = time.monotonic()
    dst = ROOT / "data/v16" / name
    labels = ROOT / "data/v16_shared20" / name
    for path in [dst, labels]:
        path.mkdir(parents=True)
    files = ["dirty.csv", "schema.json", "dev_labels.csv", "split.json"]
    if mode != "fresh":
        files.append("plan.json")
    with ZipFile(data / "inputs.zip") as inputs:
        pack = json.loads(inputs.read("evidence.json")) if mode == "paper" else None
        for f in files:
            content = (data / f).read_bytes() if f.endswith(".csv") else inputs.read(f)
            if pack is not None and digest(content) != pack["hashes"][f]:
                raise ValueError(f"Input mismatch: {f}")
            if f != "dev_labels.csv":
                (dst / f).write_bytes(content)
            (labels / f).write_bytes(content)
    s = json.loads((dst / "schema.json").read_bytes())
    frame = pd.read_csv(dst / "dirty.csv", dtype=str, keep_default_na=False)
    train = pd.read_csv(labels / "dev_labels.csv", dtype=str, keep_default_na=False)
    check_training(frame, train, json.loads((dst / "split.json").read_bytes()))
    profile = profile_table(frame, s)
    write(dst / "profile.json", profile)
    if mode == "fresh":
        from src.rules.planner import select

        plan = select(profile, ROOT / "planner")
        write(dst / "plan.json", plan)
    else:
        plan = json.loads((dst / "plan.json").read_bytes())
    validate_profile(plan, profile)
    os.environ.pop("DASHSCOPE_API_KEY", None)
    if pack is None:
        from src.rules.discovery import discover

        mining = discover(frame, s, plan, ROOT / "mining")
    else:
        mining = pack["mining"]
    if set(mining) != {r["rule_type"] for r in plan["rules"]}:
        raise ValueError("Discovery outputs disagree with the selected families")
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
        batch = mining[fam]
        if batch["entry"] != entry or batch["status"] != "executed":
            raise ValueError(f"Missing or mismatched discovery result for {fam}")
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
    rule_hash = digest((dst / "shared_rules.json").read_bytes())
    detection_hash = digest(json.dumps(det["cells"], sort_keys=True).encode())
    write(dst / "detection.json", det)
    if pack is not None:
        if rule_hash != pack["rule_hash"] or detection_hash != pack["detection_hash"]:
            raise ValueError("Rules or detection changed. Frozen proposals cannot be used.")
        seconds = pack["rule_seconds"]
        sources = pack["sources"]
    else:
        seconds = time.monotonic() - started
        from src.generators import generate

        print(name, "running proposal generators", flush=True)
        sources = generate(name, frame, s, rules, det, train, ROOT / "generators")
    write(dst / "rule_cost.json", dict(seconds=seconds))
    h = sha(frame)
    if set(sources) != {"missForest", "HoloClean", "Baran", "BClean", "Horizon"}:
        raise ValueError("Missing source record")
    for tool, rec in sources.items():
        if rec["input_sha256"] != h or rec["tool"] != tool or rec.get("reference_read"):
            raise ValueError(f"Invalid component input for {tool}")
        if rec["status"] == "not_applicable" and tool == "Horizon" and not rec["proposals"]:
            continue
        if rec["status"] != "executed":
            raise RuntimeError(f"Proposal generation failed for {tool}")
    receipt = dict(
        mode=mode,
        plan="Bailian" if mode == "fresh" else "saved",
        discovery="saved" if pack is not None else "recomputed",
        proposals="saved" if pack is not None else "recomputed",
        dirty_sha256=h,
        rule_sha256=rule_hash,
        detection_sha256=detection_hash,
        selected=sorted(mining),
        retained=sum(len(b["rules"]) for b in rules),
        suspects=len(det["cells"]),
        sources={
            k: dict(status=v["status"], proposals=len(v["proposals"]), seconds=v["seconds"])
            for k, v in sources.items()
        },
    )
    write(ROOT.parent / "run.json", receipt)
    shutil.copyfile(dst / "plan.json", ROOT.parent / "plan.json")
    return sources, dict(
        mode=mode,
        input_sha256=h,
        costs={k: v["seconds"] for k, v in sources.items()},
        provenance={},
        trace_seconds=pack["trace_seconds"] if pack is not None else 0.0,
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
    from src.candidates.integrated_pool import routes_for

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
