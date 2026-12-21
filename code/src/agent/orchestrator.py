import os
from src.experiments.inputs import load_program
from src.agent.optimizations import dump_graph_gzip

HORIZON_ENABLED = TRAIN_SHARED20 = PROGRAM_ENABLED = EVENT_RULES_ENABLED = True
REFRESH_MODE = "current_cohort_event_rules"
import sys, json, time, hashlib, ast, heapq, traceback
from pathlib import Path
from collections import Counter
import pandas as pd

from src.experiments.store import ROOT
OUT = Path(os.environ["OMNICLEAN_OUTPUT"])

from src.experiments.reference_barrier import install

install()
from src.agent.pool_engine import PoolEngine
from src.agent.scheduler import Route, key
from src.candidates.integrated_pool import prepare_local
from src.experiments.inputs import annotate_routes as routes_for

from src.validation.exact_monitor import ExactFDMonitor as ScopedMonitor
from src.validation.selector import validate_candidate
from src.experiments.tools_adapter import sha
from src.agent.task_status import categories


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False, default=str))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(name, initial):

    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    data = ROOT / "data/v16" / name
    f = pd.read_csv(data / "dirty.csv", dtype=str, keep_default_na=False)
    s = json.loads((data / "schema.json").read_text())
    rs = json.loads((data / "shared_rules.json").read_text())
    native, prep = initial
    prep["shared_rules_sha256"] = digest(data / "shared_rules.json")
    prep["shared_preparation_seconds"] = json.loads((data / "rule_cost.json").read_text())[
        "seconds"
    ]
    if PROGRAM_ENABLED:
        rec, cost = load_program(name, f, s)
        native["PublicProgram"] = rec
        prep["costs"]["PublicProgram"] = cost
        prep["provenance"]["PublicProgram"] = {
            "model_sha256": rec["model_sha256"],
            "path": rec["model_path"],
            "independent_of_external_agent": True,
        }
    local = folder / "local"
    local.mkdir(exist_ok=True)
    factory, physical = prepare_local(f, s, rs, local)
    from src.candidates.finite_domains import annotate_factory

    save(folder / "finite_domains.json", annotate_factory(factory))
    prep["current_local_seconds"] = physical
    prep["local_seconds"] = physical
    allroutes = routes_for(list(native.values()), factory, None, 0)
    tasks = {r.target for r in allroutes}
    for cell in json.loads((data / "detection.json").read_text()).get("cells", []):
        if s["columns"][cell["column"]].get("impute", True):
            tasks.add((str(cell["row_id"]), cell["column"]))
    for row in f.to_dict("records"):
        for c, sp in s["columns"].items():
            if sp.get("impute", True) and str(row[c]).lower() in sp.get("missing_tokens", [""]):
                tasks.add((row["__rid__"], c))
    prep["worklist_size"] = len(tasks)
    save(folder / "preparation.json", prep)
    save(folder / "native_proposals.json", native)
    return f, s, rs, native, factory, tasks, prep


def run(name, pool, method, prepared):
    f, s, rs, native, factory, tasks, prep = prepared
    out = OUT / name / f"{pool}_{method}"
    out.mkdir()
    start = time.monotonic()
    names = (
        ["missForest", "BClean", "HoloClean", "Baran"]
        + (["PublicProgram"] if PROGRAM_ENABLED else [])
        + (["Horizon"] if HORIZON_ENABLED else [])
    )
    routes = routes_for([native[n] for n in names], factory, None, 0)
    constraints = factory.public_constraints()

    labels = (
        pd.read_csv(
            ROOT / "data/v16_shared20" / name / "dev_labels.csv", dtype=str, keep_default_na=False
        )
        if TRAIN_SHARED20
        else None
    )
    trace = []
    engine_holder = [None]
    event_initial_cost = 0.0
    if EVENT_RULES_ENABLED:
        from src.candidates.event_rules import prepare_initial

        routes, event_initial_receipt = prepare_initial(routes, f, s, rs, factory=factory)
        event_initial_cost = event_initial_receipt["seconds"]
        save(out / "event_rules_initial.json", event_initial_receipt)
    from src.evidence.admission import initial as initial_admission, install as install_admission

    routes, policy_cost, admission = initial_admission(
        routes,
        f,
        s,
        trace,
        labels,
        out,
        lambda: engine_holder[0],
        variant="E",
        dataset=name,
        native=native,
        root=ROOT,
    )
    policy_cost["seconds"] += event_initial_cost
    if not TRAIN_SHARED20:
        save(out / "calibration.json", [])
        save(out / "calibration_abstentions.json", [])

    need_cost = {
        "seconds": 0.0,
        "policy": "included in current-cohort initial training/application",
    }
    save(out / "missing_basis_cost.json", need_cost)
    save(out / "policy_cost.json", policy_cost)
    from src.experiments.representation import build, export

    representation_model = build(ROOT, name, out / "representation")
    confidence_model = {
        "seconds": representation_model["build_seconds"],
        "rows": [],
        "labels": {"maximum_public_rows": 20, "extra_development_rows": 0},
        "cost_note": "shared20 representation convention fit only, no source accuracy fitting",
    }
    save(out / "confidence_calibration.json", confidence_model)
    save(out / "representation_model.json", representation_model)

    from src.agent.prune import prune_tasks

    detection_cells = set(factory.detected) | {
        (str(x["row_id"]), x["column"])
        for x in json.loads((ROOT / "data/v16" / name / "detection.json").read_text()).get(
            "cells", []
        )
    }
    tasks, raw_scoped, task_scope = prune_tasks(
        tasks,
        admission.raw_routes,
        detection_cells,
        f,
        s,
        json.loads((out / "provenance_abstentions.json").read_text()),
    )
    from src.candidates.time_context import build

    live = build(f, s, ROOT, name, raw_scoped, tasks, prep, out)
    if live:
        raw_scoped = list(raw_scoped) + live
    routes = admission.replace_raw_routes(
        set(admission.by_target) | {r.target for r in live}, raw_scoped
    )
    save(out / "task_scope.json", task_scope)
    policy_cost["seconds"] += task_scope["seconds"]
    save(out / "policy_cost.json", policy_cost)
    covered = {r.target for r in routes}
    routes.extend(
        Route("no_candidate", c, "no_support", (), lambda _: None) for c in sorted(tasks - covered)
    )
    routes.sort(key=lambda r: (key(r.target), r.group, r.name))
    original = f.set_index("__rid__")
    values = {(str(i), c): str(v) for i, row in original.iterrows() for c, v in row.items()}

    def validate(c, v):
        return validate_candidate(
            {
                "row_id": c[0],
                "column": c[1],
                "old_value": values[c],
                "new_value": str(v),
                "method": "schema",
                "source_group": "schema",
            },
            original,
            s,
            indexed=True,
        )[0]

    historical_charge = (
        prep["trace_seconds"]
        + confidence_model["seconds"]
        + prep["shared_preparation_seconds"]
        + sum(prep["costs"][n] for n in names)
    )
    if prep["mode"] != "paper":
        historical_charge = 0.0
    actual_pre_engine = prep["prepare_actual_seconds"] + time.monotonic() - start
    charged = historical_charge + actual_pre_engine
    save(
        out / "cost_scope.json",
        {
            "historical_components_and_shared_fit": historical_charge,
            "actual_prepare_seconds": prep["prepare_actual_seconds"],
            "actual_pre_engine_seconds": actual_pre_engine,
            "policy_seconds_in_elapsed_once": policy_cost["seconds"],
            "no_double_charging_policy": True,
            "component_cache_io_in_prepare": prep["mode"] == "paper",
            "cold_retraining_measured": prep["mode"] != "paper",
        },
    )
    engine = PoolEngine(
        values,
        routes,
        constraints,
        use_u=True,
        validate=validate,
        monitor=ScopedMonitor(rs, s, values, out / "rechecks.jsonl"),
        seconds=max(0, 3600 - charged),
        trial_budget=float("inf"),
        correction_budget=2,
        log=out / "events.jsonl",
    )
    engine_holder[0] = engine
    install_admission(engine, admission)
    if EVENT_RULES_ENABLED:
        from src.candidates.event_rules import install as install_event_rules

        engine.event_rule_controller = install_event_rules(
            engine, f, s, rs, out, factory=factory, native=native
        )
        routes = engine.routes
    from src.agent.terminal_closure import install as install_terminal_closure

    install_terminal_closure(engine, out, max_terminal_passes=64)
    engine.confidence_enabled = False

    def checkpoint(e):
        result = f.copy()
        for i, row in result.iterrows():
            for c in s["columns"]:
                result.at[i, c] = e.values[(row["__rid__"], c)]
        cp = out / "checkpoints"
        cp.mkdir(exist_ok=True)
        result.to_csv(cp / f"{e.actions}.csv", index=False)
        save(
            cp / f"{e.actions}.json",
            {
                "actions": e.actions,
                "elapsed_seconds": time.monotonic() - e.started,
                "actual_unlocks": sum(x["event"] == "actual_productive_unlock" for x in e.events),
            },
        )

    engine.checkpoint = checkpoint
    save(
        out / "core_structure.json",
        {
            "route_count": len(routes),
            "routes_with_live_inputs": sum(bool(r.inputs) for r in routes),
            "hard_constraints": len(constraints),
            "statistical_monitor_entries": len(engine.monitor.entries),
            "use_u": method == "Agent",
        },
    )
    candidates = []
    with engine.admission_cohort.session():
        for r in routes:
            observed = {c: values[c] for c in r.inputs}
            try:
                v = r.produce(observed)
            except (ValueError, TypeError, KeyError, ZeroDivisionError):
                v = None
            if v is not None:
                candidates.append(
                    {
                        "row_id": r.target[0],
                        "column": r.target[1],
                        "value": str(v),
                        "group": r.group,
                        "route": r.name,
                        "schema_valid": engine.check(r.target, str(v))[0],
                        "initially_available": all(engine.available(c) for c in r.inputs),
                        "inputs": [key(c) for c in r.inputs],
                        "snapshot": prep["input_sha256"],
                    }
                )
    save(out / "initial_candidates.json", candidates)
    save(out / "initial_categories.json", categories(engine))
    from src.feedback.refresh import drive
    from src.agent import localization as loc

    refresh_summary = drive(engine, f, s, rs, native, routes, out, prep)

    save(out / "cohort_final.json", engine.admission_cohort.receipt())
    save(out / "v32_policy.json", engine.admission_cohort.projection_policy.receipt())
    save(out / "paired_final.json", engine.admission_cohort.paired_policy.receipt())
    if EVENT_RULES_ENABLED:
        save(out / "event_rules_summary.json", engine.event_rule_controller.receipt())
    result = f.copy()
    for i, row in result.iterrows():
        for c in s["columns"]:
            result.at[i, c] = engine.values[(row["__rid__"], c)]
    result.to_csv(out / "native.csv", index=False)
    export(result, representation_model, out)
    import gzip

    dump_graph_gzip(engine.artifacts(), out / "graphs.json.gz")
    save(
        out / "states.json",
        {
            key(c): {"state": t.state, "version": t.version, "corrections": t.corrections}
            for c, t in engine.tasks.items()
        },
    )
    save(
        out / "status.json",
        {
            "status": "executed",
            "pool": pool,
            "method": method,
            "stop": engine.stop,
            "reference_read": False,
            "source_cost_charged": charged,
            "execution_seconds": time.monotonic() - start,
            "runtime_seconds": historical_charge
            + prep["prepare_actual_seconds"]
            + time.monotonic()
            - start,
            "actions": engine.actions,
            "categories": categories(engine),
            "events": dict(Counter(x["event"] for x in engine.events)),
            "positive_u_trials": sum(
                x["event"] == "trial" and x.get("U", 0) > 0 for x in engine.events
            ),
            "core": "OmniCleanAgent",
            "refresh": refresh_summary,
        },
    )
    print(name, pool, method, engine.stop, engine.actions, flush=True)
