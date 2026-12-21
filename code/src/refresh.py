"""Same two real local rebuilds, value-change/fixed-point triggers and FD scope.

Drop-in drive(engine, original, schema, rs, native, initial, out, prep).
No author retraining, reference reads, extra labels, S/U or source-group change.
"""
import importlib.util, json, time
from pathlib import Path
from autonomous import key
from integrated_pool import prepare_local
from inputs import annotate_routes as routes_for
from dynamic import replace_routes
from query_scope import queried
from need import qualify
from tools_adapter import sha
from scoped_rules import bind_scoped, install_scope_index
from projection_admission import (
    unwrap_routes,
    refresh as current_admission,
    install as install_admission,
)

import refresh_helpers as _old

save = _old.save
snapshot = _old.snapshot
sig = _old.sig


def inventory(routes, engine):
    with engine.admission_cohort.session():
        return _old.inventory(routes, engine)


def drive(engine, original, schema, rs, native, initial, out, prep):
    start = time.monotonic()
    last = sha(original)
    summaries = []
    calls = 0
    calibration = json.loads((out / "calibration.json").read_text())
    native_groups = {r["source_group"] for r in native.values()}
    from clock_live import NAME

    authors = [r for r in unwrap_routes(initial) if r.group in native_groups or r.name == NAME]
    original_values = {
        (str(r["__rid__"]), c): str(r[c])
        for r in original.to_dict("records")
        for c in schema["columns"]
    }
    changed = set()
    phase = [1]
    original_emit = engine.emit

    def observed_emit(event, **data):
        original_emit(event, **data)
        if (
            event
            in {
                "commit",
                "review_pass",
                "automatic_wrong_rollback",
                "pause_actual_reader",
                "support_withdrawal_review",
            }
            and "task" in data
        ):
            c = tuple(json.loads(data["task"]))
            task = engine.tasks[c]
            if task.state == "committed" and engine.values[c] != original_values.get(
                c, engine.values[c]
            ):
                changed.add(c)
            else:
                changed.discard(c)
        if phase[0] == 1 and event == "commit" and len(changed) >= 1000 and engine.stop is None:
            engine.stop = "refresh_published_change_checkpoint"

    engine.emit = observed_emit
    engine.trial_budget = float("inf")
    try:
        for opportunity in (1, 2):
            phase[0] = opportunity
            engine.stop = None
            engine.run()
            if engine.stop not in {"fixed_point", "refresh_published_change_checkpoint"}:
                break
            frame, refs = snapshot(engine, original, schema)
            h = sha(frame)
            record = {
                "opportunity": opportunity,
                "actions": engine.actions,
                "queue_stop": engine.stop,
                "snapshot": h,
                "published_changed_inputs": len(refs),
                "trigger": "1000_published_changes_or_queue_exhaustion"
                if opportunity == 1
                else "queue_exhaustion",
                "local_build_budget": 2,
                "reference_read": False,
            }
            if h == last:
                record["status"] = "unchanged_input_skip"
                summaries.append(record)
                # A queue exhausted on the exact tool-input snapshot is a real
                # input/queue fixed point. An unused budget is not an excuse to
                # re-run identical tool inputs.
                engine.stop = "input_and_queue_fixed_point"
                break
            if time.monotonic() - engine.started >= engine.seconds:
                engine.stop = "wall_budget"
                break
            folder = out / f"refresh_{opportunity}"
            folder.mkdir()
            frame.to_csv(folder / "input.csv", index=False)
            save(folder / "input_versions.json", {key(c): v for c, v in refs.items()})
            before = inventory(engine.routes, engine)
            save(folder / "before_candidates.json", before)
            factory, seconds = prepare_local(frame, schema, rs, folder)
            calls += 1
            if hasattr(engine, "event_rule_controller"):
                from finite_domains import annotate_factory

                save(folder / "finite_domains.json", annotate_factory(factory))
            fresh = [
                r
                for r in routes_for(list(native.values()), factory, None, opportunity)
                if not r.group in native_groups
            ]
            if hasattr(engine, "event_rule_controller"):
                from rule_scope import columns as rule_columns

                fresh = [r for r in fresh if r.name not in {"verified_fd", "verified_cfd"}]
                definitions = {r["id"]: (r, x["entry"]["columns"]) for x in rs for r in x["rules"]}
                bound = []
                for r in fresh:
                    if r.group == "no_support":
                        bound.append(r)
                        continue
                    rid = r.provenance.get("rule_id")
                    cols = (
                        set(rule_columns(*definitions[rid]))
                        if rid in definitions
                        else set(schema["columns"])
                    )
                    bound.append(
                        _old.bind(
                            r,
                            {c: v for c, v in refs.items() if c[1] in cols},
                            engine,
                            opportunity,
                            h,
                        )
                    )
                index = None
                scope = {
                    "fd_cfd": "owned by event controller; no stale batch map routes",
                    "other_subtypes": "same frozen binding",
                    "routes": len(bound),
                }
            else:
                bound, index, scope = bind_scoped(
                    fresh, factory, frame, refs, engine, native, opportunity, h, _old.bind
                )
            # Admission is applied once to the complete current raw cohort below.
            query_scope = queried([], factory)
            present = {(r.target, r.group) for r in bound if r.group != "no_support"}
            carried = []
            for r in engine.routes:
                if r.name == NAME:
                    continue
                if hasattr(engine, "event_rule_controller") and r.name in {
                    "verified_fd",
                    "verified_cfd",
                }:
                    continue
                if (
                    r.group in native_groups
                    or r.group == "no_support"
                    or (r.target, r.group) in present
                ):
                    continue
                if r.target in query_scope.get(r.group, set()):
                    continue
                if engine.route_viable(r):
                    carried.extend(unwrap_routes([r]))
            combined = authors + bound + carried
            combined, cost, new_cohort = current_admission(
                combined,
                original,
                schema,
                calibration,
                folder,
                lambda: engine,
                previous=engine.admission_cohort,
            )
            if hasattr(engine, "refresh_admission"):
                combined = engine.refresh_admission(combined, original, schema, folder)
            combined.sort(key=lambda r: (key(r.target), r.group, r.name))
            if index is not None:
                install_scope_index(engine, index, combined)
            replace_routes(engine, combined)
            install_admission(engine, new_cohort)
            if hasattr(engine, "event_rule_controller"):
                engine.event_rule_controller.reset_after_batch(factory=factory)
            after = inventory(engine.routes, engine)
            save(folder / "after_candidates.json", after)
            a, b = sig(before), sig(after)
            record.update(
                status="executed",
                tool_seconds=seconds,
                eligibility_seconds=cost["seconds"],
                new_available_proposals=len(b - a),
                withdrawn_available_proposals=len(a - b),
                carried_unqueried=len(carried),
                routes_with_result_refs=sum(
                    bool(r.provenance.get("snapshot_result_versions")) for r in bound
                ),
                scope=scope,
            )
            save(folder / "scope.json", scope)
            save(folder / "summary.json", record)
            summaries.append(record)
            last = h
            engine.emit("real_local_refresh", **record)
        # After the last rebuild, consume its suggestions normally. If that
        # changes tool input again, report the exhausted refresh budget rather
        # than falsely claiming whole-pipeline convergence.
        phase[0] = 3
        if engine.stop in {None, "fixed_point", "refresh_published_change_checkpoint"}:
            engine.stop = None
            engine.run()
        final_frame, final_refs = snapshot(engine, original, schema)
        final_hash = sha(final_frame)
        if engine.stop == "fixed_point":
            engine.stop = (
                "refresh_budget_exhausted"
                if final_hash != last and calls >= 2
                else "input_and_queue_fixed_point"
                if final_hash == last
                else "refresh_required"
            )
        indices = getattr(engine, "local_scope_indices", {})
        if indices:
            save(
                out / "scope_invalidations.json",
                [
                    {"epoch": epoch, **event}
                    for epoch, index in indices.items()
                    for event in index.invalidations
                ],
            )
        save(out / "refresh_summary.json", summaries)
        save(out / "final_candidates.json", inventory(engine.routes, engine))
        save(
            out / "refresh_termination.json",
            {
                "stop": engine.stop,
                "queue_actions": engine.actions,
                "local_builds": calls,
                "local_build_budget": 2,
                "last_tool_snapshot": last,
                "final_trusted_snapshot": final_hash,
                "snapshot_still_changed": final_hash != last,
                "published_changed_inputs": len(final_refs),
                "reference_read": False,
            },
        )
        return {
            "opportunities": summaries,
            "physical_seconds": time.monotonic() - start,
            "authors": "original immutable snapshots unchanged",
            "local_tools": "real KNN and local rule Factory",
            "local_builds": calls,
            "local_build_budget": 2,
            "trigger_policy": "first1000publishedchanges/queueexhaustion; lastqueueexhaustion",
            "new_llm_calls": 0,
        }
    finally:
        engine.emit = original_emit
