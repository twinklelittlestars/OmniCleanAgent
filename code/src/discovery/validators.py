"""Real discovery tools + full scoped-table verification. No reference imports."""
import json, time
from pathlib import Path
import pandas as pd
import desbordante as db


def discover(frame, schema, entry, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    family = entry["rule_type"]
    cols = entry["columns"]
    p = entry["parameters"]
    start = time.perf_counter()
    f = frame[cols].copy()
    valid = pd.Series(True, index=f.index)
    for c in cols:
        valid &= ~f[c].str.lower().isin(schema["columns"][c].get("missing_tokens", [""]))
    # Missing positions remain tasks; tools requiring complete cases use an explicit scope.
    complete = f[valid].reset_index(drop=True)
    complete_ids = frame.loc[valid, schema["id_column"]].tolist()
    train = complete.head(p["sample_rows"])
    rules = []
    violations = []

    def add(rule, rows, columns=None, **metrics):
        rid = f"{family}:{len(rules)}"
        rules.append({"id": rid, "family": family, **rule, "verification": metrics})
        for row in sorted(set(rows)):
            for c in columns or cols:
                violations.append(
                    {"row_id": row, "column": c, "rule_id": rid, "kind": "rule_suspect"}
                )
        return rid

    if family == "C01":
        from tdda.constraints import discover_df, verify_df

        # Preserve observed strings. Learned ranges are descriptive, never hard repair bounds.
        path = out / "tdda_constraints.json"
        discover_df(f, constraints_path=str(path), verbose=False)
        verified = verify_df(f, str(path), verbose=False)
        learned = json.loads(path.read_text())["fields"]
        for c, definition in learned.items():
            bad = frame.loc[
                frame[c].str.lower().isin(schema["columns"][c].get("missing_tokens", [""])),
                schema["id_column"],
            ].tolist()
            if schema["columns"][c]["kind"] == "numeric":
                mask = pd.to_numeric(frame[c], errors="coerce").isna()
                bad += frame.loc[mask, schema["id_column"]].tolist()
            add(
                {"tool": "TDDA", "column": c, "observed_constraints": definition},
                bad,
                [c],
                passes=verified.passes,
                failures=verified.failures,
                semantics="observed constraints descriptive; numeric/missing schema suspects explicit",
            )
    elif family == "C03":
        a = db.afd.algorithms.Pyro()
        a.load_data(table=train)
        a.execute(error=p["max_error"], max_lhs=p["max_lhs"], threads=1, seed=0)
        # Pyro returns minimal AFDs. Empty determinants suppress useful scoped
        # nonempty hypotheses for near-constant RHS; verify their singleton
        # specializations explicitly instead of silently dropping the family.
        raw = {(tuple(x.lhs_indices), x.rhs_index) for x in a.get_fds()}
        hypotheses = {(lhs, rhs) for lhs, rhs in raw if lhs}
        for lhs, rhs in raw:
            if not lhs:
                hypotheses.update(((i,), rhs) for i in range(len(cols)) if i != rhs)
        eligible = []
        audit = []
        for indices, rhsidx in sorted(hypotheses):
            lhs = [cols[i] for i in indices]
            rhs = cols[rhsidx]
            groups = complete.groupby(lhs, dropna=False)[rhs]
            support = len(complete)
            majority = sum(int(v.value_counts().max()) for _, v in groups)
            confidence = majority / support if support else 0
            repeat_support = sum(len(v) for _, v in groups if len(v) >= 3)
            record = {
                "lhs": lhs,
                "rhs": rhs,
                "majority_confidence": confidence,
                "repeat_support": repeat_support,
                "support": support,
                "selected": False,
            }
            audit.append(record)
            if support < p["min_support"] or confidence < p["min_confidence"] or not repeat_support:
                continue
            verifier = db.fd_verification.algorithms.Default()
            verifier.load_data(table=complete)
            verifier.execute(lhs_indices=list(indices), rhs_indices=[rhsidx])
            error = verifier.get_error()
            if error > p["max_error"]:
                continue
            eligible.append(
                (
                    len(indices),
                    -repeat_support,
                    -confidence,
                    indices,
                    rhsidx,
                    verifier.fd_holds(),
                    error,
                    record,
                )
            )
        # Round-robin RHS coverage under the SAME model max_rules budget.
        # The old column-index prefix starved all later RHS columns.
        buckets = {i: [] for i in range(len(cols))}
        for item in sorted(eligible, key=lambda x: x[:5]):
            buckets[item[4]].append(item)
        selected = []
        while len(selected) < p["max_rules"] and any(buckets.values()):
            for i in buckets:
                if buckets[i] and len(selected) < p["max_rules"]:
                    selected.append(buckets[i].pop(0))
        for _, _, _, indices, rhsidx, holds, error, record in selected:
            lhs = record["lhs"]
            rhs = record["rhs"]
            record["selected"] = True
            mask = complete.groupby(lhs, dropna=False)[rhs].transform("nunique") > 1
            add(
                {
                    "tool": "Desbordante.Pyro + verified singleton specialization",
                    "lhs": lhs,
                    "rhs": rhs,
                },
                [complete_ids[i] for i in complete.index[mask]],
                lhs + [rhs],
                support=record["support"],
                majority_confidence=record["majority_confidence"],
                exact_holds=holds,
                g1_error=error,
            )
        (out / "discovery_selection.json").write_text(
            json.dumps(
                {
                    "policy": "RHS coverage round-robin; shorter lhs, repeat support, majority confidence, column order; no reference",
                    "raw_minimal_rules": len(raw),
                    "hypotheses": audit,
                    "budget": p["max_rules"],
                },
                indent=2,
            )
        )
    elif family == "C04":
        a = db.cfd.algorithms.FDFirst()
        a.load_data(table=train)
        a.execute(
            cfd_minsup=p["min_support"], cfd_minconf=p["min_confidence"], cfd_max_lhs=p["max_lhs"]
        )
        for x in sorted(a.get_cfds(), key=str)[: p["max_rules"]]:
            v = db.cfd_verification.algorithms.Default()
            v.load_data(table=complete)
            v.execute(cfd_rule=x, cfd_minconf=p["min_confidence"], cfd_minsup=p["min_support"])
            positions = {int(i) for h in v.get_highlights() for i in h.violating_rows}
            add(
                {
                    "tool": "Desbordante.FDFirst",
                    "lhs": [(cols[i.attribute], i.value) for i in x.lhs],
                    "rhs": (cols[x.rhs.attribute], x.rhs.value),
                },
                [complete_ids[i] for i in positions],
                support=v.get_real_support(),
                confidence=v.get_real_confidence(),
                holds=v.cfd_holds(),
            )
    elif family == "C06":
        if len(train) < 2:
            raise ValueError("FastADC requires >=2 complete rows")
        a = db.dc.algorithms.FastADC()
        a.load_data(table=train)
        a.execute(evidence_threshold=p["max_error"], shard_length=0, threads=1)
        rejected = []
        for x in sorted(a.get_dcs(), key=str)[: p["max_rules"]]:
            v = db.dc_verification.algorithms.Default()
            v.load_data(table=complete)
            expression = str(x)
            from dc_verification import native_expression, locate

            native = native_expression(expression)
            try:
                v.execute(denial_constraint=native, do_collect_violations=True)
            except RuntimeError as exc:
                rejected.append(
                    {
                        "expression": expression,
                        "native_expression": native,
                        "status": "rejected_verification",
                        "error": str(exc),
                    }
                )
                continue
            positions, independent_count = locate(complete, expression)
            pairs = v.get_violations()
            add(
                {
                    "tool": "Desbordante.FastADC",
                    "expression": expression,
                    "native_verification_expression": native,
                },
                [complete_ids[i] for i in positions],
                holds=v.dc_holds(),
                violating_pairs=len(pairs),
                independent_ordered_pairs=independent_count,
                native_presence_agrees=(v.dc_holds() == (independent_count == 0)),
                scope="complete-case original strings; explicit predicate locations; native API expression translation",
            )
        (out / "rejected_rules.json").write_text(json.dumps(rejected, indent=2) + "\n")
    elif family == "C07":
        matches = [db.md.column_matches.Levenshtein(i, i) for i in range(len(cols))]
        a = db.md.algorithms.HyMD()
        a.load_data(left_table=train)
        a.execute(
            column_matches=matches,
            min_support=p["min_support"],
            max_cardinality=p["max_lhs"],
            threads=1,
        )
        for x in sorted(a.get_mds(), key=str)[: p["max_rules"]]:
            lhs = [
                db.md.ColumnSimilarityClassifier(matches[i], float(bound))
                for i, bound in enumerate(x.lhs_bounds)
                if bound > 0
            ]
            idx, bound = x.rhs
            rhs = db.md.ColumnSimilarityClassifier(matches[idx], float(bound))
            v = db.md_verification.algorithms.Default()
            v.load_data(left_table=complete)
            v.execute(lhs=lhs, rhs=rhs, threads=1)
            highlights = v.get_highlights()
            positions = {int(i) for h in highlights for i in [h.left_record_id, h.right_record_id]}
            add(
                {
                    "tool": "Desbordante.HyMD",
                    "expression": str(x),
                    "lhs_bounds": list(x.lhs_bounds),
                    "rhs": [idx, bound],
                },
                [complete_ids[i] for i in positions],
                holds=v.md_holds(),
                violating_pairs=len(highlights),
                metric="normalized Levenshtein",
                automatic_merge=False,
            )
    else:
        raise ValueError(family)
    result = {
        "family": family,
        "entry": entry,
        "rows": len(frame),
        "complete_rows": len(complete),
        "discovery_rows": len(frame) if family == "C01" else len(train),
        "validation_rows": len(frame) if family == "C01" else len(complete),
        "excluded_missing_rows": 0 if family == "C01" else len(frame) - len(complete),
        "rules": rules,
        "violations": violations,
        "elapsed_seconds": time.perf_counter() - start,
        "status": "executed",
    }
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result
