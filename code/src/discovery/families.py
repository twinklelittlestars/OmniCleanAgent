"""Bounded real rule discovery and full scoped verification for the selected families.
All discovered constraints are statistical; public schema is separately authoritative.
"""
import itertools, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import desbordante as db
from .upstream import discover_pfd, semantic_rules
from patterns import pattern_match
from . import validators


def discover(frame, schema, entry, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    family = entry["rule_type"]
    cols = entry["columns"]
    p = entry["parameters"]
    clean = frame[cols].copy()
    valid = pd.Series(True, index=frame.index)
    for c in cols:
        valid &= ~clean[c].str.lower().isin(schema["columns"][c].get("missing_tokens", [""]))
    complete = clean.loc[valid].reset_index(drop=True)
    ids = frame.loc[valid, schema["id_column"]].tolist()
    train = complete.head(p["sample_rows"])
    rules = []
    violations = []
    capabilities = []

    def add(rule, positions, capability, **metrics):
        if family != "C03" and len(rules) >= p["max_rules"]:
            return
        rid = f"{family}:{len(rules)}"
        r = {"id": rid, "family": family, "hard": False, **rule, "verification": metrics}
        rules.append(r)
        touched = rule.get("output_columns", cols)
        for i in sorted(set(int(i) for i in positions)):
            for c in touched:
                violations.append(
                    {"row_id": ids[i], "column": c, "rule_id": rid, "kind": "rule_suspect"}
                )
        capabilities.append(capability)

    if family in {"C01", "C03", "C04", "C06", "C07"}:
        # Partition a fixed family budget between distinct declared subcapabilities.
        base_entry = json.loads(json.dumps(entry))
        if family in {"C01", "C06"}:
            base_entry["parameters"]["max_rules"] = max(1, p["max_rules"] // 2)
        result = validators.discover(frame, schema, base_entry, out / "base")
        rules.extend(result["rules"])
        violations.extend(result["violations"])
        capabilities.append(
            {
                "C01": "TDDA basic constraints",
                "C03": "FD/AFD",
                "C04": "CFD",
                "C06": "DC/approximate DC",
                "C07": "MD",
            }[family]
        )
    if family == "C01":
        from tdda.rexpy import extract

        for c in cols:
            values = train[c].astype(str).tolist()
            if not values:
                continue
            for pattern in extract(values):
                bad = ~complete[c].astype(str).str.match(pattern, na=False)
                add(
                    {
                        "tool": "TDDA.Rexpy",
                        "kind": "regex",
                        "column": c,
                        "pattern": pattern,
                        "output_columns": [c],
                    },
                    complete.index[bad],
                    "Rexpy formats",
                    full_rows=len(complete),
                )
    elif family == "C02":
        for rule in semantic_rules(complete, p["min_support"], p["max_rules"]):
            bad = complete[rule["column"]].isin(rule.pop("bad_values"))
            add(
                {
                    "tool": "AutoTest author pretrained SDC + original DataPrep validators",
                    **rule,
                    "output_columns": [rule["column"]],
                },
                complete.index[bad],
                "semantic domain / pretrained pattern",
                full_rows=len(complete),
            )
        # A value matching another column's validated domain is a possible move,
        # never proof that an entire column should be renamed or silently split.
        (out / "scope.json").write_text(
            json.dumps(
                {
                    "models_executed": ["author pyfunc SDC", "author pattern SDC"],
                    "neural_models_executed": False,
                    "structural_candidates": "not yet accepted",
                },
                indent=2,
            )
        )
    elif family == "C03":
        for r in discover_pfd(train, p["min_support"], p["max_error"], p["max_rules"]):
            applies = complete[r["lhs"][0]].map(
                lambda x: pattern_match(x, r["lhs_pattern"], r["lhs_mode"])
            )
            matches = complete[r["rhs"]].map(
                lambda x: pattern_match(x, r["rhs_pattern"], r["rhs_mode"])
            )
            support = int(applies.sum())
            error = float((applies & ~matches).sum() / max(1, support))
            if support >= p["min_support"] and error <= p["max_error"]:
                add(
                    {"tool": "author Pattern FD", "kind": "pfd", **r},
                    complete.index[applies & ~matches],
                    "partial-value FD",
                    support=support,
                    violation_fraction=error,
                    full_rows=len(complete),
                )
    elif family == "C05":
        algo = db.ucc.algorithms.PyroUCC()
        algo.load_data(table=train)
        algo.execute(error=p["max_error"], threads=1, seed=0)
        for r in sorted(algo.get_uccs(), key=str):
            columns = [cols[i] for i in r.indices]
            bad = complete.duplicated(columns, keep=False)
            n = len(complete)
            sizes = complete.groupby(columns, dropna=False).size()
            pair_error = float(sum(int(n) * (int(n) - 1) for n in sizes) / max(1, n * (n - 1)))
            add(
                {"tool": "Desbordante.PyroUCC", "kind": "ucc", "key_columns": columns},
                complete.index[bad],
                "exact/approximate UCC",
                pair_error=pair_error,
                accepted=pair_error <= p["max_error"],
                duplicate_rows=int(bad.sum()),
            )
    elif family == "C06":
        numeric = complete.apply(pd.to_numeric, errors="coerce")
        for a, b in itertools.combinations(cols, 2):
            scope = numeric[[a, b]].notna().all(axis=1)
            if int(scope.sum()) < p["min_support"]:
                continue
            for op in ["<=", ">=", "=="]:
                ok = {
                    "<=": numeric[a] <= numeric[b],
                    ">=": numeric[a] >= numeric[b],
                    "==": numeric[a] == numeric[b],
                }[op]
                error = float((scope & ~ok).sum() / scope.sum())
                if error <= p["max_error"]:
                    add(
                        {
                            "tool": "finite unary comparison enumeration",
                            "kind": "unary_comparison",
                            "lhs": a,
                            "rhs": b,
                            "operation": op,
                        },
                        complete.index[scope & ~ok],
                        "unary DC templates",
                        error=error,
                        scope_rows=int(scope.sum()),
                    )
    elif family == "C08":
        typed = complete.copy()
        for c in cols:
            n = pd.to_numeric(typed[c], errors="coerce")
            if n.notna().all():
                typed[c] = n
        exact = db.od.algorithms.Order()
        exact.load_data(table=typed.head(len(train)))
        exact.execute()
        for dependency in exact.get_list_ods()[: max(1, p["max_rules"] // 2)]:
            lhs = [cols[i] for i in dependency.lhs]
            rhs = [cols[i] for i in dependency.rhs]
            left = list(typed[lhs].itertuples(index=False, name=None))
            right = list(typed[rhs].itertuples(index=False, name=None))
            bad = set()
            pairs = 0
            for i, j in itertools.combinations(range(len(typed)), 2):
                if (left[i] <= left[j] and right[i] > right[j]) or (
                    left[j] <= left[i] and right[j] > right[i]
                ):
                    bad.update([i, j])
                    pairs += 1
            add(
                {"tool": "Desbordante.Order", "kind": "lexicographic_od", "lhs": lhs, "rhs": rhs},
                bad,
                "multi-column lexicographic OD",
                violating_pairs=pairs,
                holds=not bad,
                full_rows=len(typed),
            )
        # Canonical context hypotheses are finite and use actual column context;
        # unlike sorting CSV rows, this verifies ordered attribute values.
        for size in range(min(p["max_lhs"], max(0, len(cols) - 2)) + 1):
            for context in itertools.combinations(range(len(cols)), size):
                available = [i for i in range(len(cols)) if i not in context]
                for a, b in itertools.permutations(available, 2):
                    if len(rules) >= p["max_rules"]:
                        break
                    verifier = db.aod_verification.algorithms.Default()
                    verifier.load_data(table=typed)
                    verifier.execute(
                        oc_context=list(context),
                        oc_left_index=a,
                        oc_right_index=b,
                        left_ordering="ascending",
                    )
                    error = float(verifier.get_error())
                    if error <= p["max_error"]:
                        add(
                            {
                                "tool": "Desbordante approximate OD verifier + finite hypotheses",
                                "kind": "order_compatibility",
                                "lhs": [cols[a]],
                                "rhs": [cols[b]],
                                "context": [cols[i] for i in context],
                            },
                            verifier.get_removal_set(),
                            "exact/approximate contextual OD",
                            error=error,
                            full_rows=len(typed),
                        )
    elif family == "C09":
        from mlxtend.frequent_patterns import fpgrowth, association_rules

        encoded_source = complete.copy()
        bins = {}
        for c in cols:
            if schema["columns"][c]["kind"] == "numeric":
                numeric = pd.to_numeric(complete[c], errors="coerce")
                if numeric.notna().all() and numeric.nunique() > 1:
                    b, edges = pd.qcut(
                        numeric, q=min(4, numeric.nunique()), retbins=True, duplicates="drop"
                    )
                    encoded_source[c] = b.astype(str)
                    bins[c] = edges.tolist()
        encoded = pd.get_dummies(encoded_source, prefix_sep="::").astype(bool)
        frequent = fpgrowth(
            encoded,
            min_support=min(1, p["min_support"] / max(1, len(complete))),
            use_colnames=True,
            max_len=p["max_lhs"] + 1,
        )
        if len(frequent):
            ars = association_rules(
                frequent, metric="confidence", min_threshold=p["min_confidence"]
            ).sort_values(["confidence", "support"], ascending=False)
            for _, r in ars.iterrows():
                if len(r.consequents) != 1:
                    continue
                lhs = sorted(r.antecedents)
                rhs = next(iter(r.consequents))
                bad = encoded[lhs].all(axis=1) & ~encoded[rhs]
                add(
                    {
                        "tool": "mlxtend.fpgrowth",
                        "kind": "association",
                        "antecedents": lhs,
                        "consequent": rhs,
                        "numeric_bins": bins,
                    },
                    complete.index[bad],
                    "categorical/numeric-binned association",
                    support=float(r.support),
                    confidence=float(r.confidence),
                    full_rows=len(complete),
                )
                if len(rules) >= p["max_rules"]:
                    break
    # One shared accepted-rule budget. Unused subcapability slots cannot vanish.
    if family == "C03":
        from collections import defaultdict, deque

        buckets = defaultdict(lambda: defaultdict(deque))
        for rule in rules:
            buckets[rule["rhs"]]["pfd" if rule.get("kind") == "pfd" else "fd"].append(rule)
        selected = []
        turns = defaultdict(int)
        while len(selected) < p["max_rules"] and any(
            q for b in buckets.values() for q in b.values()
        ):
            for target in cols:
                if len(selected) >= p["max_rules"]:
                    break
                b = buckets[target]
                preferred = "fd" if turns[target] % 2 == 0 else "pfd"
                other = "pfd" if preferred == "fd" else "fd"
                q = b[preferred] if b[preferred] else b[other]
                if q:
                    selected.append(q.popleft())
                    turns[target] += 1
        mapping = {r["id"]: f"C03:{i}" for i, r in enumerate(selected)}
        (out / "shared_budget.json").write_text(
            json.dumps(
                {
                    "budget": p["max_rules"],
                    "eligible": len(rules),
                    "selected": len(selected),
                    "policy": "RHS round-robin; alternate available subcapability; unused slots flow back",
                    "by_rhs": {c: sum(r["rhs"] == c for r in selected) for c in cols},
                    "subtypes": {
                        "fd": sum(r.get("kind") != "pfd" for r in selected),
                        "pfd": sum(r.get("kind") == "pfd" for r in selected),
                    },
                },
                indent=2,
            )
        )
        violations = [
            {**v, "rule_id": mapping[v["rule_id"]]} for v in violations if v["rule_id"] in mapping
        ]
        rules = [{**r, "id": mapping[r["id"]]} for r in selected]
    from rule_scope import columns as participating_columns

    scopes = {r["id"]: participating_columns(r, cols) for r in rules}
    before_scope = len(violations)
    violations = [v for v in violations if v["column"] in scopes[v["rule_id"]]]
    for r in rules:
        r["participating_columns"] = scopes[r["id"]]
    (out / "location_scope.json").write_text(
        json.dumps(
            {
                "before": before_scope,
                "after": len(violations),
                "removed_nonparticipating": before_scope - len(violations),
                "scopes": scopes,
            },
            indent=2,
        )
    )
    result = {
        "family": family,
        "entry": entry,
        "rules": rules,
        "violations": violations,
        "status": "executed",
        "capabilities_executed": sorted(set(capabilities)),
        "rows": len(frame),
        "complete_rows": len(complete),
        "discovery_rows": len(train),
        "validation_rows": len(complete),
        "excluded_missing_or_invalid_rows": len(frame) - len(complete),
        "elapsed_seconds": time.perf_counter() - start,
    }
    (out / "result.json").write_text(
        json.dumps(
            result, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else list(x)
        )
        + "\n"
    )
    return result
