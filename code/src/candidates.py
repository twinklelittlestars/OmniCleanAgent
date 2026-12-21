"""Frozen donors, live target reads, deferred routes. Never accepts a reference."""
from pathlib import Path
from collections import Counter
import sys, hashlib
import numpy as np
import pandas as pd

ROOT = __import__("store").ROOT

from neighbors import impute_mixed_knn
from relclean.selector import validate_candidate
from autonomous import Route, HardConstraint
from patterns import pattern_match


class Factory:
    def __init__(self, dirty, schema, results, tools=None):
        self.dirty = dirty
        self.schema = schema
        self.results = results
        self.indexed = dirty.set_index("__rid__")
        self.tools = tools or ["impute_mixed_knn", "verified_rule_repairs"]
        self.snapshot = hashlib.sha256(dirty.to_csv(index=False).encode()).hexdigest()
        self.values = {
            (str(row), col): str(v)
            for row, series in self.indexed.iterrows()
            for col, v in series.items()
        }
        self.detected = {
            (str(v["row_id"]), v["column"]) for result in results for v in result["violations"]
        }
        self.base = []
        self.routes = []
        self.audit = []
        for cell, value in self.values.items():
            if not self.valid(cell, value):
                self.detected.add(cell)
        for tool in self.tools:
            if tool == "verified_rule_repairs":
                continue
            result = impute_mixed_knn(dirty, schema, seed=0)
            self.audit.append(
                {
                    "tool": tool,
                    "proposals": len(result.proposals),
                    "snapshot": self.snapshot,
                    "diagnostics": result.diagnostics,
                }
            )
            for p in result.proposals:
                if p.get("evidence", {}).get("selected") is False:
                    continue
                cell = (str(p["row_id"]), p["column"])
                if p["new_value"] != p["old_value"]:
                    self.detected.add(cell)
                self.base.append(p)
        if "verified_rule_repairs" in self.tools:
            self.rule_routes()
        for p in self.base:
            cell = (str(p["row_id"]), p["column"])
            if cell not in self.detected:
                continue
            self.routes.append(
                Route(
                    p["method"],
                    cell,
                    p["source_group"],
                    (),
                    lambda _, v=p["new_value"]: v,
                    {"snapshot_sha256": self.snapshot, "evidence": p.get("evidence", {})},
                )
            )
        self.constraints = self.build_public_constraints()
        # Empty tasks remain visible and blocked; they are not silently discarded.
        routed = {r.target for r in self.routes}
        for cell in sorted(self.detected - routed):
            self.routes.append(
                Route("no_candidate", cell, "no_support", (), lambda _: None, {"detected": True})
            )

    def valid(self, cell, value):
        row, col = cell
        p = {
            "row_id": row,
            "column": col,
            "old_value": str(self.indexed.at[row, col]),
            "new_value": str(value),
            "method": "schema",
            "source_group": "schema",
        }
        return validate_candidate(p, self.indexed, self.schema, indexed=True)[0]

    def add(self, name, row, rhs, inputs, produce, rule, *, fixed_donor=None):
        cell = (str(row), rhs)
        refs = tuple((str(row), c) for c in inputs)
        observed = {c: self.values[c] for c in refs}
        available = all(self.valid(c, v) for c, v in observed.items())
        try:
            value = produce(observed) if available else None
        except (ValueError, TypeError, ZeroDivisionError):
            value = None
        if cell not in self.detected and (value is None or str(value) == self.values[cell]):
            return
        self.detected.add(cell)
        self.routes.append(
            Route(
                name,
                cell,
                "dirty_relational_rules",
                refs,
                produce,
                {"rule_id": rule["id"], "snapshot_sha256": self.snapshot},
            )
        )

        if fixed_donor is not None:
            # The PFD producer returns this single complete donor or abstains.
            # Keep the live determinant and version guard. Only bound the index.
            from finite_domains import CONTRACT
            import hashlib, json

            assert name == "verified_pfd_donor" and isinstance(fixed_donor, str)
            payload = dict(
                target=list(cell),
                method=name,
                source_group="dirty_relational_rules",
                value=fixed_donor,
                snapshot_sha256=self.snapshot,
            )
            digest = hashlib.sha256(
                json.dumps(
                    payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ).encode()
            ).hexdigest()
            self.routes[-1].provenance.update(
                finite_output_values=[fixed_donor],
                finite_output_contract=CONTRACT,
                finite_output_receipt={**payload, "sha256": digest},
            )

    def rule_routes(self):
        for result in self.results:
            for r in result["rules"]:
                family = r["family"]
                kind = r.get("kind")
                if family == "C03" and kind != "pfd" or family == "C04":
                    lhs = r["lhs"] if family == "C03" else [c for c, v in r["lhs"]]
                    rhs = r["rhs"] if family == "C03" else r["rhs"][0]
                    filtered = self.dirty
                    if family == "C04":
                        for c, v in r["lhs"]:
                            if v is not None:
                                filtered = filtered[filtered[c] == v]
                    mapping = {}
                    for k, group in filtered.groupby(lhs, dropna=False):
                        k = k if isinstance(k, tuple) else (k,)
                        group = group[
                            group.apply(
                                lambda row: all(
                                    self.valid((str(row["__rid__"]), c), str(row[c]))
                                    for c in lhs + [rhs]
                                ),
                                axis=1,
                            )
                        ]
                        counts = group[rhs].value_counts()
                        if (
                            len(counts)
                            and counts.iloc[0] >= 3
                            and counts.iloc[0] / len(group) >= 0.9
                            and (len(counts) < 2 or counts.iloc[0] > counts.iloc[1])
                        ):
                            mapping[k] = str(counts.index[0])
                    for row in self.indexed.index:
                        refs = tuple((str(row), c) for c in lhs)

                        def produce(values, refs=refs, mapping=mapping):
                            return mapping.get(tuple(values[c] for c in refs))

                        self.add(
                            "verified_fd" if family == "C03" else "verified_cfd",
                            row,
                            rhs,
                            lhs,
                            produce,
                            r,
                        )
                elif kind == "pfd":
                    a = r["lhs"][0]
                    rhs = r["rhs"]
                    good = self.dirty[
                        self.dirty[a].map(
                            lambda v: pattern_match(v, r["lhs_pattern"], r["lhs_mode"])
                        )
                        & self.dirty[rhs].map(
                            lambda v: pattern_match(v, r["rhs_pattern"], r["rhs_mode"])
                        )
                    ]
                    counts = good[rhs].value_counts()
                    # A partial value dependency alone never fabricates a complete value.
                    if len(counts) != 1 or counts.iloc[0] < 3:
                        continue
                    value = str(counts.index[0])
                    for row in self.indexed.index:
                        ref = (str(row), a)

                        def produce(values, ref=ref, r=r, value=value):
                            return (
                                value
                                if pattern_match(values[ref], r["lhs_pattern"], r["lhs_mode"])
                                else None
                            )

                        self.add("verified_pfd_donor", row, rhs, [a], produce, r, fixed_donor=value)
                elif family == "C09":
                    lhs = [x.split("::", 1) for x in r["antecedents"]]
                    rhs, value = r["consequent"].split("::", 1)
                    if rhs in r.get("numeric_bins", {}):
                        continue  # intervals are not exact repair values
                    if any(c in r.get("numeric_bins", {}) for c, v in lhs):
                        continue
                    for row in self.indexed.index:
                        req = [((str(row), c), v) for c, v in lhs]

                        def produce(values, req=req, value=value):
                            return value if all(values[c] == v for c, v in req) else None

                        self.add("verified_association", row, rhs, [c for c, v in lhs], produce, r)


    def public_constraints(self):
        return self.constraints

    def build_public_constraints(self):
        constraints = []
        # Only explicit, versioned public metadata; never learned statistics.
        for definition in self.schema.get("hard_formulas", []):
            lhs = definition["inputs"]
            rhs = definition["output"]
            op = definition["operation"]
            if op not in {"identity", "+", "-", "*", "/"}:
                raise ValueError("Unsupported public formula")
            for row in self.indexed.index:
                target = (str(row), rhs)
                refs = tuple((str(row), c) for c in lhs)

                def compute(values, refs=refs, op=op):
                    a = float(values[refs[0]])
                    if op == "identity":
                        return a
                    b = float(values[refs[1]])
                    return (
                        a + b
                        if op == "+"
                        else a - b
                        if op == "-"
                        else a * b
                        if op == "*"
                        else a / b
                    )

                def predicate(
                    values, target=target, compute=compute, tol=definition.get("tolerance", 1e-9)
                ):
                    try:
                        return abs(float(values[target]) - compute(values)) <= tol
                    except (ValueError, ZeroDivisionError):
                        return False

                constraints.append(
                    HardConstraint(
                        definition["id"],
                        target,
                        refs,
                        predicate,
                        {"authority": "public_schema", "definition": definition},
                    )
                )
                if target in self.detected:

                    def produce(values, compute=compute):
                        return format(compute(values), ".12g")

                    self.routes.append(
                        Route(
                            definition["id"],
                            target,
                            "public:" + definition["id"],
                            refs,
                            produce,
                            {"authority": "public_schema", "definition": definition},
                        )
                    )
        return constraints
