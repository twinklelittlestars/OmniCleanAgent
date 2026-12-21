"""Replay frozen rule definitions; statistical failures are audits, not truth."""
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from patterns import pattern_match


class Monitor:
    def __init__(self, results, schema, log=None):
        self.results = results
        self.schema = schema
        self.log = log
        self.events = []
        self.models = {}

    def trial(self, values, cell, value, full=False):
        rows = {}
        for (row, c), v in values.items():
            rows.setdefault(row, {})[c] = v
        before = pd.DataFrame.from_dict(rows, orient="index")
        after = before.copy()
        after.at[cell[0], cell[1]] = value
        checks = []
        for result in self.results:
            cols = result["entry"]["columns"]
            if not full and cell[1] not in cols:
                continue
            for rule in result["rules"]:
                a = self.count(before, rule, cols, None if full else cell[0])
                b = self.count(after, rule, cols, None if full else cell[0])
                checks.append({"rule_id": rule["id"], "before": a, "after": b, "hard": False})
        record = {"cell": list(cell), "scope": "full" if full else "incident", "checks": checks}
        self.events.append(record)
        if self.log:
            with open(self.log, "a") as stream:
                stream.write(json.dumps(record) + "\n")
        return checks

    def scope(self, frame, cols):
        valid = pd.Series(True, index=frame.index)
        for c in cols:
            valid &= (
                ~frame[c].str.lower().isin(self.schema["columns"][c].get("missing_tokens", [""]))
            )
        return frame.loc[valid, list(cols)]

    def count(self, frame, r, cols, row=None):
        f = self.scope(frame, cols)
        target = f if row is None else f.loc[[row]] if row in f.index else f.iloc[:0]
        if not len(target):
            return 0
        kind = r.get("kind")
        family = r["family"]
        count = 0
        if family == "C06" and kind != "unary_comparison":
            from dc_verification import locate

            return locate(f, r["expression"], incident_row=row)[1]
        if family == "C01":
            c = r.get("column")
            if kind == "regex":
                return int((~target[c].str.match(r["pattern"])).sum())
            # Replay learned field constraints without promoting them to hard bounds.
            d = r.get("observed_constraints", {})
            mask = pd.Series(False, index=target.index)
            if "min_length" in d:
                mask |= target[c].str.len() < d["min_length"]
            if "max_length" in d:
                mask |= target[c].str.len() > d["max_length"]
            if "allowed_values" in d:
                mask |= ~target[c].isin(d["allowed_values"])
            if self.schema["columns"][c]["kind"] == "numeric":
                mask |= pd.to_numeric(target[c], errors="coerce").isna()
            return int(mask.sum())
        if family == "C02":
            c = r["column"]
            if kind == "pattern":
                return int((~target[c].str.match(r["pattern"])).sum())
            raise ValueError("No semantic-domain instances in the four plans")
        if kind == "pfd":
            a = target[r["lhs"][0]].map(lambda v: pattern_match(v, r["lhs_pattern"], r["lhs_mode"]))
            b = target[r["rhs"]].map(lambda v: pattern_match(v, r["rhs_pattern"], r["rhs_mode"]))
            return int((a & ~b).sum())
        if family == "C04" and r["rhs"][1] is not None:
            applicable = pd.Series(True, index=target.index)
            for c, v in r["lhs"]:
                if v is not None:
                    applicable &= target[c] == v
            c, value = r["rhs"]
            return int((applicable & (target[c] != value)).sum())
        if (
            family in {"C03", "C04", "C05", "C07", "C08"}
            or family == "C06"
            and kind != "unary_comparison"
        ):
            # Count incident violating ordered pairs; full scan uses the same predicate.
            for index, left in target.iterrows():
                mask = pd.Series(False, index=f.index)
                if family == "C03":
                    mask = pd.Series(True, index=f.index)
                    for c in r["lhs"]:
                        mask &= f[c] == left[c]
                    mask &= f[r["rhs"]] != left[r["rhs"]]
                elif family == "C04":
                    mask = pd.Series(True, index=f.index)
                    applicable = True
                    for c, v in r["lhs"]:
                        if v is not None:
                            applicable &= left[c] == v
                            mask &= f[c] == v
                        else:
                            mask &= f[c] == left[c]
                    if not applicable:
                        continue
                    c, v = r["rhs"]
                    mask &= f[c] != left[c] if v is None else (f[c] != v) | (left[c] != v)
                elif family == "C05":
                    mask = pd.Series(True, index=f.index)
                    for c in r["key_columns"]:
                        mask &= f[c] == left[c]
                    mask.loc[index] = False
                elif family == "C07":
                    mask = pd.Series(True, index=f.index)
                    for i, b in enumerate(r["lhs_bounds"]):
                        if b > 0:
                            mask &= f[cols[i]].map(
                                lambda v: Levenshtein.normalized_similarity(left[cols[i]], v) >= b
                            )
                    i, b = r["rhs"]
                    mask &= f[cols[i]].map(
                        lambda v: Levenshtein.normalized_similarity(left[cols[i]], v) < b
                    )
                elif family == "C08":
                    typed = f.copy()
                    for c in set(r["lhs"] + r["rhs"]):
                        numeric = pd.to_numeric(typed[c], errors="coerce")
                        if numeric.notna().all():
                            typed[c] = numeric
                    left_values = list(typed[r["lhs"]].itertuples(index=False, name=None))
                    right_values = list(typed[r["rhs"]].itertuples(index=False, name=None))
                    a = tuple(typed.loc[index, r["lhs"]])
                    b = tuple(typed.loc[index, r["rhs"]])
                    if kind == "lexicographic_od":
                        mask = pd.Series(
                            [
                                (a <= x and b > y) or (x <= a and y > b)
                                for x, y in zip(left_values, right_values)
                            ],
                            index=f.index,
                        )
                    else:
                        mask = pd.Series(
                            [
                                (a < x and b > y) or (x < a and y > b)
                                for x, y in zip(left_values, right_values)
                            ],
                            index=f.index,
                        )
                    for c in r.get("context", []):
                        mask &= f[c] == left[c]
                else:
                    expression = r["expression"]
                    terms = re.findall(
                        r"([ts])\.([^\s]+)\s*(==|!=|<=|>=|<|>)\s*([ts])\.([^\s}]+)", expression
                    )
                    if not terms:
                        raise ValueError("Unsupported DC expression: " + expression)
                    mask = pd.Series(True, index=f.index)
                    for side, a, op, other, b in terms:
                        av = left[a] if side == "t" else f[a]
                        bv = left[b] if other == "t" else f[b]
                        if op in {"<", ">", "<=", ">="}:
                            try:
                                av = (
                                    float(av)
                                    if isinstance(av, str)
                                    else pd.to_numeric(av, errors="raise")
                                )
                                bv = (
                                    float(bv)
                                    if isinstance(bv, str)
                                    else pd.to_numeric(bv, errors="raise")
                                )
                            except ValueError:
                                pass
                        predicate = (
                            av == bv
                            if op == "=="
                            else av != bv
                            if op == "!="
                            else av < bv
                            if op == "<"
                            else av > bv
                            if op == ">"
                            else av <= bv
                            if op == "<="
                            else av >= bv
                        )
                        mask &= predicate
                    mask.loc[index] = False
                count += int(mask.sum())
            return count if row is None else 2 * count
        if family == "C06":
            a = pd.to_numeric(target[r["lhs"]], errors="coerce")
            b = pd.to_numeric(target[r["rhs"]], errors="coerce")
            ok = a <= b if r["operation"] == "<=" else a >= b if r["operation"] == ">=" else a == b
            return int((a.notna() & b.notna() & ~ok).sum())
        if family == "C09":

            def matches(item):
                c, value = item.split("::", 1)
                if c in r.get("numeric_bins", {}):
                    n = pd.to_numeric(target[c], errors="coerce")
                    edges = r["numeric_bins"][c]
                    return pd.cut(n, edges, include_lowest=True).astype(str) == value
                return target[c] == value

            ok = pd.Series(True, index=target.index)
            for item in r["antecedents"]:
                ok &= matches(item)
            return int((ok & ~matches(r["consequent"])).sum())
        raise ValueError("Unimplemented replay " + r["id"])
