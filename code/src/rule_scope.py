"""Columns actually participating in each registered rule; no new rule families."""
import json, re


def columns(rule, family_columns):
    family = rule["family"]
    kind = rule.get("kind")
    if family in {"C01", "C02"}:
        return [rule["column"]]
    if family == "C03":
        return list(dict.fromkeys(rule["lhs"] + [rule["rhs"]]))
    if family == "C04":
        return list(dict.fromkeys([c for c, v in rule["lhs"]] + [rule["rhs"][0]]))
    if family == "C05":
        return list(rule["key_columns"])
    if family == "C06":
        if kind == "unary_comparison":
            return [rule["lhs"], rule["rhs"]]
        return list(dict.fromkeys(re.findall(r"[ts]\.([^\s{}]+)", rule["expression"])))
    if family == "C07":
        return list(
            dict.fromkeys(
                [family_columns[i] for i, b in enumerate(rule["lhs_bounds"]) if b > 0]
                + [family_columns[rule["rhs"][0]]]
            )
        )
    if family == "C08":
        return list(dict.fromkeys(rule["lhs"] + rule["rhs"] + rule.get("context", [])))
    if family == "C09":
        return list(
            dict.fromkeys([x.split("::", 1)[0] for x in rule["antecedents"] + [rule["consequent"]]])
        )
    raise ValueError("Unknown registered family " + family)
