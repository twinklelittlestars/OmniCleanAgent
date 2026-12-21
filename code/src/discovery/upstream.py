"""Pattern FD discovery and AutoTest semantic checks from verified upstream sources."""
import ast, types, zipfile, re
import numpy as np
import pandas as pd
from .assets import DIGEST, PFD, SDC, ROOT, WHEEL, verify


def pfd_model():
    path = verify(PFD)
    module = types.ModuleType("pfd")
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


def discover_pfd(frame, min_support, max_error, max_rules):
    m = pfd_model()
    frame = frame.reset_index(drop=True)
    details = m.tokens_vs_ngrams_df(frame, m.get_df_details(frame))
    grams, cols, details = m.create_gms_dict_tab(frame, details)
    rev = m.create_rev_gms_dict_tab(frame, details, cols)
    result = []
    for a in cols:
        for b in cols:
            if a == b:
                continue
            tps, _ = m.pfd_discovery(
                {0: grams[a]},
                {0: grams[b]},
                {0: rev[b]},
                frame.iloc[:, b],
                {"confidence_K": min_support, "allowed_noise_delta": 100 * max_error},
            )
            for pattern, positions in tps:
                result.append(
                    {
                        "lhs": [frame.columns[a]],
                        "rhs": frame.columns[b],
                        "lhs_pattern": pattern[0],
                        "rhs_pattern": pattern[1],
                        "lhs_mode": details[a]["tg_vs_ng"],
                        "rhs_mode": details[b]["tg_vs_ng"],
                        "discovery_support": len(positions),
                    }
                )
                if len(result) >= max_rules:
                    return result
    return result


def _extract(source, names, namespace):
    tree = ast.parse(source)
    nodes = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in names for t in node.targets
        ):
            nodes.append(node)
    code = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *nodes,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(code), "archived_author_function", "exec"), namespace)


_SEMANTICS = None


def semantic_functions():
    global _SEMANTICS
    if _SEMANTICS:
        return _SEMANTICS
    from urllib.parse import unquote

    for name in DIGEST:
        if name.startswith(SDC):
            verify(name)
    z = zipfile.ZipFile(verify(WHEEL))
    ns = {"re": re, "np": np, "pd": pd, "unquote": unquote}
    _extract(z.read("dataprep/clean/utils.py").decode(), {"NULL_VALUES"}, ns)
    for filename, names in [
        (
            "clean_email.py",
            {"USER_REGEX", "DOMAIN_REGEX", "DOMAIN_WHITELIST", "_check_email", "validate_email"},
        ),
        ("clean_url.py", {"VALID_URL_REGEX", "_check_url", "validate_url"}),
    ]:
        _extract(z.read("dataprep/clean/" + filename).decode(), names, ns)
    # Date utility is standalone except for the archived NULL_VALUES constant.
    tree = ast.parse(z.read("dataprep/clean/clean_date_utils.py").decode())
    tree.body = [x for x in tree.body if not isinstance(x, ast.ImportFrom) or x.level == 0]
    date_ns = dict(ns)
    exec(compile(tree, "dataprep_clean_date_utils", "exec"), date_ns)
    ns["check_date"] = date_ns["check_date"]
    _extract(z.read("dataprep/clean/clean_date.py").decode(), {"validate_date"}, ns)
    z.close()
    clean = types.SimpleNamespace(
        **{n: ns[n] for n in ["validate_email", "validate_url", "validate_date"]}
    )
    check_ns = {"clean": clean}
    base = ROOT / SDC
    _extract((base / "check/pyfunc_check.py").read_text(), {"get_all_outliers"}, check_ns)
    pattern_ns = {"re": __import__("regex")}
    _extract((base / "util/pattern_utils.py").read_text(), {"pattern_matching_ratio"}, pattern_ns)
    _extract((base / "check/pattern_check.py").read_text(), {"get_all_outliers"}, pattern_ns)
    _SEMANTICS = (clean, check_ns["get_all_outliers"], pattern_ns)
    return _SEMANTICS


def semantic_rules(frame, min_support, max_rules):
    clean, check, patterns = semantic_functions()
    base = ROOT / SDC
    selected = pd.read_csv(base / "results/SDC/tablib_selected_sdc.csv", sep="\t")
    output = []
    seen = set()
    for item in selected.SDC:
        pre, constraint, effect, error, contingency = ast.literal_eval(item)
        if pre[0] not in {"pyfunc", "pattern"}:
            continue
        for col in frame:
            values = frame[col].drop_duplicates().tolist()
            if len(frame) < min_support:
                continue
            if pre[0] == "pyfunc":
                domain = pre[1]
                threshold = pre[2]
                bad = check(values, domain)
                ratio = 1 - len(bad) / max(1, len(values))
                key = (col, domain)
                definition = {"kind": "semantic", "domain": domain}
            else:
                threshold = pre[4]
                ratio = patterns["pattern_matching_ratio"](values, pre[3])
                bad = patterns["get_all_outliers"](values, pre[3])
                key = (col, pre[3])
                definition = {"kind": "pattern", "pattern": pre[3]}
            if ratio < threshold or key in seen:
                continue
            seen.add(key)
            output.append(
                {
                    "column": col,
                    "pretrained_precondition": pre,
                    "training_error": float(error),
                    "matching_ratio": ratio,
                    "bad_values": list(bad),
                    **definition,
                }
            )
            if len(output) >= max_rules:
                return output
    return output
