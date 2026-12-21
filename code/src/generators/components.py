"""Candidate generation on the original dirty snapshot, in isolated workers."""
import contextlib
import json
import os
from pathlib import Path
import subprocess
import time
import pandas as pd

from relclean.validity import _valid, _missing
from relclean.selector import validate_candidate
from shared_rules import compile_constraints
from tools_adapter import save, sha

from . import HERE, PROJECT, child_env, timeout
from .authors import REPOS, checkout
from .runtime import java, postgres

MISSING = "__missing_v7__"


def python(name):
    path = Path(
        os.environ.get(
            "OMNICLEAN_" + name.upper(), PROJECT / ".envs" / name / "bin/python"
        )
    ).absolute()
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {name} interpreter at {path}. See code/TOOL_SETUP.md."
        )
    return path


def eligible_columns(frame, schema):
    return [
        c
        for c, s in schema["columns"].items()
        if (s.get("use_as_predictor", True) or s.get("impute", True))
        and any(_valid(v, s) for v in frame[c])
    ]


def _start(tool, frame, schema, out):
    out.mkdir(parents=True, exist_ok=False)
    frame.to_csv(out / "input.csv", index=False)
    cols = eligible_columns(frame, schema)
    rec = dict(
        tool=tool,
        source_group="author:" + tool,
        input_sha256=sha(frame),
        author_commit=REPOS[tool]["commit"],
        reference_read=False,
        read_scope=dict(columns=cols, training="all supplied rows and columns"),
        proposals=[],
        status="running",
    )
    return cols, rec


def _execute(cmd, out, env):
    with (out / "native.log").open("w") as log:
        proc = subprocess.run(
            cmd, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout()
        )
    if proc.returncode:
        raise RuntimeError(f"Exit {proc.returncode}, see {out / 'native.log'}")


def _encode(tool, frame, schema, cols):
    """Use categorical tokens for HoloClean and R factors. Preserve BClean strings."""
    native = frame[cols].copy()
    encoding, decoding = {}, {}
    for c in cols:
        spec = schema["columns"][c]
        if tool == "BClean" or (tool == "missForest" and spec["kind"] == "numeric"):
            native[c] = frame[c].map(lambda v: v if _valid(v, spec) else MISSING)
        else:
            valid = sorted({v for v in frame[c] if _valid(v, spec)})
            encoding[c] = {v: f"v{i:07d}" for i, v in enumerate(valid)}
            decoding[c] = {v: k for k, v in encoding[c].items()}
            native[c] = frame[c].map(lambda v: encoding[c].get(v, MISSING))
    return native, encoding, decoding


def component(tool, frame, schema, rules, detection, out):
    start = time.monotonic()
    frame = frame.reset_index(drop=True)
    cols, rec = _start(tool, frame, schema, out)
    env = child_env()
    repo = checkout(tool, env)
    native, encoding, decoding = _encode(tool, frame, schema, cols)
    inp, dest = out / "native_input.csv", out / "native_output.csv"
    native.to_csv(inp, index=False)
    save(out / "encoding.json", encoding)
    if tool == "missForest":
        types = out / "types.csv"
        pd.DataFrame(
            [dict(column=c, kind=schema["columns"][c]["kind"]) for c in cols]
        ).to_csv(types, index=False)
        cmd = [
            "Rscript",
            HERE / "missforest.R",
            repo / "R/missForest.R",
            inp,
            types,
            dest,
        ]
    elif tool == "BClean":
        spec = out / "schema.json"
        save(spec, {"columns": {c: schema["columns"][c] for c in cols}})
        cmd = [python("bclean"), HERE / "bclean_worker.py", repo, inp, spec, dest]
    elif tool == "HoloClean":
        constraints, audit = compile_constraints(rules, cols, encoding)
        save(out / "constraint_conversion.json", audit)
        text = out / "constraints.txt"
        text.write_text("\n".join(constraints) + "\n")
        suspects = [
            (int(x["row_index"]), x["column"])
            for x in detection["cells"]
            if x["column"] in cols
        ]
        request = out / "request.json"
        save(
            request,
            dict(
                input=str(inp),
                output=str(dest),
                constraints=str(text),
                constraints_count=len(constraints),
                suspects=suspects,
            ),
        )
        cmd = [python("holoclean"), HERE / "holoclean_worker.py", repo, request]
        rec["feature_mode"] = "original"
    else:
        raise ValueError(tool)
    with (postgres(env) if tool == "HoloClean" else contextlib.nullcontext()):
        _execute(cmd, out, env)
    raw = pd.read_csv(dest, dtype=str, keep_default_na=False)
    if "_tid_" in raw:
        raw = raw.sort_values("_tid_", key=lambda x: x.astype(int)).reset_index(
            drop=True
        )
        if raw["_tid_"].astype(int).tolist() != list(range(len(frame))):
            raise ValueError("HoloClean tuple identifiers changed")
    if len(raw) != len(frame) or not set(cols).issubset(raw.columns):
        raise ValueError(f"{tool} output schema or row count changed")
    inferred = None
    if tool == "HoloClean":
        inf = pd.read_csv(out / "inf_values_dom.csv", dtype=str, keep_default_na=False)
        inferred = {(int(x["_tid_"]), x["attribute"]) for x in inf.to_dict("records")}
    indexed = frame.set_index("__rid__")
    rejected = []
    # BClean uses the native column-major iteration order, the other tools row-major.
    locations = (
        ((i, c) for c in cols for i in frame.index)
        if tool == "BClean"
        else ((i, c) for i in frame.index for c in cols)
    )
    for i, c in locations:
        s = schema["columns"][c]
        old = frame.at[i, c]
        if not s.get("impute", True) or (tool == "missForest" and not _missing(old, s)):
            continue
        if inferred is not None and (i, c) not in inferred:
            continue
        value = raw.at[i, c]
        if tool == "BClean":
            if value in {MISSING, "A Null Cell"} or not _valid(value, s):
                continue
        elif c in decoding:
            if value not in decoding[c]:
                continue
            value = decoding[c][value]
        elif value in {MISSING, "NA", ""}:
            continue
        else:
            try:
                num = float(value)
                matches = [
                    v for v in frame[c].unique() if _valid(v, s) and float(v) == num
                ]
                value = sorted(matches)[0] if matches else format(num, ".15g")
            except ValueError:
                continue
        proposal = dict(
            row_id=str(frame.at[i, "__rid__"]),
            column=c,
            old_value=old,
            new_value=value,
            method=tool,
            source_group=rec["source_group"],
            snapshot_sha256=rec["input_sha256"],
        )
        if tool != "BClean":
            valid, reason = validate_candidate(proposal, indexed, schema, indexed=True)
            if not valid:
                rejected.append(dict(proposal, reason=reason))
                continue
        rec["proposals"].append(proposal)
    save(out / "rejected_schema.json", rejected)
    rec.update(
        status="executed",
        seconds=time.monotonic() - start,
        changes=sum(p["old_value"] != p["new_value"] for p in rec["proposals"]),
    )
    return rec


def horizon(frame, schema, rules, out):
    """Run Horizon's Graph algorithm 0 using shared ordinary FDs only."""
    import hashlib

    start = time.monotonic()
    cols, rec = _start("Horizon", frame, schema, out)
    fds = [
        r
        for batch in rules
        for r in batch["rules"]
        if r["family"] == "C03"
        and r.get("kind") == "fd"
        and set(r["lhs"] + [r["rhs"]]) <= set(cols)
    ]
    save(out / "rules.json", fds)
    digest = hashlib.sha256(
        json.dumps(fds, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    rec.update(
        author_algorithm=0,
        ordinary_fd_count=len(fds),
        active_fd_definitions_sha256=digest,
    )
    if not fds:
        rec.update(status="not_applicable", stop="no_shared_ordinary_fd", seconds=0.0)
        return rec
    env = child_env()
    repo = checkout("Horizon", env)
    java(out, repo)
    mapping = {
        c: {v: f"v{i:07d}" for i, v in enumerate(sorted(set(frame[c])))} for c in cols
    }
    dec = {c: {v: k for k, v in d.items()} for c, d in mapping.items()}
    native = frame[cols].copy()
    for c in cols:
        native[c] = native[c].map(mapping[c])
    native.to_csv(out / "native_input.csv", index=False)
    save(out / "encoding.json", mapping)
    (out / "fds.txt").write_text(
        "\n".join(
            ",".join(str(cols.index(c)) for c in r["lhs"])
            + " -> "
            + str(cols.index(r["rhs"]))
            for r in fds
        )
        + "\n"
    )
    cp = os.pathsep.join(
        map(str, (out / "env/horizon/classes", repo / "commons-collections4-4.3.jar"))
    )
    _execute(
        [
            "java",
            "-cp",
            cp,
            "Graph",
            out / "native_input.csv",
            out / "native_output",
            out / "fds.txt",
            "0",
        ],
        out,
        env,
    )
    raw = pd.read_csv(out / "native_output.a0.clean", dtype=str, keep_default_na=False)
    if len(raw) != len(frame) or list(raw) != cols:
        raise ValueError("Unexpected Horizon output shape")
    for c in cols:
        if not raw[c].isin(dec[c]).all():
            raise ValueError("Unknown Horizon token")
        raw[c] = raw[c].map(dec[c])
        if schema["columns"][c].get("impute", True):
            for i in frame.index[frame[c] != raw[c]]:
                rec["proposals"].append(
                    dict(
                        row_id=str(frame.at[i, schema["id_column"]]),
                        column=c,
                        old_value=str(frame.at[i, c]),
                        new_value=str(raw.at[i, c]),
                        source_group=rec["source_group"],
                        method="Horizon",
                        input_snapshot=rec["input_sha256"],
                        author_commit=rec["author_commit"],
                        active_fd_definitions_sha256=digest,
                    )
                )
    rec.update(status="executed", stop="complete", seconds=time.monotonic() - start)
    return rec
