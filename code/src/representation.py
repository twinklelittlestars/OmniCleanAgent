"""One common missing-token export convention, learned only from shared20.

No candidate/source accuracy, model confidence, score or S/U is used. Native
outputs remain untouched. The convention is applied identically after every
method and is reported separately from the raw native track.
"""
import argparse
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

try:
    from .label_guard import DATASETS, install_guard
except ImportError:
    from label_guard import DATASETS, install_guard

POLICY = {
    "version": "v28-shared20-missing-representation-1",
    "source": "same public 20 author-training labels; no additional labels",
    "interpretation": "schema/export convention, not source-accuracy calibration",
    "all_observed_targets_must_be_schema_missing": True,
    "exact_target_representations_required": 1,
    "minimum_distinct_dirty_entities": 2,
    "identity_mapping_allowed": False,
    "nonmissing_fill_mapping_allowed": False,
    "threshold_search": False,
}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _integrity(model):
    return hashlib.sha256(
        _canonical({k: v for k, v in model.items() if k != "model_sha256"})
    ).hexdigest()


def _read_csv(path):
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        rows = list(reader)
    return columns, rows


def _missing(value, spec):
    return str(value).strip().casefold() in {
        str(v).strip().casefold() for v in spec.get("missing_tokens", [""])
    }


def build(root, dataset, out):
    """Build and seal a shared20-only convention; returns the saved model dict."""
    start = time.monotonic()
    root, out = Path(root).resolve(), Path(out).resolve()
    if dataset not in DATASETS:
        raise ValueError("unregistered dataset")
    out.mkdir(parents=True, exist_ok=True)
    guard = install_guard(root, out / "label_read_receipt.json")
    data = root / "data/v16_shared20" / dataset
    paths = {k: data / k for k in ("dirty.csv", "dev_labels.csv", "schema.json", "split.json")}
    columns, dirty = _read_csv(paths["dirty.csv"])
    label_columns, labels = _read_csv(paths["dev_labels.csv"])
    schema = json.loads(paths["schema.json"].read_text())
    split = json.loads(paths["split.json"].read_text())
    rid, group = schema["id_column"], split["group_column"]
    byid = {r[rid]: r for r in dirty}
    ids = [r[rid] for r in labels]
    if len(byid) != len(dirty) or len(ids) != 20 or len(set(ids)) != 20:
        raise ValueError(
            "dirty ids must be unique and public label set must contain exactly 20 unique rows"
        )
    if (
        label_columns != columns
        or not set(ids) <= set(split["dev_rids"])
        or set(ids) & set(split["test_rids"])
    ):
        raise ValueError("public-label schema or development/test partition mismatch")
    if not set(ids) <= set(byid) or group not in columns:
        raise ValueError("missing dirty row or entity key")
    counts, entities = defaultdict(Counter), defaultdict(set)
    for row in labels:
        raw = byid[row[rid]]
        for col, spec in schema["columns"].items():
            if not spec.get("impute", True) or not _missing(raw[col], spec):
                continue
            key = (col, raw[col])
            counts[key][row[col]] += 1
            # Empty entity keys are not independent entity evidence.
            if not _missing(raw[group], schema["columns"].get(group, {})):
                entities[key].add(raw[group])
    mappings, observations = [], []
    for (col, raw), targets in sorted(counts.items()):
        all_missing = all(_missing(v, schema["columns"][col]) for v in targets)
        unanimous = len(targets) == 1
        target = next(iter(targets)) if unanimous and all_missing else None
        reasons = []
        if not all_missing:
            reasons.append("observed_nonmissing_target")
        if not unanimous:
            reasons.append("contradictory_target_representations")
        if len(entities[col, raw]) < 2:
            reasons.append("fewer_than_two_independent_entities")
        if target == raw:
            reasons.append("identity_representation")
        info = {
            "column": col,
            "from": raw,
            "observations": sum(targets.values()),
            "distinct_entities": len(entities[col, raw]),
            "distinct_targets": len(targets),
            "all_targets_schema_missing": all_missing,
            "accepted": not reasons,
            "reason": reasons,
        }
        if target is not None:
            info["to"] = target
        observations.append(info)
        if not reasons:
            mappings.append(
                {
                    "column": col,
                    "from": raw,
                    "to": target,
                    "observations": sum(targets.values()),
                    "distinct_entities": len(entities[col, raw]),
                }
            )
    files = {k: {"path": str(v), "sha256": _sha(v)} for k, v in paths.items()}
    model = {
        "dataset": dataset,
        "policy": POLICY,
        "id_column": rid,
        "columns": columns,
        "schema": schema,
        "mappings": mappings,
        "observations": observations,
        "information_ledger": {
            "public_label_rows": 20,
            "public_label_rids": sorted(ids),
            "public_label_entities": len({byid[x][group] for x in ids}),
            "entity_column": group,
            "additional_development_labels": 0,
            "test_reference_labels": 0,
            "source_accuracy_labels": 0,
            "in_sample_source_accuracy_estimation": False,
        },
        "input_files": files,
        "build_seconds": time.monotonic() - start,
    }
    model["model_sha256"] = _integrity(model)
    (out / "model.json").write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n")
    (out / "seal.json").write_text(
        json.dumps(
            {
                "sealed_before_scoring": True,
                "model_file_sha256": _sha(out / "model.json"),
                "model_content_sha256": model["model_sha256"],
                "code_sha256": _sha(Path(__file__)),
                "reference_read": False,
            },
            indent=2,
        )
        + "\n"
    )
    guard.flush()
    return model


def _validate_model(model):
    if model.get("policy") != POLICY or model.get("model_sha256") != _integrity(model):
        raise ValueError("representation policy or model integrity mismatch")
    ledger = model["information_ledger"]
    if (
        ledger["public_label_rows"] != 20
        or len(set(ledger["public_label_rids"])) != 20
        or ledger["additional_development_labels"]
        or ledger["test_reference_labels"]
        or ledger["source_accuracy_labels"]
    ):
        raise ValueError("model exceeds the fixed shared20 information budget")
    keys = set()
    for row in model["mappings"]:
        col, a, b = row["column"], row["from"], row["to"]
        spec = model["schema"]["columns"][col]
        if (
            (col, a) in keys
            or not spec.get("impute", True)
            or a == b
            or not _missing(a, spec)
            or not _missing(b, spec)
            or row["distinct_entities"] < 2
        ):
            raise ValueError("invalid missing-representation mapping")
        keys.add((col, a))


def load(model_path, root=None, dataset=None):
    """Load the sealed model, optionally validating public dirty/schema hashes.

    This does not reopen any labels. The saved ledger carries its 20-row cost.
    """
    path = Path(model_path)
    model = json.loads(path.read_text())
    _validate_model(model)
    seal_path = path.parent / "seal.json"
    seal = json.loads(seal_path.read_text())
    if seal["model_file_sha256"] != _sha(path) or not seal["sealed_before_scoring"]:
        raise ValueError("model seal mismatch")
    if dataset is not None and model["dataset"] != dataset:
        raise ValueError("wrong dataset convention")
    if root is not None:
        base = Path(root).resolve() / "data/v16_shared20" / model["dataset"]
        for name in ("dirty.csv", "schema.json", "split.json"):
            if _sha(base / name) != model["input_files"][name]["sha256"]:
                raise ValueError("representation input lineage changed: " + name)
    return model


def export(frame, model, out):
    """Return a copy in common representation; save normalized.csv + receipt."""
    start = time.monotonic()
    _validate_model(model)
    if list(frame.columns) != model["columns"]:
        raise ValueError("export column mismatch")
    if frame.isna().any().any():
        raise ValueError("export expects original string tokens, not parsed NaN")
    result = frame.copy()
    events = []
    # Masks are built from the native frame; substitutions cannot chain.
    for mapping in model["mappings"]:
        col, a, b = mapping["column"], mapping["from"], mapping["to"]
        mask = frame[col].astype(str).eq(a)
        result.loc[mask, col] = b
        events.append({**mapping, "applied_cells": int(mask.sum())})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "normalized.csv", index=False)
    receipt = {
        "dataset": model["dataset"],
        "model_sha256": model["model_sha256"],
        "track": "common_missing_representation",
        "native_output_preserved": True,
        "additional_label_reads": 0,
        "public_label_rows_available": 20,
        "rule_events": events,
        "changed_cells": sum(r["applied_cells"] for r in events),
        "export_seconds": time.monotonic() - start,
        "normalized_sha256": _sha(out / "normalized.csv"),
    }
    (out / "representation_export.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", choices=DATASETS, action="append")
    args = parser.parse_args()
    for name in args.dataset or DATASETS:
        m = build(args.root, name, args.out / name)
        print(
            json.dumps(
                {"dataset": name, "mappings": m["mappings"], "model_sha256": m["model_sha256"]}
            )
        )
