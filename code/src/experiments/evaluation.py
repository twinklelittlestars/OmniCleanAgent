import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {r["__rid__"]: r for r in rows}
    if len(rows) != len(by_id):
        raise ValueError(f"Duplicate row IDs in {path}")
    return by_id


def evaluate(data, output):
    seal = json.loads((output / "seal.json").read_bytes())
    for name in ["native.csv", "normalized.csv"]:
        if hashlib.sha256((output / name).read_bytes()).hexdigest() != seal[name]:
            raise ValueError(f"Prediction changed: {name}")
    dirty = table(data / "dirty.csv")
    final = table(output / "normalized.csv")
    test = table(data / "test.csv")
    with ZipFile(data / "inputs.zip") as inputs:
        schema = json.loads(inputs.read("schema.json"))
        split = json.loads(inputs.read("split.json"))
    if (
        dirty.keys() != final.keys()
        or set(test) != set(map(str, split["test_rids"]))
        or not test.keys() <= dirty.keys()
    ):
        raise ValueError("Row ID mismatch")
    changed = correct = errors = 0
    for i, ref in test.items():
        for c, spec in schema["columns"].items():
            if not spec["impute"]:
                continue
            old, value, truth = dirty[i][c], final[i][c], ref[c]
            errors += old != truth
            if value != old:
                changed += 1
                correct += value == truth
    return dict(
        precision=correct / changed if changed else 0,
        recall=correct / errors,
        f1=2 * correct / (changed + errors),
        correct=correct,
        changed=changed,
        errors=errors,
    )


def check(folder, name, data):
    expected = json.loads(Path(__file__).with_name("expected.json").read_bytes())[name]
    hashes = {
        file: hashlib.sha256((folder / file).read_bytes()).hexdigest()
        for file in ("native.csv", "normalized.csv")
    }
    scores = evaluate(data, folder)
    status = json.loads((folder / "status.json").read_text())
    observed = {
        **hashes,
        **{k: scores[k] for k in ("correct", "changed", "errors")},
        "actions": status["actions"],
        "stop": status["stop"],
    }
    differences = [k for k, v in observed.items() if expected[k] != v]
    message = "different " + ", ".join(differences) if differences else "match"
    print(
        f"{name:<10} P={scores['precision']:.4f}  R={scores['recall']:.4f}  F1={scores['f1']:.4f}  {message}"
    )
    return not differences
