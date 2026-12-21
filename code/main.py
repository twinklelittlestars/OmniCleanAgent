"""Run OmniCleanAgent on one or all of the paper datasets."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

CODE = Path(__file__).resolve().parent
DATASETS = ("hospital", "rayyan", "beers", "flights")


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


def run(name, base, keep, mode, score):
    data = CODE.parent / "data" / name
    dest = base / name
    dest.mkdir(exist_ok=False, parents=True)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONHASHSEED="0",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        PYTHONOPTIMIZE="0",
    )
    if mode != "fresh":
        env.pop("DASHSCOPE_API_KEY", None)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        output = dest if keep else Path(tmp)
        subprocess.run(
            [sys.executable, CODE / "src/clean.py", data, output, mode], check=True, env=env
        )
        if not keep:
            for file in [
                "native.csv",
                "normalized.csv",
                "seal.json",
                "status.json",
                "plan.json",
                "run.json",
            ]:
                (output / file).replace(dest / file)
    elapsed = time.monotonic() - started
    if not score:
        print(f"{name}: sealed predictions in {dest} ({elapsed:.2f} seconds)")
        return
    metrics = evaluate(data, dest)
    metrics["elapsed_seconds"] = elapsed
    (dest / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(
        f"{name}: precision={metrics['precision']:.4f} recall={metrics['recall']:.4f} F1={metrics['f1']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), required=True)
    parser.add_argument("--out", type=Path, default=CODE.parent / "output")
    parser.add_argument(
        "--keep-work", action="store_true", help="Keep intermediate files and event logs."
    )
    parser.add_argument(
        "--mode",
        choices=("paper", "rebuild", "fresh"),
        default="paper",
        help="Reuse paper inputs, rebuild from the saved plan, or request a new plan and rebuild.",
    )
    parser.add_argument(
        "--no-eval", action="store_true", help="Skip scoring. test.csv is not required."
    )
    parser.add_argument(
        "--allow-profile-upload",
        action="store_true",
        help="Send dirty profiles with sample values to the configured Bailian service for fresh planning.",
    )
    args = parser.parse_args()
    if (args.mode == "fresh") != args.allow_profile_upload:
        parser.error(
            "Use --mode fresh and --allow-profile-upload together for online planning only."
        )
    for dataset in DATASETS if args.dataset == "all" else [args.dataset]:
        run(dataset, args.out.resolve(), args.keep_work, args.mode, not args.no_eval)
