"""Check saved outputs against the two sealed paper tables for each dataset."""
import argparse
import hashlib
import json
from pathlib import Path
from main import CODE, evaluate


def check(folder, name, expected):
    hashes = {
        file: hashlib.sha256((folder / file).read_bytes()).hexdigest()
        for file in ("native.csv", "normalized.csv")
    }
    scores = evaluate(CODE.parent / "data" / name, folder)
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


if __name__ == "__main__":
    paper = json.loads((CODE / "paper.json").read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="Output root passed to main.py with --out")
    p.add_argument("--dataset", choices=[*paper, "all"], default="all")
    args = p.parse_args()
    datasets = paper if args.dataset == "all" else [args.dataset]
    passed = [check(args.run / d, d, paper[d]) for d in datasets]
    raise SystemExit(0 if all(passed) else 1)
