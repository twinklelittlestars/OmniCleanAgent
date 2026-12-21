"""Run OmniCleanAgent on one or all of the paper datasets."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from src.experiments.evaluation import check, evaluate

CODE = Path(__file__).resolve().parent
DATASETS = ("hospital", "rayyan", "beers", "flights")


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
            [sys.executable, "-m", "src.agent.run", data, output, mode],
            cwd=CODE,
            check=True,
            env=env,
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
    parser.add_argument(
        "--check", action="store_true", help="Compare existing outputs with the paper results."
    )
    args = parser.parse_args()
    if (args.mode == "fresh") != args.allow_profile_upload:
        parser.error(
            "Use --mode fresh and --allow-profile-upload together for online planning only."
        )
    datasets = DATASETS if args.dataset == "all" else [args.dataset]
    base = args.out.resolve()
    if args.check:
        if args.mode != "paper" or args.keep_work or args.no_eval:
            parser.error("--check only accepts --dataset and --out.")
        passed = []
        for name in datasets:
            folder = base / name
            if not (folder / "seal.json").is_file():
                parser.error(f"No sealed output in {folder}. Run cleaning first.")
            passed.append(check(folder, name, CODE.parent / "data" / name))
        raise SystemExit(0 if all(passed) else 1)
    for name in datasets:
        if (base / name).exists():
            parser.error(f"{base / name} already exists. Use --out to select a new directory.")
    for name in datasets:
        run(name, base, args.keep_work, args.mode, not args.no_eval)
