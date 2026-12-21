"""Dispatch the nine rule families on dirty records only."""
import json
import os
from pathlib import Path
import subprocess
import sys


def discover(frame, schema, plan, work):
    """Build an isolated input and run each selected miner under its own budget."""
    from plan_check import validate

    validate(plan, list(schema["columns"]))
    work = Path(work).resolve() / "discovery"
    work.mkdir(parents=True, exist_ok=False)
    frame.to_csv(work / "dirty.csv", index=False)
    (work / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
    python = os.environ.get("OMNICLEAN_MINER_PYTHON") or sys.executable
    env = {
        key: os.environ[key]
        for key in ("PATH", "HOME", "LANG", "TMPDIR", "LD_LIBRARY_PATH")
        if key in os.environ
    }
    if os.environ.get("OMNICLEAN_RULE_ASSETS"):
        env["OMNICLEAN_RULE_ASSETS"] = str(
            Path(os.environ["OMNICLEAN_RULE_ASSETS"]).expanduser().resolve()
        )
    env.update(
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONHASHSEED="0",
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    result = {}
    for entry in plan["rules"]:
        family = entry["rule_type"]
        if family not in ("C01", "C05"):
            for col in entry["columns"]:
                spec = schema["columns"][col]
                if not (spec.get("use_as_predictor", True) or spec.get("impute", True)):
                    raise ValueError(f"{family}: protected column {col}")
        out = work / family
        out.mkdir()
        (out / "entry.json").write_text(json.dumps(entry), encoding="utf-8")
        log = out / "worker.log"
        with log.open("w") as stream:
            try:
                subprocess.run(
                    [python, Path(__file__).with_name("worker.py").resolve(), family],
                    cwd=work,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    timeout=150,
                    check=True,
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                raise RuntimeError(
                    f"Rule discovery failed for {family}. {log.read_text(errors='replace')[-1400:]}"
                ) from exc
        batch = json.loads((out / "result.json").read_bytes())
        if batch["status"] != "executed" or batch["entry"] != entry or batch["family"] != family:
            raise ValueError(f"{family} returned an invalid result")
        result[family] = batch
    return result
