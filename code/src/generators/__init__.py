"""Native proposal sources for the main experiment."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]


def child_env():
    """Pass the runtime configuration to the workers without API credentials."""
    env = {
        k: os.environ[k]
        for k in (
            "HOME",
            "PATH",
            "LD_LIBRARY_PATH",
            "LANG",
            "LC_ALL",
            "TMPDIR",
            "JAVA_HOME",
            "R_LIBS",
            "R_LIBS_USER",
            "R_LIBS_SITE",
            "TZ",
        )
        if k in os.environ
    }
    env.update(
        PYTHONHASHSEED="0",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        PYTHONUTF8="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    return env


def timeout():
    seconds = int(os.environ.get("OMNICLEAN_TOOL_TIMEOUT", "600"))
    if seconds <= 0:
        raise ValueError("OMNICLEAN_TOOL_TIMEOUT must be a positive number of seconds")
    return seconds


def generate(name, frame, schema, rules, detection, labels, work):
    """Train original components independently on the same immutable input."""
    from .baran import generate_baran
    from .components import component, horizon
    from tools_adapter import sha, save

    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    if detection["snapshot_sha256"] != sha(frame):
        raise ValueError("Detection and component input snapshots differ")
    results = {}
    for tool in ("missForest", "BClean", "HoloClean", "Baran", "Horizon"):
        print(name, "generating", tool, flush=True)
        if tool == "Baran":
            rec = generate_baran(name, frame, schema, labels, work)
        elif tool == "Horizon":
            rec = horizon(frame, schema, rules, work / tool)
        else:
            rec = component(tool, frame, schema, rules, detection, work / tool)
        if rec["input_sha256"] != sha(frame) or rec["tool"] != tool:
            raise ValueError(f"{tool}: mismatched proposal provenance")
        if rec["status"] != "executed" and not (
            tool == "Horizon" and rec["status"] == "not_applicable"
        ):
            raise RuntimeError(f"{tool}: {rec['status']}")
        save(work / (tool + ".json"), rec)
        results[tool] = rec
        print(name, tool, rec["status"], len(rec["proposals"]), "proposals", flush=True)
    return results
