import os, sys, time, json, hashlib
from pathlib import Path


def main(data, out, mode):
    name = data.name
    work = out / "work"
    os.environ.update(OMNICLEAN_STORE=str(work), OMNICLEAN_OUTPUT=str(work / "run"))
    from src.experiments.label_guard import install_guard

    guard = install_guard(work)
    guard.allowed_labels.add((data / "dev_labels.csv").resolve())
    from src.agent import orchestrator as agent
    from src.feedback import refresh
    from src.experiments.inputs import bootstrap
    from src.agent.optimizations import install_cell_key_cache

    install_cell_key_cache()
    start = time.monotonic()
    initial = bootstrap(data, name, mode)
    print(name, "profile, rules and detection verified", flush=True)
    prepared = agent.prepare(name, initial)
    prepared[-1]["prepare_actual_seconds"] = time.monotonic() - start
    print(name, len(prepared[-2]), "tasks prepared", flush=True)
    agent.run(name, "F", "Agent", prepared)
    folder = work / "run" / name / "F_Agent"
    for file in ("native.csv", "normalized.csv", "status.json"):
        (out / file).write_bytes((folder / file).read_bytes())
    seal = {
        k: hashlib.sha256((out / k).read_bytes()).hexdigest()
        for k in ("native.csv", "normalized.csv")
    }
    (out / "seal.json").write_text(json.dumps(seal, indent=2))
    print(name, "predictions sealed", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
