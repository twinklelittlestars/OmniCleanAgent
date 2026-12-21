"""Raha detection and Baran correction with the same 20 development rows."""
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

# BigDaMa/raha v1.26, 43a9417de5fc6ae87900b901c8846a97fc17c274.
AUTHOR_HASHES = {
    "detection.py": "f9c7715c26218669e82cb9f268ebde62a152e5c7413afa75b803086497c2fc49",
    "correction.py": "08320248cd990411a7551b7cb8d68a8a8c39ab8444863b8b2fb0779ee320d997",
    "dataset.py": "2703c7fd9af664771db35a7efe7014501277d1caba19e27b10d203db109ef747",
}


def _restrict_sampling(cls, anchor, excluded_score):
    """Apply the experiment's development-only sampling mask in the worker."""
    import inspect
    import textwrap

    source = textwrap.dedent(inspect.getsource(cls.sample_tuple))
    if source.count(anchor) != 1:
        raise RuntimeError("Unexpected Raha sampler")
    namespace = dict(vars(sys.modules[cls.__module__]))
    mask = f"tuple_score[self.ineligible] = {excluded_score}"
    exec(source.replace(anchor, mask + "\n    " + anchor), namespace)
    cls.sample_tuple = namespace["sample_tuple"]


def _worker(name):
    import multiprocessing
    from unittest.mock import patch
    import numpy as np
    import pandas as pd
    import raha

    for file, digest in AUTHOR_HASHES.items():
        if hashlib.sha256((Path(raha.__file__).parent / file).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Expected the original Raha 1.26 release")
    random.seed(20261211)
    np.random.seed(20261211)
    frame = pd.read_csv("input.csv", dtype=str, keep_default_na=False)
    labels = pd.read_csv("annotations.csv", dtype=str, keep_default_na=False).set_index("__rid__")
    ids = frame.pop("__rid__")
    allowed = set(ids.index[ids.isin(labels.index)])
    if len(allowed) != 20 or len(labels) != 20 or not labels.index.is_unique or not ids.is_unique:
        raise ValueError("Expected 20 distinct development rows from the dirty table")
    ineligible = sorted(set(ids.index) - allowed)
    frame.to_csv("observed.csv", index=False)
    queries = {}

    def annotate(stage):
        i = int(d.sampled_tuple)
        if i not in allowed or i in d.labeled_tuples:
            raise RuntimeError("Invalid development row sampled")
        d.labeled_tuples[i] = 1
        for j, col in enumerate(frame.columns):
            value = labels.at[ids[i], col]
            d.labeled_cells[i, j] = [int(d.dataframe.iat[i, j] != value), value]
        queries.setdefault(stage, []).append(ids[i])

    _restrict_sampling(raha.Detection, "sum_tuple_score = sum(tuple_score)", "0")
    _restrict_sampling(raha.Correction, "d.sampled_tuple = numpy.random.choice", "-numpy.inf")
    det = raha.Detection()
    det.SAVE_RESULTS = False
    det.ineligible = ineligible
    d = det.initialize_dataset({"name": name + "_v16", "path": str(Path("observed.csv").resolve())})
    d.has_ground_truth = False
    # Limit only the size of the ordered detection strategy pool.
    with multiprocessing.Pool(4) as workers:
        with patch.object(multiprocessing, "Pool", lambda: workers):
            det.run_strategies(d)
    det.generate_features(d)
    det.build_clusters(d)
    while len(d.labeled_tuples) < 20:
        det.sample_tuple(d)
        annotate("detection")
    det.propagate_labels(d)
    det.predict_labels(d)
    detected = len(d.detected_cells)
    d.labeled_tuples, d.labeled_cells = {}, {}
    cor = raha.Correction()
    cor.SAVE_RESULTS = False
    cor.NUM_WORKERS = 2
    cor.ineligible = ineligible
    d = cor.initialize_dataset(d)
    cor.initialize_models(d)
    while len(d.labeled_tuples) < 20:
        cor.sample_tuple(d)
        annotate("correction")
        cor.update_models(d)
        cor.predict_corrections(d)
    for (i, j), value in d.corrected_cells.items():
        frame.iat[i, j] = value
    frame.insert(0, "__rid__", ids)
    frame.to_csv("native.csv", index=False)
    receipt = dict(detected=detected, corrected=len(d.corrected_cells), queries=queries)
    Path("training.json").write_text(json.dumps(receipt, indent=2))


def generate_baran(name, frame, schema, labels, work):
    import pandas as pd
    from . import child_env, timeout

    started = time.monotonic()
    root = Path(__file__).resolve().parents[3]
    python = Path(os.environ.get("OMNICLEAN_RAHA", root / ".envs/raha/bin/python")).absolute()
    folder = Path(work).resolve() / "Baran"
    folder.mkdir(parents=True, exist_ok=False)
    cols = list(schema["columns"])
    frame[["__rid__", *cols]].to_csv(folder / "input.csv", index=False)
    labels[["__rid__", *cols]].to_csv(folder / "annotations.csv", index=False)
    env = child_env()
    env["TMPDIR"] = str(folder)
    with (folder / "worker.log").open("wb") as log:
        subprocess.run([python, Path(__file__).resolve(), name], cwd=folder, env=env,
                       stdout=log, stderr=subprocess.STDOUT, timeout=timeout(), check=True)
    pred = pd.read_csv(folder / "native.csv", dtype=str, keep_default_na=False)
    if pred["__rid__"].tolist() != frame["__rid__"].tolist():
        raise ValueError("Baran changed row identity")
    pred = pred.set_index("__rid__")
    props = []
    for row in frame.to_dict("records"):
        rid = row["__rid__"]
        for col, spec in schema["columns"].items():
            if spec.get("impute", True) and pred.at[rid, col] != row[col]:
                props.append(dict(row_id=rid, column=col, old_value=row[col],
                                  new_value=pred.at[rid, col], source_group="author:Baran",
                                  method="Baran"))
    return dict(tool="Baran", status="executed", source_group="author:Baran",
                input_sha256=hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest(),
                proposals=props, seconds=time.monotonic() - started,
                read_scope=dict(columns=cols, training="original dirty snapshot and same public20; author native component only"))


if __name__ == "__main__":
    _worker(sys.argv[1])
