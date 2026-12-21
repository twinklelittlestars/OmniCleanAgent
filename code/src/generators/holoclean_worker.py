"""Invoke author HoloClean; evaluation entry deliberately unavailable."""
import sys, os, json, time, types
from pathlib import Path

repo, request = sys.argv[1:]
q = json.loads(Path(request).read_text())
sys.path.insert(0, repo)
# Compatibility: deleted timing and numpy aliases, no inference changes.
time.clock = time.perf_counter
import numpy as np

np.float = float
np.int = int
np.bool = bool
import pandas as pd

pd.DataFrame.iteritems = pd.DataFrame.items
pd.Series.iteritems = pd.Series.items
blocked = types.ModuleType("evaluate")


class NoEvaluation:
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, name):
        raise PermissionError("Author evaluation disabled")


blocked.EvalEngine = NoEvaluation
sys.modules["evaluate"] = blocked
os.environ[
    "PGHOST"
] = "127.0.0.1"  # author direct psycopg2 connections must use dedicated TCP cluster
import holoclean
from dataset.dbengine import DBengine

old_init = DBengine.__init__


def local_db(self, user, pwd, db, host="localhost", port=5432, **kw):
    return old_init(self, user, pwd, db, host, int(os.environ["PGPORT"]), **kw)


DBengine.__init__ = local_db
from detect import NullDetector, ViolationDetector
from detect.detector import Detector
from repair.featurize import (
    InitAttrFeaturizer,
    OccurAttrFeaturizer,
    FreqFeaturizer,
    ConstraintFeaturizer,
)


class SharedSuspects(Detector):
    def __init__(self):
        super().__init__("dirty_rule_suspects")

    def setup(self, dataset, env):
        self.ds = dataset

    def detect_noisy_cells(self):
        return pd.DataFrame(q["suspects"], columns=["_tid_", "attribute"])


hc = holoclean.HoloClean(
    db_name=os.environ["PGDATABASE"],
    db_user=os.environ["PGUSER"],
    db_pwd=os.environ.get("PGPASSWORD", ""),
    db_host="127.0.0.1",
    domain_thresh_1=0,
    domain_thresh_2=0,
    weak_label_thresh=0.99,
    max_domain=100,
    cor_strength=0.6,
    nb_cor_strength=0.8,
    epochs=10,
    weight_decay=0.01,
    learning_rate=0.001,
    threads=1,
    batch_size=32,
    verbose=True,
    timeout=180000,
    feature_norm=False,
    weight_norm=False,
    seed=20261210,
).session
hc.load_data("input_v7", q["input"], na_values=["__missing_v7__"])
if q["constraints_count"]:
    hc.load_dcs(q["constraints"])
    hc.ds.set_constraints(hc.get_dcs())
else:
    hc.ds.set_constraints([])
detectors = [NullDetector(), SharedSuspects()]
for detector in detectors:
    detector.setup(hc.ds, hc.env)
counts = [len(detector.detect_noisy_cells()) for detector in detectors]
Path(q["output"]).with_suffix(".detection.json").write_text(
    json.dumps({"detector_counts": counts, "reference_read": False})
)
if not sum(counts):
    hc.ds.get_raw_data().to_csv(q["output"], index=False)
    pd.DataFrame(columns=["_tid_", "attribute", "rv_value"]).to_csv(
        Path(q["output"]).parent / "inf_values_dom.csv", index=False
    )
    print(
        "Author detectors returned zero cells; inference not applicable, zero proposals"
    )
    sys.exit(0)
hc.detect_errors(detectors)
hc.setup_domain()
feats = [InitAttrFeaturizer(), OccurAttrFeaturizer(), FreqFeaturizer()]
if q["constraints_count"]:
    feats.append(ConstraintFeaturizer())
hc.repair_errors(feats)
hc.ds.repaired_data.df.to_csv(q["output"], index=False)
from dataset import AuxTables

for name, t in hc.ds.aux_table.items():
    if name.name == "inf_values_dom":
        (t.df.reset_index() if t.df.index.name else t.df).to_csv(
            str(Path(q["output"]).parent / (name.name + ".csv")), index=False
        )
