"""Author BClean runtime copy with reference-only bookkeeping removed."""
import sys, shutil, json, random
from pathlib import Path

repo, inp, spec, out = sys.argv[1:]
out = Path(out)
runtime = out.parent / "author_runtime"
shutil.copytree(
    repo,
    runtime,
    ignore=shutil.ignore_patterns(
        ".git",
        "data",
        "dataset",
        "datasets",
        "baseline",
        "example",
        "img",
        "data_clean",
        "result",
        "results",
        "__pycache__",
    ),
)
p = runtime / "BClean.py"
text = p.read_text()
old = "self.actual_error = self.dataLoader.get_error(self.dirty_data, self.clean_data)"
assert old in text
text = text.replace(old, "self.actual_error = {}  # evaluation disabled")
p.write_text(text)
p = runtime / "src/infer.py"
text = p.read_text()
start = text.index("\t\tclean_data = clean_data[")
end = text.index(
    "\n\t\t",
    text.index('.fillna("A Null Cell")', start) + len('.fillna("A Null Cell")'),
)
text = text[:start] + "\t\tclean_data = None  # never supplied or read\n" + text[end:]
p.write_text(text)
sys.path.insert(0, str(runtime))
import numpy as np, pandas as pd

np.random.seed(20261210)
random.seed(20261210)
from BClean import BayesianClean

frame = pd.read_csv(inp, dtype=str, keep_default_na=False).replace(
    "__missing_v7__", "A Null Cell"
)
schema = json.loads(Path(spec).read_text())
attrs = {
    c: {
        "type": "Numerical" if s["kind"] == "numeric" else "Categorical",
        "min_length": s.get("min", 0),
        "max_length": s.get("max", 1000000),
        "AllowNull": "Y",
        "repairable": "Y" if s.get("impute", True) else "N",
        "pattern": None,
    }
    for c, s in schema["columns"].items()
    if c in frame
}
model = BayesianClean(
    frame,
    None,
    attr_type=attrs,
    model_choice="bic",
    fix_edge=[],
    num_worker=1,
    maxiter=1,
)
model.repair_list[1].to_csv(out, index=False)
