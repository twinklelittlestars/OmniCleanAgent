import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from src.experiments.label_guard import install_guard

    install_guard(Path.cwd())
    import pandas as pd
    from src.rules.discovery.families import discover

    out = Path(sys.argv[1])
    entry = json.loads((out / "entry.json").read_bytes())
    frame = pd.read_csv("dirty.csv", dtype=str, keep_default_na=False)
    schema = json.loads(Path("schema.json").read_bytes())
    discover(frame, schema, entry, out)
