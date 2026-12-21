"""Whole dirty-table profile; intentionally accepts no reference path."""
import hashlib, json
import pandas as pd


def profile_table(frame, schema):
    cols = list(schema["columns"])
    missing = {}
    result = {
        "rows": len(frame),
        "data_columns": len(cols),
        "duplicate_full_rows": int(frame[cols].duplicated().sum()),
        "snapshot_sha256": hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest(),
        "columns": {},
    }
    for col in cols:
        values = frame[col].astype(str)
        tokens = set(schema["columns"][col].get("missing_tokens", [""]))
        mask = values.str.lower().isin(tokens)
        observed = values[~mask]
        counts = observed.value_counts()
        numeric = pd.to_numeric(observed, errors="coerce")
        result["columns"][col] = {
            "declared_kind": schema["columns"][col]["kind"],
            "missing": int(mask.sum()),
            "distinct": int(observed.nunique()),
            "numeric_fraction": float(numeric.notna().mean()) if len(observed) else 0,
            "top_values": [{"value": str(v), "count": int(n)} for v, n in counts.head(12).items()],
            "examples": observed.drop_duplicates().head(5).tolist(),
            "min_length": int(observed.str.len().min()) if len(observed) else None,
            "max_length": int(observed.str.len().max()) if len(observed) else None,
        }
        missing[col] = int(mask.sum())
    result["samples"] = frame[cols].head(4).to_dict("records")
    result[
        "input_policy"
    ] = "dirty CSV + public column roles only; no reference or declared FD list"
    return result
