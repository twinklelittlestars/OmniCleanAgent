"""Incremental complete-case scope, exactly the same registered predicates."""
import json, re
import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from fast_monitor import CachedMonitor


class ScopedMonitor(CachedMonitor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scoped = {}
        self.trial_cell = None
        for _, cols in self.entries:
            if cols not in self.scoped:
                self.scoped[cols] = super().scope(self.frame, cols)

    def row_valid(self, row, cols):
        return all(
            str(self.frame.at[row, c]).lower()
            not in self.schema["columns"][c].get("missing_tokens", [""])
            for c in cols
        )

    def update(self, cell, value):
        old = self.frame.at[cell[0], cell[1]]
        super().update(cell, value)
        if old == value:
            return
        for cols, f in self.scoped.items():
            if cell[1] not in cols:
                continue
            if self.row_valid(cell[0], cols):
                f.loc[cell[0], list(cols)] = self.frame.loc[cell[0], list(cols)]
            elif cell[0] in f.index:
                self.scoped[cols] = f.drop(index=cell[0])

    def scope(self, frame, cols):
        cols = tuple(cols)
        if frame is not self.frame or cols not in self.scoped:
            return super().scope(frame, cols)
        f = self.scoped[cols]
        if self.trial_cell is None or self.trial_cell[1] not in cols:
            return f
        row = self.trial_cell[0]
        valid = self.row_valid(row, cols)
        if row in f.index and valid:
            f = f.copy()
            f.at[row, self.trial_cell[1]] = frame.at[row, self.trial_cell[1]]
            return f
        if row in f.index:
            return f.drop(index=row)
        if not valid:
            return f
        f = f.copy()
        f.loc[row, list(cols)] = frame.loc[row, list(cols)]
        return f

    def trial(self, values, cell, value, full=False):
        old = self.frame.at[cell[0], cell[1]]
        checks = []
        for rule, cols in self.entries if full else self.by_column[cell[1]]:
            row = None if full else cell[0]
            cache_key = (rule["id"], cols, row, tuple(self.versions[c] for c in cols))
            if cache_key in self.cache:
                a = self.cache[cache_key]
                self.hits += 1
            else:
                a = self.count(self.frame, rule, cols, row)
                self.cache[cache_key] = a
                self.misses += 1
            if old == value or cell[1] not in cols:
                b = a
            else:
                self.frame.at[cell[0], cell[1]] = value
                self.trial_cell = cell
                try:
                    b = self.count(self.frame, rule, cols, row)
                finally:
                    self.frame.at[cell[0], cell[1]] = old
                    self.trial_cell = None
            checks.append({"rule_id": rule["id"], "before": a, "after": b, "hard": False})
        record = {"cell": list(cell), "scope": "full" if full else "incident", "checks": checks}
        self.events.append(record)
        if self.log:
            with open(self.log, "a") as stream:
                stream.write(json.dumps(record) + "\n")
        return checks

    def count(self, frame, r, cols, row=None):
        if row is not None:
            return super().count(frame, r, cols, row)
        f = self.scope(frame, cols)
        family = r["family"]
        kind = r.get("kind")
        if not len(f):
            return 0
        if family == "C03" and kind != "pfd":
            sizes = f.groupby(r["lhs"], dropna=False).size()
            same = f.groupby(r["lhs"] + [r["rhs"]], dropna=False).size()
            return int((sizes * sizes).sum() - (same * same).sum())
        if family == "C05":
            sizes = f.groupby(r["key_columns"], dropna=False).size()
            return int((sizes * (sizes - 1)).sum())
        if family == "C04":
            if r["rhs"][1] is not None:
                return super().count(frame, r, cols, row)
            filtered = f
            for c, v in r["lhs"]:
                if v is not None:
                    filtered = filtered[filtered[c] == v]
            keys = [c for c, v in r["lhs"]]
            rhs, value = r["rhs"]
            sizes = filtered.groupby(keys, dropna=False).size()
            if value is None:
                same = filtered.groupby(keys + [rhs], dropna=False).size()
                return int((sizes * sizes).sum() - (same * same).sum())
            good = filtered[filtered[rhs] == value].groupby(keys, dropna=False).size()
            return int((sizes * sizes).sum() - (good * good).sum())
        if family == "C07":
            ok = np.ones((len(f), len(f)), dtype=bool)
            for i, b in enumerate(r["lhs_bounds"]):
                if b > 0:
                    values = f[cols[i]].tolist()
                    similar = process.cdist(
                        values,
                        values,
                        scorer=Levenshtein.normalized_similarity,
                        dtype=np.float64,
                        workers=1,
                    )
                    ok &= similar >= b
            i, b = r["rhs"]
            values = f[cols[i]].tolist()
            similar = process.cdist(
                values,
                values,
                scorer=Levenshtein.normalized_similarity,
                dtype=np.float64,
                workers=1,
            )
            return int((ok & (similar < b)).sum())
        if family == "C08":
            typed = f.copy()
            for c in set(r["lhs"] + r["rhs"]):
                n = pd.to_numeric(typed[c], errors="coerce")
                if n.notna().all():
                    typed[c] = n
            left = pd.MultiIndex.from_frame(typed[r["lhs"]]).factorize(sort=True)[0]
            right = pd.MultiIndex.from_frame(typed[r["rhs"]]).factorize(sort=True)[0]
            a = left[:, None]
            b = right[:, None]
            mask = (
                ((a <= left) & (b > right)) | ((left <= a) & (right > b))
                if kind == "lexicographic_od"
                else ((a < left) & (b > right)) | ((left < a) & (right > b))
            )
            for c in r.get("context", []):
                v = f[c].to_numpy()
                mask &= v[:, None] == v
            return int(mask.sum())
        return super().count(frame, r, cols, row)
