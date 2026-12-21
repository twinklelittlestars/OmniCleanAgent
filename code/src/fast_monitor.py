"""Persistent table and per-input-version replay cache; same rule checker."""
import json
from collections import Counter, defaultdict
import pandas as pd
from verification import Monitor


class CachedMonitor(Monitor):
    def __init__(self, results, schema, values, log=None):
        super().__init__(results, schema, log)
        rows = {}
        for (row, c), v in values.items():
            rows.setdefault(row, {})[c] = v
        self.frame = pd.DataFrame.from_dict(rows, orient="index")
        self.versions = Counter()
        self.cache = {}
        self.hits = 0
        self.misses = 0
        self.by_column = defaultdict(list)
        self.entries = []
        for result in results:
            cols = tuple(result["entry"]["columns"])
            for rule in result["rules"]:
                entry = (rule, cols)
                self.entries.append(entry)
                for c in cols:
                    self.by_column[c].append(entry)

    def update(self, cell, value):
        if self.frame.at[cell[0], cell[1]] != value:
            self.frame.at[cell[0], cell[1]] = value
            self.versions[cell[1]] += 1
            self.cache.clear()  # versions retain correctness; bounded memory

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
            if value == old:
                b = a
            else:
                self.frame.at[cell[0], cell[1]] = value
                try:
                    b = self.count(self.frame, rule, cols, row)
                finally:
                    self.frame.at[cell[0], cell[1]] = old
            checks.append({"rule_id": rule["id"], "before": a, "after": b, "hard": False})
        record = {"cell": list(cell), "scope": "full" if full else "incident", "checks": checks}
        self.events.append(record)
        if self.log:
            with open(self.log, "a") as stream:
                stream.write(json.dumps(record) + "\n")
        return checks
