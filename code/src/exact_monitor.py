"""FD review uses the rule's actual participating columns, not the family scope."""
import copy
from scoped_monitor import ScopedMonitor


class ExactFDMonitor(ScopedMonitor):
    def __init__(self, results, schema, values, log=None):
        expanded = []
        for result in results:
            for rule in result["rules"]:
                item = copy.deepcopy(result)
                item["rules"] = [rule]
                if rule["family"] == "C03":
                    item["entry"]["columns"] = list(dict.fromkeys(rule["lhs"] + [rule["rhs"]]))
                expanded.append(item)
        super().__init__(expanded, schema, values, log)
