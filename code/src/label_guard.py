"""Shared-20 label allowlist for online v28 processes.

This Python audit hook prevents accidental file reads, not adversarial code or
native subprocess access. Author subprocesses require their own hook/isolated
inputs. Install before preparation; do not import an evaluator in this process.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

DATASETS = ("hospital", "rayyan", "beers", "flights")
_INSTALLED = {}


class LabelGuard:
    def __init__(self, root, receipt_path=None):
        self.root = Path(root).resolve()
        self.receipt_path = Path(receipt_path).resolve() if receipt_path else None
        self.allowed_labels = {
            (self.root / "data/v16_shared20" / name / "dev_labels.csv").resolve()
            for name in DATASETS
        }
        self.allowed_reads = {}
        self.blocked_reads = {}
        self.started = time.time()

    def _reason(self, path):
        # Check resolved paths: symlink aliases cannot bypass the allowlist.
        name = path.name.lower()
        if name == "dev_labels.csv":
            return (
                None if path in self.allowed_labels else "development labels outside fixed shared20"
            )
        if re.search(
            r"(^|[_-])(clean|reference|truth|ground_truth|groundtruth|test)([_.-]|$)", name
        ) and path.suffix.lower() in {
            ".csv",
            ".tsv",
            ".json",
            ".jsonl",
            ".parquet",
            ".pkl",
            ".pickle",
            ".zip",
            ".npy",
            ".npz",
        }:
            return "reference/test/clean data unavailable online"
        data = self.root / "data"
        try:
            parts = path.relative_to(data).parts
        except ValueError:
            parts = ()
        if any(
            p.lower() in {"evaluation", "source", "test", "references", "reference", "truth"}
            for p in parts[:-1]
        ):
            return "reference/source/evaluation directory unavailable online"
        # Known old label-derived policies are never valid v28 runtime inputs.
        old = any(
            p in {"v18", "v21", "v25", "v26", "v27"}
            or re.match(r"relclean-v(?:18|21|25|26|27)-", p)
            for p in path.parts
        )
        if old and (
            name
            in {
                "calibration.json",
                "representation_calibration.json",
                "confidence_calibration.json",
                "paired_model.json",
            }
            or ("conflict_policy" in path.parts and name == "model.json")
        ):
            return "historical label-derived policy requires rebuilding under shared20 protocol"
        return None

    def snapshot(self):
        return {
            "protocol": "v28-shared20-only",
            "root": str(self.root),
            "label_row_budget_per_dataset": 20,
            "allowed_label_paths": sorted(map(str, self.allowed_labels)),
            "actually_allowed_label_reads": dict(sorted(self.allowed_reads.items())),
            "blocked_reads": dict(sorted(self.blocked_reads.items())),
            "limitation": "Python audit hook; not a native-process or adversarial sandbox",
        }

    def flush(self):
        if self.receipt_path:
            self.receipt_path.parent.mkdir(parents=True, exist_ok=True)
            self.receipt_path.write_text(json.dumps(self.snapshot(), indent=2) + "\n")

    def audit(self, event, args):
        if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        reading = (isinstance(mode, str) and ("r" in mode or "+" in mode)) or (
            not isinstance(mode, str) and (int(flags or 0) & os.O_ACCMODE) != os.O_WRONLY
        )
        if not reading:
            return
        path = Path(os.fsdecode(args[0])).resolve()
        reason = self._reason(path)
        if reason:
            key = str(path)
            self.blocked_reads[key] = {
                "reason": reason,
                "count": self.blocked_reads.get(key, {}).get("count", 0) + 1,
            }
            self.flush()
            raise PermissionError(f"v28 label guard: {reason}: {path}")
        if path in self.allowed_labels:
            key = str(path)
            self.allowed_reads[key] = self.allowed_reads.get(key, 0) + 1
            self.flush()


def install_guard(root, receipt_path=None):
    """Install once per root. Returns a guard with flush()/snapshot()."""
    key = str(Path(root).resolve())
    if key in _INSTALLED:
        guard = _INSTALLED[key]
        if receipt_path is not None:
            guard.receipt_path = Path(receipt_path).resolve()
        return guard
    guard = LabelGuard(root, receipt_path)
    _INSTALLED[key] = guard
    sys.addaudithook(guard.audit)
    guard.flush()
    return guard
