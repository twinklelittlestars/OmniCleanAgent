"""Defense in depth for accidental reference reads, not an adversarial sandbox."""
import sys, os
from pathlib import Path
from store import ROOT


def install():
    def audit(event, args):
        if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        s = str(path)
        if str(ROOT / "data/v16/source") in s or str(ROOT / "data/v16/evaluation") in s:
            raise PermissionError("Reference/source archives are unavailable in method process")
        if path.name.lower() in {"clean.csv", "reference.csv", "truth.csv"} and str(ROOT) in s:
            raise PermissionError("Only public dev_labels.csv may be read by methods")

    sys.addaudithook(audit)
