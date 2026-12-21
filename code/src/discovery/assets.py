"""Install the upstream PFD and semantic-constraint resources, or verify a local copy."""
from pathlib import Path
import argparse
import hashlib
import json
import os
from urllib.request import urlopen

ROOT = (
    Path(
        os.environ.get(
            "OMNICLEAN_RULE_ASSETS", Path(__file__).resolve().parents[2] / ".rule-assets"
        )
    )
    .expanduser()
    .resolve()
)
PFD = "v5/PFD_Experiments/src/pfd.py"
SDC = "v3/autotest/code/AutoTest/"
WHEEL = "v5/wheels/dataprep-0.4.5-py3-none-any.whl"
DIGEST = {
    PFD: "7b41a23cc6326f80134b3c3a1fa961947ee1851d2821270260908649ccc4314a",
    WHEEL: "646845fc602a95adec0311d89bcf70d260c6c269da3522af9c707887418e8f9c",
    SDC
    + "check/pattern_check.py": "ee80bcf9d529261958c2f4e897d02762cad4852bef971cbf192649cb39e931f2",
    SDC
    + "check/pyfunc_check.py": "2d0f72f3d52547e99cf0f286b075a6188a83fbfd06a2caf3c11a28f31b552f75",
    SDC
    + "util/pattern_utils.py": "a9e1989e93a5a61decc74669ff9207aa18969f56c981f980c8b62d8ae3dffd53",
    SDC
    + "results/SDC/tablib_selected_sdc.csv": "a418129c5e9fb555f66afccee8b74ad024a6a6e102b5ec2f9409e815bc75a46f",
}


def url(name):
    if name == PFD:
        return "https://raw.githubusercontent.com/qcri/PFD_Experiments/master/src/pfd.py"
    if name == WHEEL:
        with urlopen("https://pypi.org/pypi/dataprep/0.4.5/json", timeout=30) as r:
            release = json.load(r)
        return next(
            i["url"]
            for i in release["urls"]
            if i["filename"] == Path(WHEEL).name and i["digests"]["sha256"] == DIGEST[name]
        )
    return (
        "https://raw.githubusercontent.com/qixuchen/AutoTest/main/code/AutoTest/"
        + name.removeprefix(SDC)
    )


def verify(name, download=False):
    dest = ROOT / name
    if dest.is_file():
        data = dest.read_bytes()
    elif download:
        with urlopen(url(name), timeout=60) as response:
            data = response.read()
        if name == PFD:
            # Upstream imports the Python 3.9 collections alias. Pin the
            # adapted Python 3.12 file by digest after this one import edit.
            data = data.replace(b"from collections import Set", b"from collections.abc import Set")
    else:
        raise FileNotFoundError(
            f"Missing {name}. Run python src/discovery/assets.py from code/ or set OMNICLEAN_RULE_ASSETS."
        )
    if hashlib.sha256(data).hexdigest() != DIGEST[name]:
        raise ValueError(f"Upstream file {name} differs from the version used by the experiment.")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only verify local files.")
    args = parser.parse_args()
    for name in DIGEST:
        verify(name, download=not args.check)
        print("Verified", name)
