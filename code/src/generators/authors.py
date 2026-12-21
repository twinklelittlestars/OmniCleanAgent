"""Fetch the four pinned repositories or verify an offline installation."""
import argparse
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REPOS = json.loads((HERE / "authors.json").read_text())
NAMES = {"HoloClean": "holoclean"}


def checkout(name, env, fetch=False):
    spec = REPOS[name]
    root = Path(os.environ.get("OMNICLEAN_VENDOR", ROOT / "vendor")).resolve()
    path = root / NAMES.get(name, name)

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", path, *args], env=env, text=True
        ).strip()

    if fetch and not path.exists():
        path.mkdir(parents=True)
        git("init", "-q")
        git("fetch", "--depth=1", spec["repo"], spec["commit"])
        git("checkout", "--detach", "FETCH_HEAD")
    if not (path / ".git").exists():
        raise FileNotFoundError(
            f"Missing {path}. Run code/src/generators/authors.py first."
        )
    if git("rev-parse", "HEAD") != spec["commit"] or git(
        "status", "--porcelain", "--untracked-files=no"
    ):
        raise RuntimeError(f"{path} must be a clean checkout of {spec['commit']}")
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--check", action="store_true", help="Only check the installed source versions"
    )
    args = p.parse_args()
    for name, spec in REPOS.items():
        checkout(name, env=None, fetch=not args.check)
        print(name, spec["commit"])
