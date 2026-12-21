import os
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ["OMNICLEAN_STORE"])
