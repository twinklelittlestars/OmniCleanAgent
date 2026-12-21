import hashlib, json
from pathlib import Path
from src.validation.validity import _missing, _valid


def sha(frame):
    return hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()


def save(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n")
