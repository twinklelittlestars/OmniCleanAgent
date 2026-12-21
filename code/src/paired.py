"""Lexical features and confidence bounds for source pairs."""
import ast, hashlib, json, math, re, time
from collections import Counter, defaultdict
from pathlib import Path

SEED = "20261212-v27-paired-entity"
MIN_ENTITIES = 10
Z = 1.96


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def bounds(k, n):
    if not n:
        return 0.0, 1.0
    p = k / n
    den = 1 + Z * Z / n
    mid = (p + Z * Z / (2 * n)) / den
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return mid - half, mid + half


def lexical(value):
    """Fixed structural context, never a dataset/column-specific rule."""
    x = str(value).strip()
    if not x:
        return "empty"
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", x):
        return "numeric"
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*[^\d\s.]+[.]?", x):
        return "numeric_suffix"
    if re.fullmatch(r"\d+/\d+/\d+", x):
        return "slash_components"
    if re.fullmatch(r"[A-Za-z]+-\d+|\d+-[A-Za-z]+", x):
        return "mixed_hyphen_components"
    if re.search(r"\d+:\d+", x):
        return "clock_string"
    return "text"
