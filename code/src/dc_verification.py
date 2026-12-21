"""FastADC display DSL -> verifier DSL, independently located predicate pairs."""
import re
import numpy as np
import pandas as pd


def native_expression(expression):
    if not expression.startswith("¬{") or not expression.endswith("}"):
        raise ValueError("Unsupported FastADC display expression")
    return "!(" + expression[2:-1].strip().replace("∧", "and") + ")"


def locate(frame, expression, chunk=256, incident_row=None):
    terms = re.findall(r"([ts])\.([^\s]+)\s*(==|!=|<=|>=|<|>)\s*([ts])\.([^\s}]+)", expression)
    if not terms:
        raise ValueError("Unsupported DC expression")
    typed = {}
    for c in frame:
        n = pd.to_numeric(frame[c], errors="coerce")
        typed[c] = n.to_numpy() if n.notna().all() else frame[c].astype(str).to_numpy()
    positions = set()
    count = 0
    n = len(frame)
    incident = None if incident_row is None else frame.index.get_loc(incident_row)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        right_indices = (
            np.arange(n) if incident is None or start <= incident < end else np.array([incident])
        )
        mask = np.ones((end - start, len(right_indices)), dtype=bool)
        for side, a, operation, other, b in terms:
            av = typed[a][start:end, None] if side == "t" else typed[a][right_indices][None, :]
            bv = typed[b][start:end, None] if other == "t" else typed[b][right_indices][None, :]
            if (
                av.dtype.kind in "iuf"
                and bv.dtype.kind not in "iuf"
                or bv.dtype.kind in "iuf"
                and av.dtype.kind not in "iuf"
            ):
                av = av.astype(str)
                bv = bv.astype(str)
            predicate = (
                av == bv
                if operation == "=="
                else av != bv
                if operation == "!="
                else av < bv
                if operation == "<"
                else av > bv
                if operation == ">"
                else av <= bv
                if operation == "<="
                else av >= bv
            )
            mask &= predicate
        left_indices = np.arange(start, end)
        mask &= left_indices[:, None] != right_indices[None, :]
        if incident is not None:
            mask &= (left_indices[:, None] == incident) | (right_indices[None, :] == incident)
        left, right = np.where(mask)
        positions.update((left + start).tolist())
        positions.update(right_indices[right].tolist())
        count += int(mask.sum())
    return positions, count
