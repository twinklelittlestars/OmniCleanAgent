"""Explicit finite domains only for proven frozen Factory proposal routes.

Does not alter producer functions, inputs, version guards, provenance groups or
admission. Call on a freshly built Factory before routes_for/bind wrap routes.
Opaque producers remain opaque even if named like a supported imputation tool.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import hashlib
import json
from types import CodeType, FunctionType
import time

CONTRACT = "factory-proposal-singleton-v29-1"


def _scalar_code_templates(factory):
    """Match the exact loaded constructor's known scalar-return code object.

    The identity and bytecode shape guard against annotating arbitrary lambdas
    with similar names or against a future changed Factory implementation.
    """
    import dis
    from candidates import Factory

    if type(factory) is not Factory:
        return set()
    result = set()
    for item in Factory.__init__.__code__.co_consts:
        if not isinstance(item, CodeType):
            continue
        if (
            item.co_name != "<lambda>"
            or item.co_varnames != ("_", "v")
            or item.co_argcount != 2
            or item.co_kwonlyargcount
            or item.co_freevars
        ):
            continue
        instructions = [
            (x.opname, x.argval)
            for x in dis.get_instructions(item)
            if x.opname not in {"RESUME", "CACHE", "NOP"}
        ]
        if instructions == [("LOAD_FAST", "v"), ("RETURN_VALUE", None)]:
            result.add(item)
    return result


def annotate_factory(factory):
    """Add trusted descriptive metadata to actual cached proposal Routes.

    Fails closed to the conservative unknown path for unsupported constructors,
    nonconstant producers, absent/colliding receipts, or wrapped routes.
    Existing route objects and producer functions remain identical.
    """
    started = time.monotonic()
    counts = Counter()
    templates = _scalar_code_templates(factory)
    receipts = defaultdict(list)
    for proposal in factory.base:
        if proposal.get("evidence", {}).get("selected") is False:
            continue
        signature = (
            (str(proposal["row_id"]), proposal["column"]),
            proposal["method"],
            proposal["source_group"],
            str(proposal["new_value"]),
        )
        receipts[signature].append(proposal)
    for route in factory.routes:
        if route.group == "no_support":
            counts["no_support_unchanged"] += 1
            continue
        producer = route.produce
        if (
            not isinstance(producer, FunctionType)
            or producer.__code__ not in templates
            or route.inputs
        ):
            counts["not_proven_scalar_producer_unchanged"] += 1
            continue
        defaults = producer.__defaults__
        if (
            defaults is None
            or len(defaults) != 1
            or route.provenance.get("snapshot_sha256") != factory.snapshot
        ):
            counts["snapshot_or_default_unproven_unchanged"] += 1
            continue
        value = str(defaults[0])
        signature = (route.target, route.name, route.group, value)
        matches = receipts.get(signature, [])
        if not matches:
            counts["cached_proposal_receipt_absent_unchanged"] += 1
            continue
        payload = {
            "target": list(route.target),
            "method": route.name,
            "source_group": route.group,
            "value": value,
            "snapshot_sha256": factory.snapshot,
        }
        digest = hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        route.provenance = {
            **route.provenance,
            "finite_output_values": [value],
            "finite_output_contract": CONTRACT,
            "finite_output_receipt": {**payload, "sha256": digest},
        }
        counts["singleton_proposal_routes_declared"] += 1
    return {
        "contract": CONTRACT,
        "seconds": time.monotonic() - started,
        "counts": dict(counts),
        "input_snapshot": factory.snapshot,
        "producer_function_changed": False,
        "route_inputs_changed": False,
        "source_group_changed": False,
        "S_U_changed": False,
        "references_read": False,
    }


def declared_values(route):
    """Verify a complete finite-domain receipt after version/admission wraps."""
    p = route.provenance
    if p.get("finite_output_contract") != CONTRACT:
        return None
    receipt = p.get("finite_output_receipt")
    values = p.get("finite_output_values")
    if (
        not isinstance(receipt, dict)
        or not isinstance(values, list)
        or len(values) != 1
        or not isinstance(values[0], str)
    ):
        return None
    expected = {
        "target": list(route.target),
        "method": route.name,
        "source_group": route.group,
        "value": values[0],
        "snapshot_sha256": p.get("snapshot_sha256"),
    }
    if any(receipt.get(k) != v for k, v in expected.items()):
        return None
    if p.get("input_snapshot", expected["snapshot_sha256"]) != expected["snapshot_sha256"]:
        return None
    digest = hashlib.sha256(
        json.dumps(expected, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if receipt.get("sha256") != digest:
        return None
    return tuple(values)
