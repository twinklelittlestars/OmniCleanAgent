"""Candidate-only, source-neutral information-preservation admission policy.

No I/O, dataset names, source names, row exemptions, or learned test targets.
The caller supplies schema missing markers and public-development contracts.
This policy withholds one source/value suggestion; it never confirms an error.
"""
from collections import defaultdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
import re

POLICY_VERSION = "v32-numeric-prefix-preservation-2"
NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
NUMBER_RE = re.compile(NUMBER)
# No partial-token matching: 19 is not the complete numeric prefix of 19.2.
NUMERIC_SEQUENCE = r"[+-]?" + NUMBER + r"(?:\s*[-\u2013\u2014/]\s*" + NUMBER + r")*"
PURE_RE = re.compile(r"^\s*(" + NUMERIC_SEQUENCE + r")\s*$")
PREFIX_RE = re.compile(r"^\s*(" + NUMERIC_SEQUENCE + r")")


def is_missing(value, spec):
    tokens = spec.get("missing_tokens", [""])
    return str(value).strip().casefold() in {str(v).strip().casefold() for v in tokens}


def numeric_signature(value):
    """Ordered exact decimal values; '-' between adjacent values is a range."""
    value = str(value)
    spans = list(NUMBER_RE.finditer(value))
    out = []
    previous_end = 0
    for i, span in enumerate(spans):
        try:
            parsed = Decimal(span.group()).as_tuple()
        except (InvalidOperation, ValueError, OverflowError):
            return None
        prefix = value[previous_end : span.start()].rstrip()
        # A range separator has no intervening semantic text. A leading unary
        # minus, including after a unit prefix, must not lose its sign.
        negative = prefix.endswith("-") and (
            i == 0 or re.search(r"[^\s+\-\u2013\u2014/]", prefix[:-1])
        )
        digits = "".join(str(d) for d in parsed.digits)
        exponent = parsed.exponent
        if not any(d != "0" for d in digits):
            out.append("0e0")
        else:
            # Decimal.normalize() would round using the process precision and
            # can overflow on large exponents. Canonicalize its exact tuple.
            trailing = len(digits) - len(digits.rstrip("0"))
            digits = digits.rstrip("0")
            out.append(("-" if negative else "") + digits + "e" + str(exponent + trailing))
        previous_end = span.end()
    return tuple(out)


def normalized_template(value):
    value = NUMBER_RE.sub(" # ", str(value)).casefold()
    value = re.sub(r"(#)\s*[-\u2013\u2014]\s*(?=#)", r"\1 __range__ ", value)
    value = re.sub(r"(#)\s*/\s*(?=#)", r"\1 __slash__ ", value)
    return re.sub(r"[^\w#]+", " ", value, flags=re.UNICODE).strip()


def numeric_structure(value):
    """Keep range/fraction separator meaning; typography-only dash variants agree."""
    spans = list(NUMBER_RE.finditer(str(value)))
    return tuple(
        str(value)[left.end() : right.start()].strip().replace("\u2013", "-").replace("\u2014", "-")
        for left, right in zip(spans, spans[1:])
    )


def complete_date(value):
    value = re.sub(r"[,\s]+", " ", str(value).strip())
    formats = (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%b %d %Y",
        "%B %d %Y",
        "%d %b %Y",
        "%d %B %Y",
        "%a %b %d %Y",
        "%A %B %d %Y",
    )
    for form in formats:
        try:
            return datetime.strptime(value, form).date()
        except ValueError:
            pass
    return None


def base_reason(old_value, new_value, spec):
    old, new = str(old_value), str(new_value)
    if old == new:
        return "unchanged"
    if is_missing(old, spec) or is_missing(new, spec):
        return "missing_policy_unmodified"
    new_match = PURE_RE.fullmatch(new)
    if new_match is None:
        return "not_pure_numeric_or_range_output"
    if not any(ch.isalpha() for ch in NUMBER_RE.sub("", old)):
        return "no_alphabetic_information_deleted"
    left, right = complete_date(old), complete_date(new)
    if left is not None and left == right:
        return "equivalent_complete_date"
    old_match = PREFIX_RE.match(old)
    if old_match is None:
        return "not_a_numeric_prefix_projection"
    # Both complete lexical numeric tokens must agree. A changed numeric value,
    # integer truncation, or reconstructed identifier is outside this guard.
    left_values = numeric_signature(old_match.group(1))
    right_values = numeric_signature(new_match.group(1))
    if left_values is None or right_values is None:
        return "unparseable_numeric_projection"
    if left_values != right_values:
        return "not_a_numeric_prefix_projection"
    if numeric_structure(old_match.group(1)) != numeric_structure(new_match.group(1)):
        return "incompatible_numeric_projection_structure"
    return "requires_explicit_projection_contract"


def learn_contracts(examples, column_specs):
    """Learn exact transformation templates from actual public dirty→label pairs.

    Each example contains column, old_value, new_value, and optionally row_id.
    Numeric labels without an actual matching transformation add no contract.
    In-sample examples are authorization evidence, not accuracy estimates.
    """
    grouped = defaultdict(list)
    for example in examples:
        col = str(example["column"])
        old, new = str(example["old_value"]), str(example["new_value"])
        if base_reason(old, new, column_specs[col]) != "requires_explicit_projection_contract":
            continue
        if numeric_signature(old) != numeric_signature(new):
            continue
        key = (col, normalized_template(old), normalized_template(new))
        grouped[key].append(str(example.get("row_id", "")))
    exact = [
        dict(
            column=key[0],
            old_template=key[1],
            new_template=key[2],
            public_example_count=len(ids),
            public_row_ids=sorted(set(ids)),
            independent_accuracy_estimate=False,
        )
        for key, ids in sorted(grouped.items())
    ]
    return add_decorative_prefix_contracts(exact)


def add_decorative_prefix_contracts(exact_contracts):
    """One supported abstraction from bare AND decorated public transforms.

    Two actual templates must share a column and output template. The extended
    one has a proper whole-token prefix matching the bare one, followed only by
    words. Both exact templates were learned with full numeric conservation.
    This is in-sample semantic induction, never a measured accuracy guarantee.
    """
    exact = [dict(c) for c in exact_contracts if c.get("contract_kind", "exact") == "exact"]
    result = [dict(c, contract_kind="exact") for c in exact]
    for bare in exact:
        tokens = bare["old_template"].split()
        supporters = []
        for extended in exact:
            if (extended["column"], extended["new_template"]) != (
                bare["column"],
                bare["new_template"],
            ):
                continue
            full = extended["old_template"].split()
            suffix = full[len(tokens) :]
            if len(full) <= len(tokens) or full[: len(tokens)] != tokens:
                continue
            if "#" in suffix or not any(ch.isalpha() for token in suffix for ch in token):
                continue
            supporters.append(extended)
        if supporters:
            result.append(
                dict(
                    column=bare["column"],
                    old_template=bare["old_template"],
                    new_template=bare["new_template"],
                    contract_kind="decorative_prefix",
                    bare_public_contract=bare,
                    decorated_public_contracts=supporters,
                    independent_accuracy_estimate=False,
                )
            )
    return result


def judge(old_value, new_value, spec, column, contracts):
    """Return pass_through, authorized, or unknown before source grouping/voting."""
    base = base_reason(old_value, new_value, spec)
    if base in {"unparseable_numeric_projection", "incompatible_numeric_projection_structure"}:
        return {"decision": "unknown", "reason": base, "policy_version": POLICY_VERSION}
    if base != "requires_explicit_projection_contract":
        return {"decision": "pass_through", "reason": base, "policy_version": POLICY_VERSION}
    key = (str(column), normalized_template(old_value), normalized_template(new_value))
    found = next(
        (
            c
            for c in contracts
            if c.get("contract_kind", "exact") == "exact"
            and (str(c["column"]), c["old_template"], c["new_template"]) == key
        ),
        None,
    )
    if found is not None and numeric_signature(old_value) == numeric_signature(new_value):
        return {
            "decision": "authorized",
            "reason": "public_development_template_numeric_conservation",
            "contract": found,
            "policy_version": POLICY_VERSION,
        }
    tokens = key[1].split()
    for contract in contracts:
        if contract.get("contract_kind") != "decorative_prefix":
            continue
        prefix = contract["old_template"].split()
        suffix = tokens[len(prefix) :]
        if (str(contract["column"]), contract["new_template"]) != (str(column), key[2]):
            continue
        if len(tokens) <= len(prefix) or tokens[: len(prefix)] != prefix or "#" in suffix:
            continue
        if not any(ch.isalpha() for token in suffix for ch in token):
            continue
        if numeric_signature(old_value) == numeric_signature(new_value):
            return {
                "decision": "authorized",
                "reason": "public_bare_and_decorated_prefix_numeric_conservation",
                "contract": contract,
                "policy_version": POLICY_VERSION,
            }
    reason = "numeric_information_deleted" if found is not None else "unseen_projection_template"
    return {"decision": "unknown", "reason": reason, "policy_version": POLICY_VERSION}


def fit_templates(frame, schema, labels):
    """Build a JSON-serializable model from original dirty/public labels only.

    ``frame`` and ``labels`` are already-loaded string-valued DataFrames. No file
    is opened here. The caller is responsible for enforcing the public-label
    boundary and retaining original input/version hashes.
    """
    rid = schema["id_column"]
    dirty = frame.set_index(rid) if rid in frame.columns else frame
    public = labels.set_index(rid) if rid in labels.columns else labels
    if not dirty.index.is_unique or not public.index.is_unique:
        raise ValueError("Dirty/public record ids must be unique")
    examples = []
    for row_id in public.index:
        if row_id not in dirty.index:
            raise ValueError("Public label id absent from original dirty input")
        for col, spec in schema["columns"].items():
            if (
                col not in public.columns
                or col not in dirty.columns
                or not spec.get("impute", True)
            ):
                continue
            examples.append(
                dict(
                    row_id=str(row_id),
                    column=col,
                    old_value=str(dirty.at[row_id, col]),
                    new_value=str(public.at[row_id, col]),
                )
            )
    return {
        "policy_version": POLICY_VERSION,
        "column_specs": schema["columns"],
        "contracts": learn_contracts(examples, schema["columns"]),
        "public_row_count": len(public),
        "independent_accuracy_estimate": False,
    }


def decide(model, column, old, new):
    """Stable caller API: {'decision': 'pass' | 'unknown', 'reason': ..., ...}."""
    if model["policy_version"] != POLICY_VERSION:
        raise ValueError("Projection-policy version mismatch")
    if column not in model["column_specs"]:
        raise ValueError("Candidate column absent from schema")
    result = judge(old, new, model["column_specs"][column], column, model["contracts"])
    result["admission_detail"] = result["decision"]
    result["decision"] = "unknown" if result["decision"] == "unknown" else "pass"
    return result
