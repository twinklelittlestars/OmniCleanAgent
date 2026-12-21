"""Bounded, non-agent public-example program induction. No file/network I/O.

Training reads only its arguments: original dirty rows, schema and public labels.
Every rule is column scoped. All rules are one source group, never extra votes.
This is supervised induction, not independently validated accuracy evidence.
"""
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation, localcontext, ROUND_HALF_EVEN
from datetime import date
from difflib import SequenceMatcher
from hashlib import sha256
from itertools import permutations, product
import json
import re
import unicodedata

VERSION = "v35-content-preserving-program-1"
SOURCE_GROUP = "tool:public_program"
MAX_RULES_PER_COLUMN = 4096
MAX_VALUE_LENGTH = 4096
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)
PART = re.compile(r"\d+|[^\W\d_]+", re.UNICODE)


def _dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _text(value):
    return "" if value is None else str(value)


def _records(frame):
    if hasattr(frame, "to_dict"):
        return frame.to_dict(orient="records")
    if isinstance(frame, list):
        return frame
    raise TypeError("frame/labels must be dataframe or list of row dictionaries")


def _columns(schema, rows):
    specs = schema.get("columns", {})
    if not isinstance(specs, dict):
        raise ValueError("schema.columns must map column names to metadata")
    protected = set(schema.get("protected_columns", []))
    protected.add(schema.get("id_column", "__rid__"))
    for col, spec in specs.items():
        if (
            spec.get("impute") is False
            or spec.get("protected")
            or spec.get("technical")
            or spec.get("role") in ("technical", "row_id", "record_id", "technical_id")
            or col == "index"
            or col.startswith("__")
        ):
            protected.add(col)
    return [c for c in specs if c not in protected and (not rows or c in rows[0])]


def _missing(value, spec):
    return _text(value).strip().casefold() in {
        _text(v).strip().casefold() for v in spec.get("missing_tokens", [""])
    }


def _pairs(frame, schema, labels):
    rows = _records(frame)
    idcol = schema.get("id_column", "__rid__")
    if any(idcol not in r for r in rows):
        raise ValueError("explicit stable row identifiers are required")
    index = {_text(r[idcol]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("duplicate stable row identifier")
    columns = _columns(schema, rows)
    result, seen = [], set()
    for label in _records(labels):
        # Long-form public cell labels are also accepted.
        is_long = all(k in label for k in ("row_id", "column", "new_value"))
        rid = _text(label["row_id"] if is_long else label.get(idcol, ""))
        if rid not in index:
            raise ValueError("public label has no aligned dirty input row")
        cols = [label["column"]] if is_long else columns
        for col in cols:
            if col not in columns or (not is_long and col not in label):
                continue
            key = (rid, col)
            if key in seen:
                raise ValueError("duplicate public cell label")
            seen.add(key)
            old = _text(index[rid][col])
            if is_long and "old_value" in label and _text(label["old_value"]) != old:
                raise ValueError("public dirty value does not match original snapshot")
            new = _text(label["new_value"] if is_long else label[col])
            result.append(dict(row_id=rid, column=col, old=old, new=new))
    return rows, columns, result


def _parts(value):
    spans = list(PART.finditer(value))
    if len(spans) not in (2, 3):
        return None
    tokens = [m.group() for m in spans]
    # Only punctuation/whitespace separates parts; no text is discarded.
    seps = [value[: spans[0].start()]]
    seps += [value[a.end() : b.start()] for a, b in zip(spans, spans[1:])]
    seps += [value[spans[-1].end() :]]
    kinds = ["D" if t.isascii() and t.isdigit() else "A" for t in tokens]
    if any(k == "A" and not t.isalpha() for k, t in zip(kinds, tokens)):
        return None
    return tokens, seps, kinds


def _digits(token, style):
    if style == "raw":
        return token
    if not token.isascii() or not token.isdigit() or len(token) > 100:
        return None
    plain = token.lstrip("0") or "0"
    if style == "plain":
        return plain
    return plain.zfill(int(style))


def _affix_key(value):
    # Only case, repeated whitespace and a terminal period are presentational.
    # Currency, percentage, operators and other symbols remain meaningful.
    return re.sub(r"\s+", " ", value.strip().casefold()).removesuffix(".")


def _numeric(value):
    matches = list(NUMBER.finditer(value))
    if len(matches) != 1:
        return None
    m = matches[0]
    before, after = value[: m.start()], value[m.end() :]
    if any(ch.isdigit() for ch in before + after):
        return None
    # Operators/ranges must not become arbitrary decoration.
    # Alphabetic hyphens belong to an observed affix word, not a numeric range.
    # The word content still has to match an actual learned affix exactly.
    affixes = re.sub(r"(?<=[^\W\d_])-(?=[^\W\d_])", "", before.strip() + after.strip())
    if any(ch in "+-/\\" for ch in affixes):
        return None
    return before, m.group(), after


def _decimal(token, precision, style):
    try:
        n = Decimal(token)
        if not n.is_finite() or abs(n.adjusted()) > 100 or len(n.as_tuple().digits) > 100:
            return None
        with localcontext() as ctx:
            ctx.prec = 220
            rounded = n.quantize(Decimal(1).scaleb(-precision), rounding=ROUND_HALF_EVEN)
            out = format(rounded, "f")
        if style == "compact" and "." in out:
            out = out.rstrip("0").rstrip(".")
        return out
    except (InvalidOperation, ValueError, OverflowError):
        return None


def _apply(rule, value):
    if len(value) > MAX_VALUE_LENGTH:
        return None
    kind = rule["kind"]
    if kind == "literal":
        return rule["new"] if value == rule["old"] else None
    if kind == "replace":
        return value.replace(rule["old"], rule["new"]) if rule["old"] in value else None
    if kind == "normalize":
        out = value
        for op in rule["ops"]:
            if op in ("NFC", "NFKC"):
                out = unicodedata.normalize(op, out)
            elif op == "strip":
                out = out.strip()
            elif op == "spaces":
                out = re.sub(r"\s+", " ", out).strip()
            else:
                out = getattr(out, op)()
        return out
    if kind == "parts":
        parsed = _parts(value)
        if not parsed:
            return None
        tokens, separators, kinds = parsed
        if separators != rule["input_separators"] or kinds != rule["input_kinds"]:
            return None
        out = rule["output_separators"][0]
        for i, source in enumerate(rule["order"]):
            token = tokens[source]
            token = _digits(token, rule["styles"][i]) if kinds[source] == "D" else token
            if token is None:
                return None
            out += token + rule["output_separators"][i + 1]
        return out
    if kind == "numeric":
        parsed = _numeric(value)
        if not parsed:
            return None
        prefix, token, suffix = parsed
        if rule["affix_mode"] == "exact":
            if (prefix, suffix) != (rule["input_prefix"], rule["input_suffix"]):
                return None
        else:
            # Punctuation-only suffixes are exact (e.g. percent is meaningful).
            for found, wanted in ((prefix, rule["input_prefix"]), (suffix, rule["input_suffix"])):
                if _affix_key(wanted):
                    if _affix_key(found) != _affix_key(wanted):
                        return None
                elif found != wanted:
                    return None
        out = _decimal(token, rule["precision"], rule["style"])
        return None if out is None else rule["output_prefix"] + out + rule["output_suffix"]
    return None


def _derive(old, new):
    yield dict(kind="literal", old=old, new=new)
    ops = ["NFC", "NFKC", "strip", "spaces", "lower", "upper", "casefold"]
    for seq in [(op,) for op in ops] + [(a, b) for a, b in product(ops, repeat=2) if a != b]:
        rule = dict(kind="normalize", ops=list(seq))
        if _apply(rule, old) == new:
            yield rule
    # Repeated character/subsequence edits are learned from actual examples.
    for tag, a, b, c, d in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag in ("replace", "delete") and 0 < b - a <= 8 and d - c <= 8:
            rule = dict(kind="replace", old=old[a:b], new=new[c:d])
            if _apply(rule, old) == new:
                yield rule
            # One repeated code point can generalize differing run lengths.
            if d == c and len(set(old[a:b])) == 1:
                rule = dict(kind="replace", old=old[a], new="")
                if _apply(rule, old) == new:
                    yield rule
    a, b = _parts(old), _parts(new)
    if a and b and len(a[0]) == len(b[0]):
        for order in permutations(range(len(a[0]))):
            choices = []
            for target, source in enumerate(order):
                token, desired = a[0][source], b[0][target]
                if a[2][source] != b[2][target]:
                    choices = []
                    break
                if a[2][source] == "A":
                    styles = ["raw"] if token == desired else []
                else:
                    styles = [
                        style
                        for style in ["raw", "plain", str(len(desired))]
                        if _digits(token, style) == desired
                    ]
                if not styles:
                    choices = []
                    break
                choices.append(sorted(set(styles)))
            for styles in product(*choices) if choices else []:
                yield dict(
                    kind="parts",
                    input_separators=a[1],
                    input_kinds=a[2],
                    output_separators=b[1],
                    order=list(order),
                    styles=list(styles),
                )
    a, b = _numeric(old), _numeric(new)
    if a and b:
        for precision, style, affix_mode in product(
            range(9), ("fixed", "compact"), ("exact", "words")
        ):
            rule = dict(
                kind="numeric",
                input_prefix=a[0],
                input_suffix=a[2],
                output_prefix=b[0],
                output_suffix=b[2],
                precision=precision,
                style=style,
                affix_mode=affix_mode,
            )
            if _apply(rule, old) == new:
                yield rule


def _fit_base(frame, schema, labels):
    """Return JSON-compatible model; public labels include unchanged cells.

    No scoring against nonpublic rows. Generic rules need >=2 distinct dirty
    values and >=2 supporting rows. Literal rules need >=2 supporting rows.
    A contradictory application to ANY public cell rejects the rule.
    """
    _, columns, pairs = _pairs(frame, schema, labels)
    bycol = defaultdict(list)
    for p in pairs:
        bycol[p["column"]].append(p)
    accepted, diagnostics = [], {}
    for col in columns:
        examples = bycol[col]
        proposed = {}
        for p in examples:
            if p["old"] == p["new"] or max(len(p["old"]), len(p["new"])) > MAX_VALUE_LENGTH:
                continue
            for rule in _derive(p["old"], p["new"]):
                proposed[_dump(rule)] = rule
        rejected = Counter()
        candidates = sorted(proposed.items())
        overflow = max(0, len(candidates) - MAX_RULES_PER_COLUMN)
        # Bound is deterministic, independent of any test output or score.
        for _, rule in candidates[:MAX_RULES_PER_COLUMN]:
            support, harm = [], []
            for p in examples:
                output = _apply(rule, p["old"])
                if output is None or output == p["old"]:
                    continue
                (support if output == p["new"] else harm).append(p)
            distinct = len({p["old"] for p in support})
            if harm:
                rejected["public_counterexample"] += 1
                continue
            if len(support) < 2:
                rejected["fewer_than_two_public_supports"] += 1
                continue
            if rule["kind"] != "literal" and distinct < 2:
                rejected["fewer_than_two_distinct_inputs"] += 1
                continue
            spec = schema["columns"][col]
            representation = all(
                _missing(p["old"], spec) and _missing(p["new"], spec) for p in support
            )
            retained = 0
            for excluded in support:
                left = [p for p in support if p is not excluded]
                if len(left) >= 2 and (
                    rule["kind"] == "literal" or len({p["old"] for p in left}) >= 2
                ):
                    retained += 1
            identity = dict(column=col, program=rule)
            accepted.append(
                dict(
                    **identity,
                    rule_id=sha256(_dump(identity).encode()).hexdigest()[:20],
                    support_count=len(support),
                    distinct_support_values=distinct,
                    public_harm_count=0,
                    public_row_ids=sorted(p["row_id"] for p in support),
                    public_example_hash=sha256(_dump(support).encode()).hexdigest(),
                    representation_only=representation,
                    support_after_one_label_removal=retained,
                    support_after_one_label_removal_denominator=len(support),
                    diagnostic_note="Support stability only; not held-out performance or independent accuracy",
                    generalization="exact_original_literal_only"
                    if rule["kind"] == "literal"
                    else "column_pattern"
                )
            )
        diagnostics[col] = dict(
            public_cells=len(examples),
            public_changed=sum(p["old"] != p["new"] for p in examples),
            derived_programs=len(proposed),
            budget_omitted=overflow,
            rejection_counts=dict(rejected),
        )
    return dict(
        version=VERSION,
        source_group=SOURCE_GROUP,
        id_column=schema.get("id_column", "__rid__"),
        programs=accepted,
        schema_hash=sha256(_dump(schema).encode()).hexdigest(),
        public_training_hash=sha256(
            _dump(sorted(pairs, key=lambda p: (p["row_id"], p["column"]))).encode()
        ).hexdigest(),
        public_row_ids=sorted({p["row_id"] for p in pairs}),
        columns=diagnostics,
        limits=dict(
            max_rules_per_column=MAX_RULES_PER_COLUMN,
            max_value_length=MAX_VALUE_LENGTH,
            decimal_precisions=list(range(9)),
            required_support=2,
            required_distinct_generic_inputs=2,
        ),
        reads_test_reference=False,
        reads_other_method_outputs=False,
        uses_llm=False,
        supervision="shared_public_development_labels",
        limitations=[
            "In-sample qualification, not held-out reliability",
            "No calendar interpretation or date truth inferred",
            "Conflicting applicable programs abstain; no source priority",
            "No guarantee of output equivalence to any previous candidate source",
        ],
    )


def _numeric_value(value):
    parsed = _numeric(value)
    if parsed is None:
        return None
    try:
        value = Decimal(parsed[1])
        return value if value.is_finite() else None
    except InvalidOperation:
        return None


def _target_numeric_contract(examples, spec):
    values = sorted({p["new"] for p in examples if not _missing(p["new"], spec)})
    result = dict(
        enabled=False,
        formats=[],
        public_values=len(values),
        basis="all nonmissing public target values in this column",
    )
    if len(values) < 2 or any(NUMBER.fullmatch(v) is None for v in values):
        result["reason"] = "insufficient_or_mixed_numeric_target_evidence"
        return result
    formats = [
        dict(precision=p, style=s)
        for p, s in product(range(9), ("fixed", "compact"))
        if all(_decimal(v, p, s) == v for v in values)
    ]
    result.update(
        enabled=bool(formats),
        formats=formats,
        reason="consistent_public_target_formats" if formats else "target_format_conflict",
        public_values_hash=sha256(_dump(values).encode()).hexdigest(),
    )
    return result


DATE_PARTS = re.compile(r"^([0-9]{1,4})([-/.])([0-9]{1,4})\2([0-9]{1,4})$")


def _date_parts(value):
    m = DATE_PARTS.fullmatch(value)
    return ([m.group(1), m.group(3), m.group(4)], m.group(2)) if m else None


def _layout_valid(tokens, layout):
    assignments = dict(zip(layout, tokens))
    year_token = assignments["year"]
    if len(year_token) not in (2, 4):
        return False
    year = int(year_token)
    # A two-digit label does not identify a century. These four representatives
    # cover the Gregorian 400-year validity cycle; none is asserted as truth.
    years = [2000 + year, 2100 + year, 2200 + year, 2300 + year] if len(year_token) == 2 else [year]
    for candidate_year in years:
        try:
            date(candidate_year, int(assignments["month"]), int(assignments["day"]))
            return True
        except ValueError:
            pass
    return False


def _temporal_contract(col, spec, examples):
    roles = {str(spec.get(k, "")).casefold() for k in ("kind", "type", "semantic_type", "role")}
    declared = bool(spec.get("temporal")) or bool(
        roles & {"date", "datetime", "timestamp", "temporal"}
    )
    # Generic complete snake/camel tokens, never substring 'date' in candidate.
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", col)
    tokens = set(re.findall(r"[a-z]+", spaced.casefold()))
    named = bool(tokens & {"date", "datetime", "created", "updated", "timestamp"})
    result = dict(
        enabled=False,
        role_evidence="schema" if declared else "generic_field_role" if named else None,
        layouts=[],
        two_digit_year="century unspecified; valid in at least one compatible Gregorian century",
        selected_layout=None,
    )
    if (roles & {"time", "duration"} and not roles & {"date", "datetime", "timestamp"}) or (
        "time" in tokens and not named and not declared
    ):
        result["reason"] = "unsupported_time_only_role_for_calendar_guard"
        return result
    if not (declared or named):
        result["reason"] = "no_temporal_role"
        return result
    values = sorted({p["new"] for p in examples if not _missing(p["new"], spec)})
    parsed = [_date_parts(v) for v in values]
    if len(values) < 2 or any(p is None for p in parsed):
        result["reason"] = "insufficient_or_mixed_supported_date_formats"
        return result
    layouts = [
        list(order)
        for order in permutations(("year", "month", "day"))
        if all(_layout_valid(p[0], order) for p in parsed)
    ]
    result.update(
        enabled=bool(layouts),
        layouts=layouts,
        separators=sorted({p[1] for p in parsed}),
        reason="supported_layout_union" if layouts else "no_publicly_supported_layout",
        layout_ambiguous=len(layouts) > 1,
        selected_layout=layouts[0] if len(layouts) == 1 else None,
        public_target_values_hash=sha256(_dump(values).encode()).hexdigest(),
    )
    return result


def fit(frame, schema, labels):
    """Learn base programs, then annotate evidence-backed semantic guards.

    No additional labels, no lower support threshold, no baseline predictions.
    Semantic guards only remove unsupported values; they do not choose answers.
    """
    model = _fit_base(frame, schema, labels)
    _, columns, pairs = _pairs(frame, schema, labels)
    bycol = defaultdict(list)
    for pair in pairs:
        bycol[pair["column"]].append(pair)
    contracts = {}
    for col in columns:
        examples = bycol[col]
        spec = schema["columns"][col]
        contracts[col] = dict(
            numeric_target=_target_numeric_contract(examples, spec),
            temporal=_temporal_contract(col, spec, examples),
        )
    for rule in model["programs"]:
        supports = []
        for p in bycol[rule["column"]]:
            value = _apply(rule["program"], p["old"])
            if value is not None and value != p["old"] and value == p["new"]:
                supports.append(p)
        preserve = bool(supports) and all(
            _numeric_value(p["old"]) is not None
            and _numeric_value(p["old"]) == _numeric_value(p["new"])
            for p in supports
        )
        rule["semantic_guards"] = dict(
            numeric_value_preserving=preserve,
            numeric_value_preservation_basis="all actual public supports exactly Decimal-equal"
            if preserve
            else None,
        )
    model["semantic_contracts"] = contracts
    model["limits"]["support_thresholds_unchanged"] = True
    model["limitations"] += [
        "Temporal guard activates only with schema/name role plus public parseable target evidence",
        "Ambiguous supported date layouts form a disclosed union; no layout or two-digit-year century is silently selected",
        "Value-changing precision disagreement remains abstention",
        "Unknown affixes and single-example templates remain unqualified",
    ]
    return model


def _guarded_apply(rule, value, contracts):
    out = _apply(rule["program"], value)
    if out is None or out == value:
        return out, None
    if rule.get("semantic_guards", {}).get("numeric_value_preserving"):
        oldnum, newnum = _numeric_value(value), _numeric_value(out)
        if oldnum is None or newnum is None or oldnum != newnum:
            return None, "unlicensed_numeric_value_change"
    contract = contracts.get("numeric_target", {})
    if contract.get("enabled") and NUMBER.fullmatch(out):
        if not any(_decimal(out, f["precision"], f["style"]) == out for f in contract["formats"]):
            return None, "incompatible_public_target_representation"
    temporal = contracts.get("temporal", {})
    if temporal.get("enabled"):
        parsed = _date_parts(out)
        if (
            parsed is None
            or parsed[1] not in temporal["separators"]
            or not any(_layout_valid(parsed[0], order) for order in temporal["layouts"])
        ):
            return None, "outside_publicly_supported_date_layout"
    return out, None


def propose_with_audit(frame, schema, model):
    if (
        model["version"] != VERSION
        or model["schema_hash"] != sha256(_dump(schema).encode()).hexdigest()
    ):
        raise ValueError("program model version/schema mismatch")
    rows = _records(frame)
    cols = set(_columns(schema, rows))
    programs = defaultdict(list)
    for rule in model["programs"]:
        if rule["column"] in cols and not rule["representation_only"]:
            programs[rule["column"]].append(rule)
    output, reasons = [], Counter()
    idcol = model["id_column"]
    if any(idcol not in row for row in rows) or len({_text(row[idcol]) for row in rows}) != len(
        rows
    ):
        raise ValueError("unique stable row identifiers are required")
    for row in rows:
        for col, rules in programs.items():
            old = _text(row[col])
            alternatives = defaultdict(list)
            for rule in rules:
                value, semantic_reason = _guarded_apply(rule, old, model["semantic_contracts"][col])
                if semantic_reason:
                    reasons[semantic_reason] += 1
                if value is not None and value != old:
                    # Missing representation is shared export, never a vote.
                    if _missing(value, schema["columns"][col]):
                        reasons["missing_output_not_repair_candidate"] += 1
                    else:
                        alternatives[value].append(rule["rule_id"])
            if len(alternatives) == 1:
                new, ids = next(iter(alternatives.items()))
                output.append(
                    dict(
                        row_id=_text(row[idcol]),
                        column=col,
                        old_value=old,
                        new_value=new,
                        rule_ids=sorted(set(ids)),
                    )
                )
            elif len(alternatives) > 1:
                reasons["conflicting_program_outputs"] += 1
    return output, dict(
        proposals=len(output),
        abstention_counts=dict(reasons),
        representation_rules_not_voting=sum(r["representation_only"] for r in model["programs"]),
    )


def propose(frame, schema, model):
    """One merged proposal per cell, no keep vote and no S/U decision."""
    return propose_with_audit(frame, schema, model)[0]


_fit_previous = fit
_propose_previous = propose_with_audit
_temporal_previous = _temporal_contract
TOLERANCE = Decimal("1e-12")


def close_decimal(a, b):
    return (
        a is not None
        and b is not None
        and abs(a - b) <= TOLERANCE * max(Decimal(1), abs(a), abs(b))
    )


def numeric_bag(value):
    parsed = _date_parts(value)
    return sorted(int(t) for t in parsed[0]) if parsed else None


def structure(value):
    parsed = _parts(value)
    return (tuple(parsed[1]), tuple(parsed[2])) if parsed else None


def _temporal_contract(col, spec, examples):
    contract = _temporal_previous(col, spec, examples)
    if contract.get("enabled"):
        return contract
    observed = [p for p in examples if not _missing(p["new"], spec)]
    changed = [
        p
        for p in observed
        if p["old"] != p["new"]
        and numeric_bag(p["old"]) is not None
        and numeric_bag(p["old"]) == numeric_bag(p["new"])
    ]
    if (
        len({p["new"] for p in observed}) >= 2
        and len({p["old"] for p in changed}) >= 2
        and all(_date_parts(p["new"]) is not None for p in observed)
    ):
        inferred = _temporal_previous(col, {**spec, "temporal": True}, examples)
        if inferred.get("enabled"):
            inferred[
                "role_evidence"
            ] = "consistent_public_date_targets_and_content_preserving_examples"
            inferred["schema_was_modified"] = False
            return inferred
    return contract


def fit(frame, schema, labels):
    model = _fit_previous(frame, schema, labels)
    _, columns, pairs = _pairs(frame, schema, labels)
    rejected = []
    for col in columns:
        examples = [p for p in pairs if p["column"] == col]
        spec = schema["columns"][col]
        usable = [
            p for p in examples if not _missing(p["old"], spec) and not _missing(p["new"], spec)
        ]
        targets = [p["new"] for p in examples if not _missing(p["new"], spec)]
        shapes = {structure(v) for v in targets}
        uniform = bool(targets) and None not in shapes and len(shapes) == 1
        contracts = model["semantic_contracts"][col]
        contracts["uniform_target_structure"] = uniform
        if not uniform and not contracts["temporal"].get("enabled"):
            rejected += [
                r["rule_id"]
                for r in model["programs"]
                if r["column"] == col and r["program"]["kind"] == "parts"
            ]
        temporal = contracts["temporal"]
        temporal["content_preserving"] = (
            temporal.get("enabled", False)
            and bool(usable)
            and all(
                numeric_bag(p["old"]) is not None and numeric_bag(p["old"]) == numeric_bag(p["new"])
                for p in usable
            )
        )
        changed = [p for p in usable if p["old"] != p["new"]]
        numeric = dict(
            enabled=False,
            tolerance=str(TOLERANCE),
            known_affixes=[],
            basis="all public nonmissing pairs; scoped to observed decorated raw inputs",
        )
        if (
            len(changed) >= 2
            and len({p["old"] for p in changed}) >= 2
            and contracts["numeric_target"].get("enabled")
            and usable
            and all(
                NUMBER.fullmatch(p["new"])
                and close_decimal(_numeric_value(p["old"]), _numeric_value(p["new"]))
                for p in usable
            )
        ):
            affixes = sorted(
                {
                    (_affix_key(_numeric(p["old"])[0]), _affix_key(_numeric(p["old"])[2]))
                    for p in usable
                    if _numeric(p["old"])
                    and (_numeric(p["old"])[0].strip() or _numeric(p["old"])[2].strip())
                }
            )
            numeric.update(
                enabled=bool(affixes),
                known_affixes=[list(x) for x in affixes],
                public_support=len(changed),
                distinct_inputs=len({p["old"] for p in changed}),
                affix_counts=dict(
                    Counter(
                        _dump(
                            [_affix_key(_numeric(p["old"])[0]), _affix_key(_numeric(p["old"])[2])]
                        )
                        for p in usable
                        if _numeric(p["old"])
                    )
                ),
            )
            if affixes:
                identity = dict(
                    column=col, program=dict(kind="numeric_family", contract=dict(numeric))
                )
                rule_id = sha256(_dump(identity).encode()).hexdigest()[:20]
                numeric["rule_id"] = rule_id
                model["programs"].append(
                    dict(
                        **identity,
                        rule_id=rule_id,
                        representation_only=False,
                        support_count=len(changed),
                        distinct_support_values=len({p["old"] for p in changed}),
                        public_row_ids=sorted(p["row_id"] for p in changed),
                        public_harm_count=0,
                        shared_family_support_not_independent_affix_validation=True
                    )
                )
        contracts["numeric_content"] = numeric
    model["programs"] = [r for r in model["programs"] if r["rule_id"] not in rejected]
    model["heterogeneous_reorder_rejections"] = rejected
    model["limitations"] += [
        "Content contracts are supervised development hypotheses, not universal hard truth",
        "Observed affixes share column-family support; unseen affixes remain unqualified",
        "Calendar structure may be inferred from public targets without field-name aliasing",
    ]
    return model


def numeric_scope(old, contract):
    parsed = _numeric(old)
    return bool(
        contract.get("enabled")
        and parsed
        and (parsed[0].strip() or parsed[2].strip())
        and [_affix_key(parsed[0]), _affix_key(parsed[2])] in contract["known_affixes"]
    )


def candidate_verdict(model, column, old, new):
    """Same predicate for every source; no votes, ranking or wrong confirmation."""
    contracts = model["semantic_contracts"].get(column, {})
    temporal = contracts.get("temporal", {})
    if temporal.get("content_preserving") and _date_parts(old):
        parsed = _date_parts(new)
        if (
            not parsed
            or parsed[1] not in temporal["separators"]
            or not any(_layout_valid(parsed[0], layout) for layout in temporal["layouts"])
        ):
            return "invalid_supported_calendar_representation"
        if numeric_bag(old) != numeric_bag(new):
            return "unlicensed_calendar_content_change"
    numeric = contracts.get("numeric_content", {})
    if numeric_scope(old, numeric):
        if not NUMBER.fullmatch(new):
            return "decorated_output_outside_public_numeric_format"
        if not close_decimal(_numeric_value(old), _numeric_value(new)):
            return "unlicensed_numeric_content_change"
        if not any(
            _decimal(new, f["precision"], f["style"]) == new
            for f in contracts["numeric_target"]["formats"]
        ):
            return "outside_public_numeric_representation"
    return None


def propose_with_audit(frame, schema, model):
    prior, audit = _propose_previous(frame, schema, model)
    bycell = defaultdict(lambda: defaultdict(list))
    for proposal in prior:
        if (
            candidate_verdict(
                model, proposal["column"], proposal["old_value"], proposal["new_value"]
            )
            is None
        ):
            bycell[proposal["row_id"], proposal["column"]][proposal["new_value"]] += proposal[
                "rule_ids"
            ]
    indexed = {_text(row[model["id_column"]]): row for row in _records(frame)}
    for rid, row in indexed.items():
        for column, contracts in model["semantic_contracts"].items():
            old = _text(row[column])
            numeric = contracts["numeric_content"]
            if not numeric_scope(old, numeric):
                continue
            token = _numeric(old)[1]
            for form in contracts["numeric_target"]["formats"]:
                value = _decimal(token, form["precision"], form["style"])
                if (
                    value is not None
                    and value != old
                    and candidate_verdict(model, column, old, value) is None
                ):
                    bycell[rid, column][value].append(numeric["rule_id"])
    output = []
    for (rid, column), choices in sorted(bycell.items()):
        if len(choices) == 1:
            value, ids = next(iter(choices.items()))
            output.append(
                dict(
                    row_id=rid,
                    column=column,
                    old_value=_text(indexed[rid][column]),
                    new_value=value,
                    rule_ids=sorted(set(ids)),
                )
            )
        else:
            audit["abstention_counts"]["family_program_disagreement"] = (
                audit["abstention_counts"].get("family_program_disagreement", 0) + 1
            )
    audit["proposals"] = len(output)
    return output, audit
