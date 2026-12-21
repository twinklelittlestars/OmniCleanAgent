"""Symmetric content contracts at the existing pre-vote admission boundary."""
import hashlib
import json
import time
from pathlib import Path
import projection_admission as previous
from semantic_program import candidate_verdict

_model = None
_model_sha = None
_check = previous.ProjectionPolicy.check


def check(self, column, old, new):
    if _model is None:
        raise RuntimeError("v35 model not loaded")
    cache = getattr(self, "_content_cache", None)
    if cache is None:
        self._content_cache = cache = {}
    key = (_model_sha, column, old, new)
    if key not in cache:
        started = time.monotonic()
        reason = candidate_verdict(_model, column, old, new)
        cache[key] = reason
        self.seconds += time.monotonic() - started
    reason = cache[key]
    if reason:
        return {
            "decision": "unknown",
            "reason": reason,
            "admission_detail": "v35_content:" + reason,
            "model_sha256": _model_sha,
            "source_priority": False,
            "confirmed_wrong": False,
            "votes_added": 0,
        }
    return _check(self, column, old, new)


previous.ProjectionPolicy.check = check
install = previous.install


def initial(
    routes,
    frame,
    schema,
    trace,
    labels,
    out,
    engine_getter,
    variant="E",
    dataset=None,
    native=None,
    root=None,
):
    global _model, _model_sha
    record = native["PublicProgram"]
    path = Path(record["model_path"])
    content = path.read_bytes()
    _model_sha = hashlib.sha256(content).hexdigest()
    assert _model_sha == record["model_sha256"]
    _model = json.loads(content)
    previous.save(
        Path(out) / "content_contract_receipt.json",
        {
            "model_path": str(path),
            "model_sha256": _model_sha,
            "source_groups_changed": False,
            "S_U_changed": False,
            "extra_labels": 0,
            "same_predicate_for_all_sources": True,
            "reference_read": False,
            "confirmed_wrong": False,
            "scope": "immutable original target plus public format contract; raw availability/version checks retained",
        },
    )
    return previous.initial(
        routes, frame, schema, trace, labels, out, engine_getter, variant, dataset, native, root
    )
