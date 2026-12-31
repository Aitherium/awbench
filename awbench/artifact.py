"""Result artifacts: what a run writes, and the rules for comparing two of them.

An artifact is the JSON a run leaves behind:

    {"model": ..., "endpoint": ..., "result": <bench.run() output>,
     "awbench": {"version", "schema", "content_sha256", "served_models", ...}}

`result` is exactly what the engine returns, so files written by earlier
drivers of this benchmark (the same three top-level keys, no `awbench` block)
still load and still compare on the fingerprint rule.

THE COMPARISON RULES, in the order they are applied:

1. The item-set FINGERPRINTS must match (`bench.comparable_runs`). A count
   match proves nothing -- swap an item and the count holds -- so the
   fingerprint is over the scored ids themselves. A result without one is
   UNKNOWN and refused: an old file is where you most want to be told you
   cannot tell.
2. When both runs recorded a CONTENT digest, the digests must match. The
   fingerprint covers ids, not prompts: an item edited under the same id keeps
   the fingerprint and changes the measurement.
3. Neither run may be missing its score. `overall` is None when the engine
   judged nothing, or too little to be a measurement; a missing score is never
   compared, and never read as a zero.
4. A dimension scored by only one run is NOT COMPARED, and says so. The overall
   is compared only when both runs averaged the same dimensions.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from awbench import bench

#: Bumped when the artifact layout changes in a way a reader must know about.
SCHEMA = 1


class ArtifactError(Exception):
    """An artifact could not be read. Never a pass and never a zero."""


def content_digest(items: Iterable[Any]) -> str:
    """sha256 (16 hex) over exactly what each item SENDS: id, system, prompt, follow-ups.

    Order-independent, like the fingerprint. The scorer is code and cannot be
    hashed meaningfully; what a model is ASKED can be, and that is what an
    edited-in-place item changes.
    """
    h = hashlib.sha256()
    for item in sorted(items, key=lambda i: i.id):
        row = [item.id, item.system, item.prompt, list(item.follow_ups)]
        h.update(json.dumps(row, ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def items_of(result: Dict[str, Any]) -> List[Any]:
    """The items a result actually ran, read from its own detail rows.

    Every chosen item leaves exactly one detail row, scored or unjudged, so the
    rows ARE the item set -- deriving it here means no second selection rule
    can disagree with the engine's.

    Raises:
        ArtifactError: a row names an id this version does not carry.
    """
    by_id = {i.id: i for i in bench.ITEMS}
    ids = [str(row.get("id")) for row in result.get("detail") or []]
    unknown = sorted(x for x in ids if x not in by_id)
    if unknown:
        raise ArtifactError(f"the result names item id(s) this awbench does not carry: "
                            f"{unknown[:6]}")
    return [by_id[x] for x in ids]


def build(model: str, endpoint: str, result: Dict[str, Any], *, version: str,
          started_at: str, finished_at: str, served_models: Iterable[str],
          params: Dict[str, Any]) -> Dict[str, Any]:
    """The artifact a run writes. `endpoint` must already be redacted."""
    served = sorted({s for s in served_models if s})
    return {
        "model": model,
        "endpoint": endpoint,
        "result": result,
        "awbench": {
            "version": version,
            "schema": SCHEMA,
            "content_sha256": content_digest(items_of(result)),
            "started_at": started_at,
            "finished_at": finished_at,
            # What the endpoint SAID answered. A gateway can route a request to a
            # stand-in model; a row that names one model and was answered by
            # another measures the other one.
            "served_models": served,
            "attribution": attribution(model, served),
            "params": dict(params),
        },
    }


def attribution(model: str, served: List[str]) -> str:
    """`matches` | `mismatch` | `unattributed` -- did the named model answer?"""
    if not served:
        return "unattributed"
    return "matches" if all(s == model for s in served) else "mismatch"


def load(path: str) -> Dict[str, Any]:
    """Read an artifact (or a bare engine result) into the wrapper shape.

    Raises:
        ArtifactError: unreadable, not JSON, or not shaped like a result.
    """
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise ArtifactError(f"{path}: cannot read ({exc})") from exc
    except ValueError as exc:
        raise ArtifactError(f"{path}: not JSON ({exc})") from exc
    if not isinstance(doc, dict):
        raise ArtifactError(f"{path}: not a JSON object")
    if "result" not in doc and "item_set" in doc:
        doc = {"model": "", "endpoint": "", "result": doc}
    result = doc.get("result")
    if not isinstance(result, dict):
        raise ArtifactError(f"{path}: no `result` object -- not an awbench artifact")
    meta = doc.get("awbench")
    if meta is not None and not isinstance(meta, dict):
        raise ArtifactError(f"{path}: `awbench` metadata must be a JSON object")
    return doc


@dataclass
class DimensionRow:
    """One dimension of a comparison. `a`/`b` None means that run has no score."""

    name: str
    a: Optional[float]
    b: Optional[float]
    delta: Optional[float]
    status: str


@dataclass
class Comparison:
    """The verdict of `compare`. `refused` set means nothing was compared."""

    refused: str = ""
    fingerprint: str = ""
    notes: List[str] = field(default_factory=list)
    rows: List[DimensionRow] = field(default_factory=list)
    overall: Optional[DimensionRow] = None
    mde: float = 0.0
    verdict: str = ""
    report: Dict[str, Any] = field(default_factory=dict)

    @property
    def losses(self) -> List[DimensionRow]:
        return [r for r in self.rows if r.status == "LOSS"]

    @property
    def not_compared(self) -> List[DimensionRow]:
        return [r for r in self.rows if r.status.startswith("NOT COMPARED")]

    def exit_code(self) -> int:
        """0 compared, nothing regressed · 1 a measured regression · 2 refused/incomplete.

        A measured loss outranks an incomplete comparison: what WAS compared
        regressed, and that is a fact whatever else is missing.
        """
        if self.refused:
            return 2
        if self.losses:
            return 1
        if self.not_compared:
            return 2
        return 0

    def to_dict(self) -> Dict[str, Any]:
        def row(r: Optional[DimensionRow]) -> Optional[Dict[str, Any]]:
            if r is None:
                return None
            return {"dimension": r.name, "a": r.a, "b": r.b, "delta": r.delta,
                    "status": r.status}

        return {"refused": self.refused or None, "fingerprint": self.fingerprint,
                "notes": list(self.notes), "mde": self.mde, "verdict": self.verdict,
                "dimensions": [row(r) for r in self.rows], "overall": row(self.overall),
                "exit_code": self.exit_code()}


def _score_summary(label: str, result: Dict[str, Any]) -> str:
    n = result.get("n_items")
    judged = result.get("n_judged")
    unjudged = len(result.get("unjudged") or [])
    return (f"{label} has no score (judged {judged} of {n}, {unjudged} unjudged, "
            f"comparable={result.get('comparable')})")


def compare(a_doc: Dict[str, Any], b_doc: Dict[str, Any],
            trained_dimensions: Optional[List[str]] = None) -> Comparison:
    """Compare run B against run A (A is the baseline; deltas are B - A)."""
    ra, rb = a_doc["result"], b_doc["result"]
    out = Comparison()

    ok, reason = bench.comparable_runs(ra, rb)
    if not ok:
        out.refused = reason
        return out
    out.fingerprint = reason

    da = (a_doc.get("awbench") or {}).get("content_sha256")
    db = (b_doc.get("awbench") or {}).get("content_sha256")
    if da and db and da != db:
        out.refused = (f"REFUSING: same item ids, different item CONTENT ({da} vs {db}) -- "
                       "a prompt was edited under an unchanged id, so these numbers come "
                       "from different questions")
        return out
    if not (da and db):
        missing = " and ".join(x for x, d in (("A", da), ("B", db)) if not d)
        out.notes.append(f"content digest not recorded by {missing}: the fingerprint proves "
                         "the item ids, not the prompts")

    missing_score = [_score_summary(x, r) for x, r in (("A", ra), ("B", rb))
                     if r.get("overall") is None]
    if missing_score:
        out.refused = ("REFUSING: a missing score is never compared -- "
                       + "; ".join(missing_score))
        return out

    for label, doc in (("A", a_doc), ("B", b_doc)):
        meta = doc.get("awbench") or {}
        if meta.get("attribution") == "mismatch":
            out.notes.append(f"{label} names {doc.get('model')!r} but the endpoint reported "
                             f"serving {meta.get('served_models')}: that row measures them")
    pa = (a_doc.get("awbench") or {}).get("params") or {}
    pb = (b_doc.get("awbench") or {}).get("params") or {}
    for key in ("max_tokens", "temperature"):
        if key in pa and key in pb and pa[key] != pb[key]:
            out.notes.append(f"{key} differs ({pa[key]} vs {pb[key]}): truncation and "
                             "sampling move scores on their own")

    rep = bench.regression_report(ra, rb, trained_dimensions)
    out.report = rep
    out.mde = rep["mde"]
    gains = {d for d, _ in rep["gains"]}
    losses = {d for d, _ in rep["losses"]}
    dims_a = ra.get("dimensions") or {}
    dims_b = rb.get("dimensions") or {}
    for dim in sorted(set(dims_a) | set(dims_b)):
        a, b = dims_a.get(dim), dims_b.get(dim)
        if a is None or b is None:
            side = "A" if a is None else "B"
            out.rows.append(DimensionRow(dim, a, b, None, f"NOT COMPARED: no score in {side}"))
            continue
        delta = round(b - a, 4)
        status = "GAIN" if dim in gains else "LOSS" if dim in losses else "within MDE"
        out.rows.append(DimensionRow(dim, a, b, delta, status))

    oa, ob = ra.get("overall"), rb.get("overall")
    if set(dims_a) != set(dims_b):
        out.overall = DimensionRow("overall", oa, ob, None,
                                   "NOT COMPARED: the runs averaged different dimensions")
        out.verdict = ("INCOMPLETE -- "
                       + ", ".join(r.name for r in out.not_compared)
                       + " scored in only one run")
        if losses:
            out.verdict = rep["verdict"] + " (on the dimensions both runs scored)"
        return out
    net = round(ob - oa, 4)
    overall_status = ("GAIN" if net > out.mde else "LOSS" if net < -out.mde
                      else "within MDE")
    out.overall = DimensionRow("overall", oa, ob, net, overall_status)
    out.verdict = rep["verdict"]
    return out


def render(cmp: Comparison, a_doc: Dict[str, Any], b_doc: Dict[str, Any]) -> List[str]:
    """Human-readable lines for a comparison."""
    lines: List[str] = []
    for label, doc in (("A", a_doc), ("B", b_doc)):
        r = doc["result"]
        lines.append(f"{label}: {doc.get('model') or '(no model recorded)'}  "
                     f"overall {_fmt(r.get('overall'))}  judged {r.get('n_judged')}/"
                     f"{r.get('n_items')}  MDE {_fmt(r.get('min_detectable_effect'))}")
    if cmp.refused:
        lines.append(cmp.refused)
        return lines
    lines.append(f"item set: {cmp.fingerprint}")
    for n in cmp.notes:
        lines.append(f"note: {n}")
    width = max([len(r.name) for r in cmp.rows] + [len("overall")])
    lines.append(f"  {'dimension'.ljust(width)}       A        B    delta  status")
    for r in cmp.rows + ([cmp.overall] if cmp.overall else []):
        lines.append(f"  {r.name.ljust(width)}  {_fmt(r.a):>7}  {_fmt(r.b):>7}  "
                     f"{_fmt(r.delta, signed=True):>7}  {r.status}")
    lines.append(f"MDE {cmp.mde:.4f} (a delta below it is one item flipping, not a result)")
    lines.append(f"verdict: {cmp.verdict}")
    return lines


def _fmt(v: Optional[float], signed: bool = False) -> str:
    if v is None:
        return "--"
    return f"{v:+.4f}" if signed else f"{v:.4f}"


class _ProbeError(Exception):
    """Raised by the probe turn function; the engine records it as unjudged."""


def _probe(_messages: List[Dict[str, str]]) -> Tuple[str, str]:
    raise _ProbeError("item-set probe: no model is called")


def describe_items(dimensions: Optional[List[str]] = None) -> Dict[str, Any]:
    """What an item set IS, in exactly the terms a result records.

    Computed by running the ENGINE with a turn function that answers nothing,
    so the fingerprint printed here is the one `run` writes by construction --
    a second copy of the formula is a second source of truth, and the whole
    point of printing it is that a stranger can match it against a file.
    """
    res = bench.run(_probe, dimensions=dimensions)
    items = items_of(res)
    counts: Dict[str, int] = {}
    for i in items:
        counts[i.dimension] = counts.get(i.dimension, 0) + 1
    return {
        "n": res["item_set"]["n"],
        "fingerprint": res["item_set"]["fingerprint"],
        "content_sha256": content_digest(items),
        "dimensions": dict(sorted(counts.items())),
        "ids": sorted(i.id for i in items),
    }


def unknown_dimensions(dimensions: Optional[List[str]]) -> List[str]:
    """Names in a dimension filter that the item set does not carry.

    The engine ignores an unknown name silently, so a typo would score a smaller
    set than the one asked for while looking like a complete run.
    """
    return sorted(set(dimensions or []) - set(bench.DIMENSIONS))
