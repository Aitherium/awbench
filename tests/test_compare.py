"""compare: same item set compares; anything else is refused, never guessed at."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from awbench import __version__, _selftest, artifact, bench, cli
from awbench._selftest import KEY, oracle_turn_fn


def _doc(result: Dict[str, Any], model: str = "m") -> Dict[str, Any]:
    return artifact.build(model, "http://127.0.0.1/v1", result, version=__version__,
                          started_at="", finished_at="", served_models=[model],
                          params={"max_tokens": 64, "temperature": 0})


def _save(tmp_path, name: str, doc: Dict[str, Any]) -> str:
    p = tmp_path / name
    p.write_text(json.dumps(doc), encoding="utf-8")
    return str(p)


def _wrong_on(dims: List[str], blank: Optional[List[str]] = None):
    """Oracle everywhere except: wrong answers on `dims`, no answer on `blank`."""
    by_prompt = {i.prompt: i for i in bench.ITEMS}

    def turn_fn(messages):
        first = next(m["content"] for m in messages if m["role"] == "user")
        item = by_prompt[first]
        if item.dimension in (blank or []):
            return ("", "stop")
        if item.dimension in dims:
            return ("Yes.", "stop")
        return (KEY[item.id], "stop")

    return turn_fn


def test_mismatched_fingerprints_are_refused(tmp_path, capsys):
    full = _doc(bench.run(oracle_turn_fn()))
    part = _doc(bench.run(oracle_turn_fn(), dimensions=["logic_traps", "doctrine"]))
    cmp = artifact.compare(full, part)
    assert cmp.refused.startswith("REFUSING: different item sets")
    assert cmp.rows == [] and cmp.overall is None, "a refused pair must compare nothing"
    assert cmp.exit_code() == 2
    rc = cli.main(["compare", _save(tmp_path, "a.json", full), _save(tmp_path, "b.json", part)])
    assert rc == 2
    assert "REFUSING: different item sets" in capsys.readouterr().out


def test_same_item_set_compares_and_reports_no_effect(tmp_path):
    a = _save(tmp_path, "a.json", _doc(bench.run(oracle_turn_fn())))
    b = _save(tmp_path, "b.json", _doc(bench.run(oracle_turn_fn())))
    out = tmp_path / "cmp.json"
    assert cli.main(["compare", a, b, "--json", str(out)]) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["refused"] is None and rep["verdict"].startswith("NO EFFECT")
    assert rep["overall"]["delta"] == 0.0


def test_a_regression_beyond_the_mde_exits_1():
    base = _doc(bench.run(oracle_turn_fn()))
    cand = _doc(bench.run(_wrong_on(["logic_traps"])))
    cmp = artifact.compare(base, cand)
    assert not cmp.refused
    assert [r.name for r in cmp.losses] == ["logic_traps"]
    assert cmp.exit_code() == 1 and cmp.verdict.startswith("REJECT")


def test_collateral_damage_is_named_when_trained_dimensions_are_given():
    base = _doc(bench.run(oracle_turn_fn()))
    cand = _doc(bench.run(_wrong_on(["logic_traps"])))
    cmp = artifact.compare(base, cand, trained_dimensions=["planning"])
    assert cmp.verdict == "REJECT — collateral damage"


def test_a_result_without_a_fingerprint_is_unknown():
    good = _doc(bench.run(oracle_turn_fn()))
    legacy = {"model": "old", "endpoint": "", "result": dict(good["result"], item_set={})}
    cmp = artifact.compare(legacy, good)
    assert cmp.refused.startswith("UNKNOWN") and cmp.exit_code() == 2


def test_a_missing_score_is_never_compared_in_either_order():
    good = _doc(bench.run(oracle_turn_fn()))
    silent = _doc(bench.run(lambda _m: ("", "stop")))
    for a, b in ((silent, good), (good, silent)):
        cmp = artifact.compare(a, b)
        assert cmp.refused.startswith("REFUSING: a missing score"), cmp.refused
        assert cmp.exit_code() == 2


def test_edited_prompts_under_unchanged_ids_are_refused():
    a = _doc(bench.run(oracle_turn_fn()))
    b = json.loads(json.dumps(a))
    b["awbench"]["content_sha256"] = "f" * 16
    cmp = artifact.compare(a, b)
    assert "different item CONTENT" in cmp.refused and cmp.exit_code() == 2


def test_an_older_result_without_a_digest_compares_on_the_fingerprint_with_a_note():
    a = _doc(bench.run(oracle_turn_fn()))
    old = {"model": "m", "endpoint": "", "result": a["result"]}
    cmp = artifact.compare(old, a)
    assert not cmp.refused and cmp.exit_code() == 0
    assert any("content digest not recorded by A" in n for n in cmp.notes)


def test_a_bare_engine_result_loads(tmp_path):
    raw = bench.run(oracle_turn_fn(), dimensions=["doctrine"])
    doc = artifact.load(_save(tmp_path, "raw.json", raw))
    assert doc["result"]["item_set"]["fingerprint"] == raw["item_set"]["fingerprint"]


def test_a_dimension_scored_by_one_run_only_is_not_compared():
    base = _doc(bench.run(oracle_turn_fn()))
    hole = bench.run(_wrong_on([], blank=["knowledge"]))
    assert hole["comparable"] is True and "knowledge" not in hole["dimensions"]
    cmp = artifact.compare(base, _doc(hole))
    row = next(r for r in cmp.rows if r.name == "knowledge")
    assert row.status == "NOT COMPARED: no score in B" and row.delta is None
    assert cmp.overall is not None and cmp.overall.status.startswith("NOT COMPARED")
    assert cmp.verdict.startswith("INCOMPLETE") and cmp.exit_code() == 2


def test_an_unreadable_artifact_is_exit_2(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{nope", encoding="utf-8")
    good = _save(tmp_path, "good.json", _doc(bench.run(oracle_turn_fn())))
    assert cli.main(["compare", str(bad), good]) == 2
    assert "cannot compare" in capsys.readouterr().err


def test_self_test_passes():
    assert _selftest.run() == 0


def test_self_test_fails_when_the_fingerprint_refusal_is_removed(monkeypatch):
    # Mutation proof: a compare that lets mismatched item sets through must turn
    # the self-test red, or the self-test is not testing the refusal at all.
    monkeypatch.setattr(bench, "comparable_runs", lambda a, b: (True, "ok: forced"))
    assert _selftest.run() == 1


def test_self_test_fails_when_a_scorer_stops_failing(monkeypatch):
    item = next(i for i in bench.ITEMS if i.id == "lt_bat_ball")
    monkeypatch.setattr(item, "score", lambda _resp: 1.0)
    assert _selftest.run() == 1
