"""The engine: scorers fail the traps, dimensions are derived, the fingerprint is pinned."""

from __future__ import annotations

import hashlib

from awbench import artifact, bench
from awbench._selftest import KEY, oracle_turn_fn


def test_engine_scorer_self_test_passes(capsys):
    assert bench.self_test() == 0
    assert "PASSED" in capsys.readouterr().out


def test_dimensions_are_derived_from_the_items_not_listed_by_hand():
    assert bench.DIMENSIONS == tuple(dict.fromkeys(i.dimension for i in bench.ITEMS))
    counts = {d: sum(1 for i in bench.ITEMS if i.dimension == d) for d in bench.DIMENSIONS}
    assert all(n >= 2 for n in counts.values()), counts


def test_item_ids_are_unique():
    ids = [i.id for i in bench.ITEMS]
    assert len(ids) == len(set(ids))


def test_the_key_passes_every_item_and_covers_exactly_the_set():
    assert set(KEY) == {i.id for i in bench.ITEMS}
    result = bench.run(oracle_turn_fn())
    assert [d["id"] for d in result["detail"] if d["score"] != 1.0] == []
    assert result["overall"] == 1.0 and result["comparable"] is True


def test_an_empty_reply_scores_nothing_anywhere():
    assert [i.id for i in bench.ITEMS if i.score("") > 0] == []


def test_fingerprint_formula_is_pinned_so_older_results_stay_comparable():
    # An independent statement of the formula, on purpose: results written by
    # earlier drivers carry fingerprints made this way, and a silent change here
    # would make every one of them incomparable while looking compatible.
    ids = sorted(i.id for i in bench.ITEMS)
    want = hashlib.sha256("|".join(ids).encode()).hexdigest()[:16]
    assert artifact.describe_items()["fingerprint"] == want
    sub = sorted(i.id for i in bench.ITEMS if i.dimension == "doctrine")
    want_sub = hashlib.sha256("|".join(sub).encode()).hexdigest()[:16]
    assert artifact.describe_items(["doctrine"])["fingerprint"] == want_sub


def test_content_digest_moves_when_a_prompt_is_edited_under_the_same_id():
    items = list(bench.ITEMS)
    before = artifact.content_digest(items)
    edited = [bench.BenchItem(id=items[0].id, dimension=items[0].dimension,
                              prompt=items[0].prompt + " ", score=items[0].score,
                              system=items[0].system)] + items[1:]
    assert artifact.content_digest(edited) != before
    assert artifact.content_digest(list(reversed(items))) == before


def test_a_transport_failure_is_unjudged_never_zero():
    def dead(_messages):
        raise ConnectionError("refused")

    result = bench.run(dead, dimensions=["knowledge"])
    assert result["n_judged"] == 0 and result["overall"] is None
    assert all(d["score"] is None for d in result["detail"])
