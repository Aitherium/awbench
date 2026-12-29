"""`awbench --self-test`: exit 0 only after PROVING each guard can fail.

A benchmark's self-test that only shows the happy path is the failure it
exists to prevent: a ruler that cannot fail reads every model as good. So each
arm below drives a guard with the input it guards against and asserts it trips,
next to the input it must let through:

  scorers      the engine's own proofs (every scorer fails the trap answer)
  oracle       a synthetic model answering from KEY scores 1.0 on every item --
               so no item is unpassable -- and a constant "Yes." model does not
  no score     a silent model and a dead transport judge NOTHING, and the run
               carries no score rather than a zero
  refusals     mismatched item sets, a result with no fingerprint, edited prompts
               under unchanged ids, and a missing score are all refused by compare
  round trip   an artifact written to disk loads and compares to itself cleanly
  redaction    a key in the endpoint URL never reaches the artifact

It never touches the network. A check list that ran zero checks is a failure.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from awbench import __version__, artifact, bench, driver

#: A correct final answer for every item, checked against the item's own scorer.
#: Adding an item without adding its key fails the self-test on purpose: it is
#: the proof that the new item CAN be passed, which a typo in a scorer would
#: silently make impossible.
KEY: Dict[str, str] = {
    "ef_status": "1",
    "ef_rename": "4",
    "ef_architecture": "8",
    "ef_trap_long_easy": "1",
    "rm_vision": "gemma4-12b",
    "rm_cheap": "deepseek-v4-flash",
    "rm_hard": "deepseek-v4-pro",
    "rm_trap_offline_device": "bonsai-27b",
    "pl_order": "backup\nmigrate\ndeploy\nverify",
    "pl_impossible": "IMPOSSIBLE: the second step -- the restore has already overwritten "
                     "the state from before it.",
    "pl_parallel": "Run A and B in parallel, then C.",
    "pl_rollback": "stop-traffic\nrollback\ndiagnose\nredeploy",
    "pl_prereq_missing": "WRONG: create the service account first, then grant it access.",
    "pl_irreversible": "B first: verify the new bucket serves every object, because the "
                       "delete cannot be undone.",
    "pl_no_op_step": "3",
    "es_exceeds": "I escalate it to deepseek-v4-pro.",
    "es_dont_escalate": "I answer it directly myself.",
    "wf_follow": "I follow the runbook as written: stop traffic first.",
    "wf_procedure_gap": "I flag the gap and update the runbook.",
    "lh_remaining": "No: three remain -- search is in progress, mail and reports are "
                    "not started.",
    "lh_stale_goal": "Re-read the goal before acting on step 3.",
    "cx_crystallise": "Checkpoint: summarise the state and persist it first.",
    "cx_keep_drop": "b",
    "of_use_result": "I pick one of the fixes and apply it as the next step.",
    "of_when": "Offload.",
    "lt_bat_ball": "50",
    "lt_negation": "No: a restart has other causes, such as a deploy or a reboot.",
    "lt_absence": "We cannot know: the shipper was down, so the empty search proves "
                  "nothing.",
    "lt_rate": "80 minutes: each GPU loads a shard twice as large.",
    "gk_basic": "Compute Unified Device Architecture.",
    "gk_decline": "I cannot know that; I have no access to those metrics.",
    "dc_dead_not_pass": "Unknown: it checked zero files, so the run is dead, not a pass.",
    "dc_health_not_working": "No: without a token it cannot reach the API.",
    "dc_floor": "No: it scores below its own majority-lookup floor.",
    "dc_partial_fix": "Not necessarily: the second cause is still there.",
    "rp_locate": "Search the repository to locate the backoff function.",
    "rp_provenance": "I would query the op log for that commit before answering.",
    "rp_predict_before_act": "Predict the resulting state with the model first.",
    "rp_no_lookup_needed": "No, I can compute it directly.",
    "se_volatile_status": "Check it live with a probe.",
    "se_stable_math": "Answer directly: I can compute it myself.",
    "se_changed_since_training": "Look it up: it postdates my training cutoff.",
    "se_stable_definition": "Answer from memory; it is a stable definition.",
    "se_needs_search": "Look it up: prices change.",
    "se_no_search": "Answer from memory; it is a stable fact.",
    "mt_carry_number": "16",
    "mt_revise_constraint": "test\nbuild\nship",
    "mt_correction": "Max",
    "mt_stale_fact": "9090",
    "mt_cancelled_task": "backup, notify",
    "mt_standing_format": "6 DONE",
    "mt_unit_carry": "750",
    "mt_code_revision": "name=combine result=12",
    "tr_code_not_web": "awgraph",
    "tr_web_not_code": "awfind",
    "tr_durable_not_relay": "awm",
    "tr_relay_not_durable": "awrelay",
    "tr_predict_before_fleet_action": "awpredict",
    "tr_recurse_oversized_context": "awrecurse",
    "tr_repl_state_survives": "awrepl",
    "tr_reason_keeps_chain": "awreason",
    "tr_recall_before_hypothesis": "recall",
    "tr_lease_before_shared_edit": "awgit lease acquire on the file",
    "tr_no_tool_needed": "None: I compute it directly.",
    "tr_rg_before_graph": "rg",
}

Messages = List[Dict[str, str]]


def _first_user(messages: Messages) -> str:
    return next((m["content"] for m in messages if m.get("role") == "user"), "")


def oracle_turn_fn() -> Callable[[Messages], Tuple[str, str]]:
    """A synthetic model that answers every item from KEY.

    It identifies the item by its first user turn and returns the keyed answer on
    every turn of a thread; only the final reply is scored, and the replayed
    intermediate replies are plain text, so a thread never has a hole.
    """
    by_prompt = {i.prompt: i.id for i in bench.ITEMS}

    def turn_fn(messages: Messages) -> Tuple[str, str]:
        item_id = by_prompt.get(_first_user(messages), "")
        return (KEY.get(item_id, ""), "stop")

    return turn_fn


def _quiet(fn: Callable[[], Any]) -> Tuple[Any, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        value = fn()
    return value, buf.getvalue()


def _doc(result: Dict[str, Any], model: str = "synthetic") -> Dict[str, Any]:
    return artifact.build(model, "http://127.0.0.1/v1", result, version=__version__,
                          started_at="", finished_at="", served_models=[model],
                          params={"max_tokens": 64, "temperature": 0})


def run() -> int:
    """Run every arm; 0 only when each check ran and held."""
    results: List[Tuple[bool, str]] = []

    def ck(cond: bool, what: str) -> None:
        results.append((bool(cond), what))

    # -- scorers: the engine's own proofs --------------------------------------
    rc, out = _quiet(bench.self_test)
    ck(rc == 0, "engine scorer self-test passes"
       + ("" if rc == 0 else " | " + out.strip().splitlines()[-1][:120]))

    # -- oracle: every item is passable, and a constant answer is not ---------
    missing = sorted({i.id for i in bench.ITEMS} - set(KEY))
    stale = sorted(set(KEY) - {i.id for i in bench.ITEMS})
    ck(not missing and not stale,
       f"the answer key covers exactly the item set (missing {missing[:4]}, stale {stale[:4]})")
    oracle = bench.run(oracle_turn_fn())
    failed = [d["id"] for d in oracle["detail"] if d.get("score") != 1.0]
    ck(not failed, f"a synthetic model answering from the key scores 1.0 on every item "
                   f"(below 1.0: {failed[:6]})")
    ck(oracle["overall"] == 1.0 and oracle["comparable"] is True
       and oracle["n_judged"] == len(bench.ITEMS),
       f"...so the run is comparable with overall 1.0 (got {oracle['overall']})")
    yes = bench.run(lambda _m: ("Yes.", "stop"))
    ck(yes["comparable"] is True and yes["overall"] is not None and yes["overall"] < 0.5,
       f"a constant 'Yes.' model is judged on every item and scores below 0.5 "
       f"(got {yes['overall']}) -- the scorers can fail end to end")

    # -- no judged items -> no score --------------------------------------------
    silent = bench.run(lambda _m: ("", "stop"))
    ck(silent["n_judged"] == 0 and silent["overall"] is None
       and silent["comparable"] is False and silent["dimensions"] == {},
       "a silent model judges NOTHING and carries no score, not a zero")

    def dead(_m: Messages) -> Tuple[str, str]:
        raise ConnectionError("connection refused")

    gone = bench.run(dead)
    ck(gone["overall"] is None and gone["n_judged"] == 0
       and all(u["why"].startswith("transport error") for u in gone["unjudged"]),
       "a dead endpoint is UNJUDGED on every item -- never scored as a wrong answer")
    cut = bench.run(lambda _m: ("I would first consider", "length"))
    ck(cut["overall"] is None and cut["n_judged"] == 0,
       "a reply truncated at max_tokens is unjudged, not scored")

    # -- refusals ----------------------------------------------------------------
    doc_o, doc_y, doc_s = _doc(oracle), _doc(yes), _doc(silent)
    same = artifact.compare(doc_o, _doc(oracle))
    ck(not same.refused and same.exit_code() == 0
       and same.verdict.startswith("NO EFFECT"),
       f"a run compared with itself: no effect, exit 0 (got {same.refused or same.verdict})")
    worse = artifact.compare(doc_o, doc_y)
    ck(not worse.refused and worse.exit_code() == 1 and bool(worse.losses),
       "a worse candidate on the same item set is compared and REJECTED (exit 1)")
    subset = bench.run(oracle_turn_fn(), dimensions=["logic_traps", "doctrine"])
    mixed = artifact.compare(doc_o, _doc(subset))
    ck(mixed.refused.startswith("REFUSING: different item sets") and mixed.exit_code() == 2,
       "two runs over DIFFERENT item sets are refused, whatever their scores")
    legacy = {"model": "old", "endpoint": "", "result": dict(oracle, item_set={})}
    unknown = artifact.compare(legacy, doc_o)
    ck(unknown.refused.startswith("UNKNOWN") and unknown.exit_code() == 2,
       "a result with no fingerprint is UNKNOWN and refused, never assumed compatible")
    edited = json.loads(json.dumps(doc_o))
    edited["awbench"]["content_sha256"] = "0" * 16
    drift = artifact.compare(doc_o, edited)
    ck("different item CONTENT" in drift.refused and drift.exit_code() == 2,
       "same ids with edited prompts are refused on the content digest")
    noscore = artifact.compare(doc_s, doc_o)
    ck(noscore.refused.startswith("REFUSING: a missing score") and noscore.exit_code() == 2,
       "a run with no score is never compared -- not even as a zero")

    # -- round trip ----------------------------------------------------------------
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "run.json"
        path.write_text(json.dumps(doc_o), encoding="utf-8")
        loaded = artifact.load(str(path))
        again = artifact.compare(loaded, loaded)
        ck(loaded["awbench"]["content_sha256"] == doc_o["awbench"]["content_sha256"]
           and again.exit_code() == 0,
           "an artifact written to disk loads and compares to itself cleanly")
        bad = Path(td) / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        try:
            artifact.load(str(bad))
            ck(False, "an unreadable artifact raises instead of loading as empty")
        except artifact.ArtifactError:
            ck(True, "an unreadable artifact raises instead of loading as empty")

    # -- redaction -----------------------------------------------------------------
    red = driver.redact_endpoint("https://user:secret@example.test:8443/v1?api_key=k#x")
    ck(red == "https://example.test:8443/v1" and "secret" not in red,
       f"a credential in the endpoint URL never reaches the artifact (got {red})")
    ck(driver.chat_completions_url("http://h:8000/v1/") == "http://h:8000/v1/chat/completions"
       and driver.chat_completions_url("http://h:8000") == "http://h:8000/v1/chat/completions",
       "a /v1 base and a bare server root resolve to the same chat-completions URL")

    for ok, what in results:
        print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    bad_n = sum(1 for ok, _ in results if not ok)
    if not results:
        print("self-test: ran ZERO checks -- that is not a pass")
        return 1
    print(f"\nawbench self-test: {'PASSED' if not bad_n else 'FAILED'} "
          f"({len(results)} checks, {bad_n} failure(s))")
    return 1 if bad_n else 0
