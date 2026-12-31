"""The served-model driver: one OpenAI-compatible chat endpoint, text only.

`bench.run(turn_fn)` takes the model as a callable, so on its own it cannot
score a SERVED model. This module is that callable, over plain HTTP(S), with no
dependency beyond the standard library and no assumption about who runs the
server.

The turn function RAISES on any transport or protocol failure, deliberately.
The harness turns an exception into an UNJUDGED item; returning "" instead
would score it 0.0 -- a dead endpoint reading as a stupid model, which is the
one defect this whole benchmark is built to refuse.
"""

from __future__ import annotations

import json
import ssl
import sys
import time
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

Messages = List[Dict[str, str]]
TurnResult = Tuple[str, str]
TurnFn = Callable[[Messages], TurnResult]

#: Greedy decoding. A comparison needs one ruler; sampling makes two runs of the
#: same model disagree for reasons that have nothing to do with the model.
TEMPERATURE = 0


def chat_completions_url(base: str) -> str:
    """Where to POST, from any of the three spellings people paste.

    A server root (`http://host:8000`), an OpenAI-style base that already ends
    in `/v1`, or the full `.../v1/chat/completions` URL. Appending `/v1` blindly
    to a base that already carries it is a 404 that reads as a dead server.

    A query string is kept (some gateways version their API there); the path is
    what gets completed.

    Raises:
        ValueError: the value is not an absolute http(s) URL, or it carries
            credentials -- a key belongs in an environment variable, never in a
            URL that ends up in shell history and process listings.
    """
    raw = (base or "").strip()
    try:
        parts = urllib.parse.urlsplit(raw)
    except ValueError as exc:
        raise ValueError(f"not a URL: {exc}") from exc
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(f"not an absolute http(s) URL: {redact_endpoint(raw)!r}")
    if "@" in parts.netloc:
        raise ValueError("the URL carries credentials (user:key@host); they are not sent -- "
                         "pass a key with --api-key-env instead")
    path = parts.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions" if path.endswith("/v1") else "/v1/chat/completions"
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))


def redact_endpoint(url: str) -> str:
    """The endpoint as it may be written into a result file.

    Userinfo, query and fragment are dropped: a key pasted into a URL
    (`https://user:key@host/`, `?api_key=`) must never reach an artifact that
    other people will read and compare.
    """
    try:
        parts = urllib.parse.urlsplit((url or "").strip())
        host = parts.hostname or ""
        port = parts.port
    except ValueError:
        return "<unparseable endpoint>"
    if ":" in host:
        host = f"[{host}]"
    if port:
        host = f"{host}:{port}"
    return urllib.parse.urlunsplit((parts.scheme, host, parts.path, "", ""))


def _text_of(content: Any) -> str:
    """Message content as text. Some servers return a list of typed parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(p.get("text") or "") for p in content
                       if isinstance(p, dict) and p.get("type", "text") == "text")
    return ""


def make_turn_fn(url: str, model: str, *, max_tokens: int = 2048,
                 timeout: float = 300.0, api_key: Optional[str] = None,
                 ca_bundle: Optional[str] = None,
                 served: Optional[List[str]] = None,
                 user_agent: str = "awbench") -> TurnFn:
    """A `turn_fn(messages) -> (text, finish_reason)` over a chat-completions endpoint.

    Args:
        url: server root, `/v1` base, or full chat-completions URL.
        model: the model id sent in every request.
        max_tokens: completion budget per call. A reply cut at this budget is
            UNJUDGED by the harness, never scored.
        timeout: seconds per call.
        api_key: sent as a bearer token when given. Never logged, never written.
        ca_bundle: a PEM file of extra roots to trust (a private CA). The
            default trust store is used otherwise; verification is never off.
        served: when given, the `model` field of every response is appended,
            so a run can say which model actually answered.
        user_agent: the User-Agent header.

    Returns:
        The turn function. It raises on any transport or protocol failure.
    """
    target = chat_completions_url(url)
    safe_target = redact_endpoint(target)
    context = ssl.create_default_context(cafile=ca_bundle) if ca_bundle else None
    headers = {"Content-Type": "application/json", "Accept": "application/json",
               "User-Agent": user_agent}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def turn_fn(messages: Messages) -> TurnResult:
        payload = {"model": model, "messages": messages, "max_tokens": max_tokens,
                   "temperature": TEMPERATURE}
        req = urllib.request.Request(target, data=json.dumps(payload).encode("utf-8"),
                                     headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=context) as resp:
                body = json.loads(resp.read())
        except Exception as exc:
            # Never leak a query-string key (e.g. ?api_key=...) into progress logs or artifacts.
            msg_text = str(exc)
            if target != safe_target and target in msg_text:
                msg_text = msg_text.replace(target, safe_target)
                raise RuntimeError(f"{type(exc).__name__}: {msg_text}") from None
            raise
        if not isinstance(body, dict):
            raise RuntimeError("the response is not a JSON object")
        choices = body.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise RuntimeError("200 with no choices")
        if served is not None:
            served.append(str(body.get("model") or ""))
        msg = choices[0].get("message")
        if msg is None:
            msg = {}
        elif not isinstance(msg, dict):
            raise RuntimeError("choice message is not a JSON object")
        return (_text_of(msg.get("content")), str(choices[0].get("finish_reason") or ""))

    return turn_fn


def with_progress(turn_fn: TurnFn, total_items: int, jsonl: str = "",
                  stream: Any = None) -> TurnFn:
    """Wrap `turn_fn` so a long run is WATCHABLE while it runs.

    A full suite on a CPU box takes hours, and a run that prints nothing until
    the end looks exactly like a hung one. Every model call prints one flushed
    line, and with `jsonl` it also appends one JSON object per call -- a
    heartbeat any watcher can tail. Calls outnumber items when an item has
    follow-up turns, so the ETA is a lower bound. The wrapper re-raises: an
    exception must still reach the harness as an UNJUDGED item.
    """
    out = stream if stream is not None else sys.stderr
    start = time.time()
    state = {"n": 0, "fail": 0}

    def emit(rec: Dict[str, Any]) -> None:
        if not jsonl:
            return
        try:
            with open(jsonl, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        except OSError as exc:
            print(f"  progress file not written ({exc})", file=out, flush=True)

    def wrapped(messages: Messages) -> TurnResult:
        t0 = time.time()
        state["n"] += 1
        n = state["n"]
        try:
            result = turn_fn(messages)
        except Exception as exc:
            state["fail"] += 1
            secs = time.time() - t0
            print(f"[progress] call {n} FAILED after {secs:.0f}s: {exc}", file=out, flush=True)
            emit({"ts": time.time(), "call": n, "ok": False, "secs": round(secs, 1),
                  "error": str(exc)[:200], "items_total": total_items,
                  "failures": state["fail"]})
            raise
        secs = time.time() - t0
        elapsed = time.time() - start
        left = max(total_items - n, 0)
        eta_min = (elapsed / n) * left / 60 if n else 0.0
        finish = result[1] if isinstance(result, tuple) else ""
        print(f"[progress] call {n}/{total_items}+ {secs:.0f}s finish={finish or '?'} "
              f"elapsed={elapsed / 60:.1f}m eta>={eta_min:.0f}m", file=out, flush=True)
        emit({"ts": time.time(), "call": n, "ok": True, "secs": round(secs, 1),
              "finish": finish, "items_total": total_items,
              "elapsed_s": round(elapsed, 1), "eta_min_lower": round(eta_min, 1),
              "failures": state["fail"]})
        return result

    return wrapped
