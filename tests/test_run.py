"""awbench run against a real HTTP endpoint on 127.0.0.1, end to end.

The server binds 127.0.0.1 on an ephemeral port and never leaves the machine.
Modes: `oracle` answers every item correctly, `500` fails every call (a dead
backend behind a live listener), `mismatch` answers correctly but reports a
different model in the response -- the stand-in case a run must surface. The
fixtures live in this file, not a conftest, so the sdist's tests run as shipped.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterator, List

import pytest
from awbench import artifact, bench, cli, driver
from awbench._selftest import KEY

BRICK = Path(__file__).resolve().parents[1]


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.mode = "oracle"
        self.seen: List[Dict[str, Any]] = []
        self.by_prompt = {i.prompt: i.id for i in bench.ITEMS}


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def log_message(self, *_args: Any) -> None:  # keep test output clean
        return

    def do_POST(self) -> None:  # noqa: N802 -- the stdlib names it
        size = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(size) or b"{}")
        self.server.seen.append({"path": self.path,
                                 "auth": self.headers.get("Authorization"),
                                 "body": body})
        if self.server.mode == "500":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"backend down")
            return
        first = next((m["content"] for m in body.get("messages", [])
                      if m.get("role") == "user"), "")
        answer = KEY.get(self.server.by_prompt.get(first, ""), "")
        model = "other-model" if self.server.mode == "mismatch" else body.get("model")
        data = json.dumps({"model": model, "choices": [
            {"index": 0, "message": {"role": "assistant", "content": answer},
             "finish_reason": "stop"}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture()
def served() -> Iterator[_Server]:
    srv = _Server()
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.fixture()
def base_url(served: _Server) -> str:
    host, port = served.server_address[:2]
    return f"http://{host}:{port}"


def _load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_run_scores_a_served_model_and_writes_the_artifact(served, base_url, tmp_path):
    out = tmp_path / "run.json"
    rc = cli.main(["run", "--model", "m1", "--url", base_url + "/v1", "--json", str(out),
                   "--timeout", "20"])
    assert rc == 0
    doc = _load(out)
    res = doc["result"]
    assert res["overall"] == 1.0 and res["comparable"] is True
    assert res["item_set"]["fingerprint"] == artifact.describe_items()["fingerprint"]
    meta = doc["awbench"]
    assert meta["content_sha256"] == artifact.describe_items()["content_sha256"]
    assert meta["attribution"] == "matches" and meta["served_models"] == ["m1"]
    assert meta["params"]["temperature"] == 0
    assert all(s["path"] == "/v1/chat/completions" for s in served.seen)
    assert all(s["body"]["temperature"] == 0 for s in served.seen)


def test_a_dead_backend_judges_nothing_and_exits_2(served, base_url, tmp_path):
    served.mode = "500"
    out = tmp_path / "dead.json"
    rc = cli.main(["run", "--model", "m1", "--url", base_url, "--json", str(out),
                   "--dimensions", "knowledge", "--timeout", "20"])
    assert rc == 2
    res = _load(out)["result"]
    assert res["overall"] is None and res["n_judged"] == 0
    assert all(u["why"].startswith("transport error") for u in res["unjudged"])


def test_a_stand_in_model_is_surfaced(served, base_url, tmp_path, capsys):
    served.mode = "mismatch"
    out = tmp_path / "standin.json"
    rc = cli.main(["run", "--model", "m1", "--url", base_url, "--json", str(out),
                   "--dimensions", "doctrine", "--timeout", "20"])
    assert rc == 0
    meta = _load(out)["awbench"]
    assert meta["attribution"] == "mismatch" and meta["served_models"] == ["other-model"]
    assert "WARNING" in capsys.readouterr().out


def test_the_key_is_read_from_the_named_env_var_only(served, base_url, tmp_path, monkeypatch):
    monkeypatch.setenv("AWBENCH_TEST_KEY", "k-test-value-123")
    out = tmp_path / "keyed.json"
    rc = cli.main(["run", "--model", "m1", "--url", base_url, "--json", str(out),
                   "--dimensions", "doctrine", "--api-key-env", "AWBENCH_TEST_KEY",
                   "--timeout", "20"])
    assert rc == 0
    assert {s["auth"] for s in served.seen} == {"Bearer k-test-value-123"}
    assert "k-test-value-123" not in out.read_text(encoding="utf-8")
    served.seen.clear()
    assert cli.main(["run", "--model", "m1", "--url", base_url,
                     "--dimensions", "doctrine", "--timeout", "20"]) == 0
    assert {s["auth"] for s in served.seen} == {None}, "no key is sent unless one is named"


def test_a_named_but_unset_key_variable_refuses_before_any_call(served, base_url, monkeypatch):
    monkeypatch.delenv("AWBENCH_TEST_KEY_UNSET", raising=False)
    rc = cli.main(["run", "--model", "m1", "--url", base_url,
                   "--api-key-env", "AWBENCH_TEST_KEY_UNSET"])
    assert rc == 2 and served.seen == []


def test_credentials_in_the_url_are_refused_and_never_echoed(capsys):
    rc = cli.main(["run", "--model", "m1", "--url", "http://user:s3cr3t@127.0.0.1:9/v1"])
    assert rc == 2
    captured = capsys.readouterr()
    assert "s3cr3t" not in captured.out + captured.err


def test_an_unknown_dimension_refuses_before_any_call(served, base_url):
    assert cli.main(["run", "--model", "m1", "--url", base_url,
                     "--dimensions", "not_a_dimension"]) == 2
    assert served.seen == []


@pytest.mark.parametrize("url,want", [
    ("http://h:8000", "http://h:8000/v1/chat/completions"),
    ("http://h:8000/", "http://h:8000/v1/chat/completions"),
    ("https://h/v1", "https://h/v1/chat/completions"),
    ("https://h/v1/chat/completions", "https://h/v1/chat/completions"),
    ("https://h/openai/v1?api-version=2", "https://h/openai/v1/chat/completions?api-version=2"),
])
def test_endpoint_spellings_resolve(url, want):
    assert driver.chat_completions_url(url) == want


def test_the_artifact_endpoint_drops_query_and_fragment():
    assert driver.redact_endpoint("https://h:9/v1?key=abc#f") == "https://h:9/v1"


def test_items_prints_the_fingerprint_a_run_records(capsys):
    assert cli.main(["items", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["fingerprint"] == artifact.describe_items()["fingerprint"]
    assert sum(info["dimensions"].values()) == info["n"]
    assert cli.main(["items", "--dimensions", "nope"]) == 2


def test_module_entry_point_runs_the_self_test():
    proc = subprocess.run([sys.executable, "-m", "awbench", "--self-test"], cwd=str(BRICK),
                          capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert proc.returncode == 0, proc.stdout[-800:] + proc.stderr[-800:]
    assert "PASSED" in proc.stdout


def test_fail_fast_before_model_calls_on_bad_flags_and_unwritable_json(served, base_url, tmp_path):
    assert cli.main(["run", "--model", "m1", "--url", base_url, "--max-tokens", "0"]) == 2
    assert cli.main(["run", "--model", "m1", "--url", base_url, "--timeout", "-1"]) == 2
    assert cli.main(["run", "--model", "m1", "--url", base_url,
                     "--json", str(tmp_path / "missing_dir" / "out.json")]) == 2
    assert cli.main(["run", "--model", "m1", "--url", base_url,
                     "--json", str(tmp_path)]) == 2
    assert served.seen == []


def test_transport_error_redacts_query_string_secrets(monkeypatch):
    def _boom(req, **_kw):
        raise RuntimeError(f"failed talking to {req.full_url}")

    monkeypatch.setattr(driver.urllib.request, "urlopen", _boom)
    turn_fn = driver.make_turn_fn("https://gw.example.test/v1?api_key=TOPSECRET99", "m1")
    with pytest.raises(RuntimeError) as excinfo:
        turn_fn([{"role": "user", "content": "hi"}])
    assert "TOPSECRET99" not in str(excinfo.value)
    assert "https://gw.example.test/v1/chat/completions" in str(excinfo.value)


def test_artifact_load_refuses_non_dict_awbench_metadata(tmp_path):
    bad = tmp_path / "bad_meta.json"
    bad.write_text(json.dumps({"result": {}, "awbench": "corrupt"}), encoding="utf-8")
    with pytest.raises(artifact.ArtifactError, match="metadata"):
        artifact.load(str(bad))
