"""awbench -- score a served model on hard-oracle items, and compare runs honestly.

    awbench run --model <id> --url <endpoint> --json out.json
    awbench compare base.json candidate.json
    awbench items
    awbench doctor
    awbench --self-test

Exit codes:
    run       0 scored · 1 scored, but too many items unjudged to be a measurement
              · 2 nothing could be judged (dead endpoint, bad URL, unwritable file)
    compare   0 compared, nothing regressed beyond the minimum detectable effect
              · 1 a dimension regressed · 2 refused (different item sets, edited
              prompts, a missing score) or incomplete
    items     0 · 2 an unknown dimension was named
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from awbench import __version__, artifact, bench, driver


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utf8_stdout() -> None:
    """Prompts and verdicts carry non-ASCII; a cp1252 console must not crash on them."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, OSError, ValueError):
            continue


def _write_json(path: str, doc: Dict[str, Any]) -> None:
    # Bytes, not text mode: text mode writes CRLF on Windows, and a result file
    # should be byte-identical wherever it was produced. Write via sibling temp
    # file + os.replace so an interrupted write never corrupts a prior artifact.
    import tempfile

    dest = Path(path)
    payload = (json.dumps(doc, indent=2, default=str) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _check_writable_json_target(path: str) -> Optional[str]:
    dest = Path(path)
    if dest.exists() and dest.is_dir():
        return f"{path} is a directory"
    parent = dest.parent
    if not parent.exists() or not parent.is_dir():
        return f"parent directory does not exist: {parent}"
    if not os.access(parent, os.W_OK):
        return f"directory is not writable: {parent}"
    return None


def _print_result(result: Dict[str, Any]) -> None:
    dims = result.get("dimensions") or {}
    width = max([len(d) for d in dims] + [12])
    for d in sorted(dims):
        print(f"  {d.ljust(width)} {dims[d]:.4f}")
    overall = result.get("overall")
    shown = "--" if overall is None else f"{overall:.4f}"
    print(f"  {'OVERALL'.ljust(width)} {shown}")
    unj = result.get("unjudged") or []
    print(f"  {'unjudged'.ljust(width)} {len(unj)}")
    for u in unj[:8]:
        print(f"      {u.get('id')} [{u.get('dimension')}]: {u.get('why')}")
    print(f"  judged {result.get('n_judged')}/{result.get('n_items')}  "
          f"comparable: {result.get('comparable')}  "
          f"MDE {result.get('min_detectable_effect')}")
    item_set = result.get("item_set") or {}
    print(f"  item set {item_set.get('fingerprint')} (n={item_set.get('n')})")


def cmd_run(args: argparse.Namespace) -> int:
    unknown = artifact.unknown_dimensions(args.dimensions)
    if unknown:
        print(f"unknown dimension(s): {unknown}; known: {list(bench.DIMENSIONS)}",
              file=sys.stderr)
        return 2
    if args.max_tokens <= 0:
        print(f"--max-tokens must be positive, got {args.max_tokens}", file=sys.stderr)
        return 2
    if args.timeout <= 0:
        print(f"--timeout must be positive, got {args.timeout}", file=sys.stderr)
        return 2
    if args.json:
        err = _check_writable_json_target(args.json)
        if err:
            print(f"cannot write --json target: {err}", file=sys.stderr)
            return 2
    api_key = None
    if args.api_key_env:
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            print(f"--api-key-env names {args.api_key_env}, which is not set", file=sys.stderr)
            return 2
    served: List[str] = []
    try:
        turn_fn = driver.make_turn_fn(args.url, args.model, max_tokens=args.max_tokens,
                                      timeout=args.timeout, api_key=api_key,
                                      ca_bundle=args.ca_bundle, served=served,
                                      user_agent=f"awbench/{__version__}")
    except (ValueError, OSError) as exc:
        print(f"cannot run: {exc}", file=sys.stderr)
        return 2
    endpoint = driver.redact_endpoint(args.url)
    chosen = artifact.describe_items(args.dimensions)
    print(f"awbench {__version__}: {chosen['n']} items over {len(chosen['dimensions'])} "
          f"dimensions, item set {chosen['fingerprint']}", flush=True)
    print(f"model={args.model}  endpoint={endpoint}", flush=True)

    started = _now()
    watched = driver.with_progress(turn_fn, chosen["n"], args.progress_jsonl)
    result = bench.run(watched, dimensions=args.dimensions or None)
    finished = _now()

    doc = artifact.build(
        args.model, endpoint, result, version=__version__, started_at=started,
        finished_at=finished, served_models=served,
        params={"max_tokens": args.max_tokens, "temperature": driver.TEMPERATURE,
                "timeout": args.timeout, "dimensions": sorted(args.dimensions or []),
                "python": platform.python_version()})
    print()
    _print_result(result)
    meta = doc["awbench"]
    if meta["attribution"] == "mismatch":
        print(f"\nWARNING: asked for {args.model!r}, the endpoint reported serving "
              f"{meta['served_models']}. This row measures what answered.")
    elif meta["attribution"] == "unattributed" and result.get("n_judged"):
        print("\nnote: the endpoint named no model in its responses; this row cannot "
              "show which model answered.")

    if args.json:
        try:
            _write_json(args.json, doc)
        except OSError as exc:
            print(f"could not write {args.json}: {exc}", file=sys.stderr)
            return 2
        print(f"\nwrote {args.json}")

    if not result.get("n_judged"):
        return 2
    if result.get("comparable") is not True or result.get("overall") is None:
        return 1
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    try:
        a_doc = artifact.load(args.a)
        b_doc = artifact.load(args.b)
    except artifact.ArtifactError as exc:
        print(f"cannot compare: {exc}", file=sys.stderr)
        return 2
    cmp = artifact.compare(a_doc, b_doc, trained_dimensions=args.trained or None)
    for line in artifact.render(cmp, a_doc, b_doc):
        print(line)
    if args.json:
        try:
            _write_json(args.json, cmp.to_dict())
        except OSError as exc:
            print(f"could not write {args.json}: {exc}", file=sys.stderr)
            return 2
    return cmp.exit_code()


def cmd_items(args: argparse.Namespace) -> int:
    unknown = artifact.unknown_dimensions(args.dimensions)
    if unknown:
        print(f"unknown dimension(s): {unknown}; known: {list(bench.DIMENSIONS)}",
              file=sys.stderr)
        return 2
    info = artifact.describe_items(args.dimensions)
    if args.ids:
        print(json.dumps(info["ids"]))
        return 0
    if args.json:
        print(json.dumps({k: v for k, v in info.items()}, indent=2))
        return 0
    print(f"{info['n']} items, {len(info['dimensions'])} dimensions")
    for d, n in info["dimensions"].items():
        print(f"  {d:<16} {n}")
    print(f"fingerprint     {info['fingerprint']}")
    print(f"content_sha256  {info['content_sha256']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="awbench", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"awbench {__version__}")
    ap.add_argument("--self-test", action="store_true",
                    help="prove the scorers, the refusals and the no-score rule can fail")
    sub = ap.add_subparsers(dest="cmd")

    r = sub.add_parser("run", help="score a served model over an OpenAI-compatible endpoint")
    r.add_argument("--model", required=True, help="the model id the endpoint serves")
    r.add_argument("--url", required=True,
                   help="server root, a /v1 base, or the full /v1/chat/completions URL")
    r.add_argument("--json", help="write the result artifact here")
    r.add_argument("--dimensions", nargs="*", default=None,
                   help="score only these dimensions (default: all)")
    r.add_argument("--max-tokens", type=int, default=2048)
    r.add_argument("--timeout", type=float, default=300.0, help="seconds per call")
    r.add_argument("--api-key-env", default="",
                   help="NAME of an env var holding a bearer key (never the key itself)")
    r.add_argument("--ca-bundle", default=None, help="PEM file of extra roots to trust")
    r.add_argument("--progress-jsonl", default="",
                   help="append one JSON heartbeat per model call here")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("compare", help="compare run B against baseline A")
    c.add_argument("a", help="baseline artifact (A)")
    c.add_argument("b", help="candidate artifact (B)")
    c.add_argument("--trained", nargs="*", default=None,
                   help="dimensions B was trained for; losses elsewhere are collateral")
    c.add_argument("--json", help="write the comparison here")
    c.set_defaults(func=cmd_compare)

    i = sub.add_parser("items", help="print the item set: dimensions, fingerprint, digest")
    i.add_argument("--dimensions", nargs="*", default=None)
    i.add_argument("--ids", action="store_true", help="print the item ids as a JSON array")
    i.add_argument("--json", action="store_true", help="print everything as JSON")
    i.set_defaults(func=cmd_items)

    sub.add_parser("doctor", help="what is installed beside awbench, and whether it works")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    _utf8_stdout()
    args_in = list(sys.argv[1:] if argv is None else argv)
    if args_in[:1] == ["doctor"]:
        try:
            from awbench._doctor import report
        except ImportError as exc:
            print(f"the doctor command is not available in this build: {exc}",
                  file=sys.stderr)
            return 2
        return report()
    ap = build_parser()
    args = ap.parse_args(args_in)
    if args.self_test:
        from awbench import _selftest
        return _selftest.run()
    if not getattr(args, "func", None):
        ap.print_help()
        return 2
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
