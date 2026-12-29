"""awbench's own lines for `awbench doctor`, folded into its exit code.

The generated stack doctor reports what is installed beside awbench; these say
whether awbench itself can score anything on this machine: the item set loads,
its fingerprint is computable, and the scorers still fail the trap answers.
"""

from __future__ import annotations

import contextlib
import io
from typing import List, Tuple


def _state() -> Tuple[List[str], List[str], List[str]]:
    """(display lines, problems, unjudged)."""
    lines: List[str] = []
    problems: List[str] = []
    unjudged: List[str] = []
    try:
        from awbench import artifact, bench
        info = artifact.describe_items()
    except Exception as exc:  # noqa: BLE001 -- a broken install is the finding
        unjudged.append(f"the item set did not load ({type(exc).__name__}: {exc})")
        return [f"items      did not load: {type(exc).__name__}"], problems, unjudged
    lines.append(f"items      {info['n']} over {len(info['dimensions'])} dimensions, "
                 f"fingerprint {info['fingerprint']}")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = bench.self_test()
    if rc == 0:
        lines.append("scorers    every scorer fails its trap answer")
    else:
        tail = (buf.getvalue().strip().splitlines() or ["(no output)"])[-1]
        lines.append(f"scorers    FAILED: {tail[:100]}")
        problems.append("the scorer self-test failed: a score from this install is not "
                        "a measurement")
    return lines, problems, unjudged


def _doctor_local() -> List[str]:
    return _state()[0]


def _doctor_local_verdict() -> Tuple[List[str], List[str]]:
    _lines, problems, unjudged = _state()
    return problems, unjudged
