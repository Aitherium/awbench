"""awbench -- a hard-oracle benchmark for a served model.

Every item is scored by exact match, set membership or an ordering predicate.
There is no LLM judge anywhere: a judge is a model, and a benchmark whose
verdict comes from a model cannot tell you the model is wrong.

Two results are comparable only when they scored the SAME items. A run records
an item-set fingerprint (over the scored item ids) and a content digest (over
what each item sends); `compare` refuses a pair whose fingerprints or digests
differ, and it never compares a run that has no score.

    from awbench import ITEMS, DIMENSIONS, run, comparable_runs
    result = run(turn_fn)              # turn_fn(messages) -> text | (text, finish)
"""

from awbench.bench import (
    DIMENSIONS,
    ITEMS,
    BenchItem,
    UnjudgeableError,
    comparable_runs,
    judge_response,
    regression_report,
    run,
)

__all__ = [
    "DIMENSIONS",
    "ITEMS",
    "BenchItem",
    "UnjudgeableError",
    "comparable_runs",
    "judge_response",
    "regression_report",
    "run",
]

__version__ = "0.1.0"
