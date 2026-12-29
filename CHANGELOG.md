# Changelog

All notable changes to `awbench` are recorded here.

## [0.1.0] - 2026-11-24

### Added

- **awbench**: the AitherBench engine as a package, so the benchmark can be run against any OpenAI-compatible endpoint without this platform's fleet. `awbench run --model <id> --url <endpoint> --json out.json` scores a served model over the 15 dimensions; `awbench compare a.json b.json` refuses two runs whose item-set fingerprints differ, because a comparison across different items is not a comparison. Every row carries which weights produced it.
- The 65 items and their scorers are the pack's own, moved over verbatim: exact match, set membership or required ordering, with no model grading another model's answer. The item-set fingerprint and content digest are identical to the pack's, so a result written by the older driver compares cleanly with an awbench result.
- `awbench --self-test` proves the machinery can fail: a synthetic model, a mismatched-fingerprint refusal, and a run with no judged items that must produce no score rather than a silent zero.
