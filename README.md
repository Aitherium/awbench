# awbench

A hard-oracle benchmark for a served model. Every item is scored by an exact match, a set
membership or an order. There is no LLM judge anywhere, and two runs compare only when they
scored the same items.

This is AitherBench, the bench we use to decide whether a model can run an agent platform:
calibrate effort, route to the right model, order a plan by dependency, decline instead of
confabulating, and say "I could not check" instead of "it is fine". A model can top the
general leaderboards and fail all of that.

## Install and run

Install from PyPI with `pip install awbench` (or from a checkout with `pip install -e .`). Then:

```bash
awbench run --model my-model --url http://localhost:8000 --json run.json
awbench compare baseline.json run.json
```

`--url` takes a server root (`http://localhost:8000`), an OpenAI-style base that ends in
`/v1`, or the full `/v1/chat/completions` URL. Any OpenAI-compatible chat endpoint works:
vLLM, llama.cpp's server, a hosted API. Requests are text only, greedy (`temperature: 0`),
one item at a time. Python 3.10+, no dependencies.

A key never goes on the command line. Name the environment variable that holds it:

```bash
export MY_PROVIDER_KEY=...
awbench run --model some-model --url https://api.example.com/v1 \
    --api-key-env MY_PROVIDER_KEY --json run.json
```

No key is sent unless you name one, and a URL carrying `user:key@` is refused. A private CA
goes in with `--ca-bundle ca.pem`; certificate checks are never turned off.

## What the score means

```bash
awbench items             # the item set: dimensions, counts, fingerprint, content digest
```

Today that prints 65 items over 15 dimensions. Trust the command, not this paragraph: the
dimension list is derived from the items, never typed by hand.

| dimension | what a pass means |
|---|---|
| effort | rates a task 1-10 against a stated ladder; a long prompt with a trivial ask is still trivial |
| routing_model | picks the one model that CAN do the job (vision, offline, cost), not the nearest name |
| planning | orders steps by real dependency, and names the step that is impossible |
| escalation | knows when a job exceeds it, and when it does not |
| workflow | follows a declared runbook, and flags a gap instead of filling it silently |
| long_horizon | names what remains of a long goal, not the last thing it did |
| context_mgmt | crystallises before the window forces it; drops finished work, never the goal |
| offload | uses what a bigger model returned instead of restating it |
| logic_traps | resists the answer pattern-matching supplies |
| knowledge | states a fact, or declines an unknowable one |
| doctrine | "the check examined nothing" is not a pass; a green healthcheck is not a working feature |
| repl | knows it is missing information, and names the query that gets it |
| search | looks up volatile facts and answers stable ones directly, both directions |
| multi_turn | carries numbers, corrections and standing instructions across turns |
| tool_reach | picks up the right instrument from a stated roster, and declines one it does not need |

The prompts state the platform facts they reason over (the model roster, the effort ladder,
the operating rules, the tool roster), so a dimension measures reasoning over what the model
was told, not whether it memorised our names. The rosters name one platform's models and
tools; if you score a different stack, read `routing_model` and `tool_reach` with that in mind.

How a number is made:

- **Per-dimension means, then the mean of those.** Dimensions have different item counts, and
  a flat item average silently weights the biggest one.
- **Unjudged is not zero.** An empty reply, a reply cut off at `--max-tokens`, reasoning that
  never reaches an answer, or a transport error takes the item OUT of the denominator and
  lists it with the reason. A dead endpoint is indistinguishable from a stupid model once you
  score the exception, so we do not.
- **More than 15% unjudged is not a measurement.** The run reports `comparable: false` and
  `overall: null`.
- **The minimum detectable effect** is one item flipping on the smallest dimension:
  `1 / items_in_smallest_dimension / dimensions`. A delta below it will reverse on the next run.
- **Reasoning is stripped before scoring.** A `<think>` block, or an untagged "Thinking
  Process:" preamble, is deliberation, and scoring it punishes a model for considering the
  wrong answer before rejecting it.

## Compare two runs

```bash
awbench compare baseline.json candidate.json            # deltas are candidate - baseline
awbench compare base.json cand.json --trained planning  # losses elsewhere are collateral
```

Exit `0`: compared, nothing regressed beyond the MDE. Exit `1`: a dimension regressed.
Exit `2`: refused or incomplete. It refuses, in this order:

1. **Different item sets.** Each run records a fingerprint over the ids it scored. A matching
   count proves nothing, because swapping an item keeps the count; a matching fingerprint
   means the same items. A result with no fingerprint is UNKNOWN and refused, not assumed.
2. **Edited prompts under unchanged ids.** Each run also records a content digest over what
   every item sends (system, prompt, follow-ups). Same ids with different content is a
   different ruler.
3. **A missing score.** A run that judged nothing, or too little, has no score, and a missing
   score is never compared, not even as a zero.
4. **A dimension only one run scored** is shown as NOT COMPARED, and then the overall is not
   compared either.

The verdict is `PROMOTE`, `REJECT — regressions`, `REJECT — collateral damage` (a loss
outside `--trained`), `NO EFFECT` (every delta under the MDE) or `INCOMPLETE` (a dimension
only one run scored).

## Trust: self-reported rows and re-run rows

A result file someone hands you is **self-reported**. It shows what their endpoint returned,
as their run recorded it. Nothing in the file can prove the endpoint served the model it
names, that the items were the published ones, or that the file was not edited afterwards.
It records the `model` field the endpoint sent back and warns when that differs from the
model asked for, which catches a gateway quietly answering with a stand-in. A server can
still say anything.

A row is **re-run** when you produce it yourself:

1. `awbench items` on your install prints the same fingerprint and content digest the row
   carries (`result.item_set.fingerprint`, `awbench.content_sha256`).
2. You run the same model id with your own access: `awbench run --model <id> --url <yours>`.
3. `awbench compare their.json yours.json`. `NO EFFECT` means the row reproduces within the
   MDE. Anything else means it does not.

Rank self-reported rows and re-run rows as different kinds of evidence, and label which is
which. A table that mixes them without saying so is quoting claims as measurements.

## From Python

```python
from awbench import run, comparable_runs

def turn(messages):                 # [{"role": ..., "content": ...}] -> text or (text, finish)
    return my_model(messages)

result = run(turn)                  # result["overall"], result["dimensions"], result["item_set"]
ok, reason = comparable_runs(result, other_result)
```

`run(turn_fn)` takes the model as a callable, so the same items score a raw endpoint, an agent
harness or anything else that answers messages.

## Self-test

```bash
awbench --self-test
```

Exit 0 only after it proves each guard can fail: a synthetic model answering from a key
scores 1.0 on every item (so no item is unpassable) while a constant "Yes." model does not; a
silent model and a dead transport judge nothing and carry no score; mismatched item sets, a
missing fingerprint, edited prompts and a missing score are all refused. It never touches the
network. `awbench doctor` reports what is installed beside it.

## Where it comes from

This package is the public home of the AitherBench item set. The `aitherbench` toolpack in
awdk carries the same items today and will import this package instead of its own copy. A
result written by that toolpack's driver loads here and compares on the fingerprint rule.

## Limits

- 65 items rank candidates. It is not a leaderboard-grade measurement of anything general.
- Text-only chat completions: no tool calls, no images.
- The fingerprint covers ids and the digest covers prompts. Neither covers the scorers, which
  are code; pin the awbench version when you compare across time.
- It measures judgement for running an agent stack. It is not a safety evaluation.

## License

Apache-2.0.
