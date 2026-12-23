# OquAI · LLM Evaluation Demo

A small offline regression suite for **Kazakh and Russian lesson Q&A**. It checks that a structured answer picks the right option and cites an actual transcript fragment; when information is missing, the correct response is to abstain.

This is a public, clean-room companion to the OquAI LLM evaluation project, not the production service or its benchmark. **All 12 cases and both sets of model-like responses are hand-written synthetic fixtures.** The demo runs without model weights, API keys, network access, a GPU, or student data.

## Run it

Python 3.10+; no packages to install. Run these commands from the repository root:

```sh
python evaluate.py
python -m unittest discover -s tests -v
```

For a case-level JSON report or a CI quality gate:

```sh
python evaluate.py --json
python evaluate.py --min-pass-rate 0.75
```

The gate exits with status 1 if **any** input set falls below the post-guard strict-pass threshold. Invalid file inputs are reported as CLI errors.

## What the guard does

1. Parse each stored response as strict JSON: a decision, a zero-based choice (or `null`), and citations with an utterance ID and exact quote.
2. When the response abstains, remove all citations. For an asserted answer, drop invalid or duplicate citations; if none survive, abstain.
3. Score the raw and guarded responses against hand-labelled expected choices and evidence IDs. Strict pass requires both the correct choice or abstention and valid evidence.

The guard only sees transcript text, **never the expected answers**. The scorer additionally knows which utterances are relevant. A verbatim quote can still be irrelevant, and a well-cited answer can still be wrong. The reversible guard cannot fix those cases; the replay deliberately includes both.

**Example:** case `kk-03` asks whether pupils worked in pairs. The synthetic transcript does not say. Mock A correctly abstains but still includes an unrelated quote. The guard removes the quote and the response passes. In `ru-06`, the wrong utterance is cited verbatim; the guard leaves it intact and the scorer flags it.

## Expected replay

| Hand-written fixture | Strict pass before → after | Answered before → after | Still failing after |
| --- | ---: | ---: | --- |
| Mock A | 7/12 → 10/12 | 9/12 → 8/12 | `ru-02`, `ru-06` |
| Mock B | 8/12 → 9/12 | 8/12 → 7/12 | `kk-04`, `ru-01`, `ru-03` |

Compare strict pass with the number attempted. Abstaining on an answerable question still fails, even if that choice is safer than returning an unsupported answer. Row-level results and separate Kazakh/Russian counts are available in JSON. These numbers describe the fixtures and guard, **not the quality of any specific model**.

## Try your own model outputs

The evaluator is model-agnostic. Run your own existing model externally on `fixtures/cases.json`, giving it only the question, choices, and utterances for each case; **leave out `gold`**. Save a JSON object mapping each case ID to the **raw response text**, then run:

```sh
python evaluate.py --predictions my-outputs.json --json
```

For example, a model response can be:

```json
{"decision":"answer","choice":0,"citations":[{"id":"u1","quote":"Түзу сызықты сызғышпен сызамыз."}]}
```

For insufficient evidence use `{"decision":"insufficient","choice":null,"citations":[]}`. The outer file must contain all provided case IDs. Saving each response as text lets the evaluator count invalid JSON, rather than silently discarding it before evaluation.

## Layout

- `evaluate.py`: validator, guard, per-case and per-language scoring, CLI gate
- `fixtures/`: bilingual cases and two deterministic mock response sets
- `tests/`: schema, guard, scoring and CLI regression tests

This is a deliberately small diagnostic suite, not a production quality estimate. It does not evaluate free-text answer quality, semantic citation entailment, transcription errors, or latency. No original repository history, school identifiers, or private configuration is included.
