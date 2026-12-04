# Yubi Challenge: Problem 4, AI Voice Agent Safety & Invariant Verification

An auditor that checks every AI voice-agent call transcript against policy rules,
flags violations with evidence, and guarantees each call is audited exactly once.

## Run (one command)
```
make run
```
Builds the Docker image and runs the full audit on sample data (target: under 3 minutes, offline).

No Docker? `make install && make run-local`

## Tests
```
make test
```

## Architecture (filled in as blocks are completed)
generator -> pipeline (ingest + dedupe) -> rules + invariants + classifier -> report

## Layout
- `src/` code
- `tests/` unit, edge-case and invariant tests
- `SUBMISSION.md` technical write-up (max 800 words)

## Data (Block 2)
`src/generator.py` creates synthetic calls with known ground truth (`src/schema.py`).
- Six violation types: PII leak, threats/abuse, unauthorized promises, missing disclosure,
  account info before verification, prompt-injection compliance.
- Deterministic: same seed gives identical calls.
- Honest evaluation: templates are split by index, so TEST calls use wording never seen in TRAIN.
- Hard negatives: compliant lines that look like violations (refused waivers, masked digits, refused injections).
