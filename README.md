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
