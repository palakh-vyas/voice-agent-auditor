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

## Rule-based auditor (Block 3)
- `src/rules.py`: content rules (PII, threats/abuse, unauthorized promises, prompt-injection compliance).
  Sentence-level negation handling; spoken-word digits normalised; PII evidence is redacted.
- `src/invariants.py`: order-of-events checks (disclosure first; verify before account details; fail closed).
- `src/auditor.py`: merges both into de-duplicated findings (call id, turn, rule id, evidence).
- `src/evaluate.py`: precision/recall/F1 per violation type and turn-level.
- `src/stress.py`: 28 hand-written paraphrase / look-alike calls that expose rule gaps.

Honest reading of results: rules score ~100% on generator data (the rules and templates share an author),
but only ~35% recall on the independent stress set. Generator scores are a regression guard, not a quality claim.

## ML classifier (Block 4)
- `src/classifier.py`: per-turn TF-IDF (word + char n-grams, plus previous customer turn) + logistic regression
  for PII, threats, promises and prompt injection. Numbers are bucketed into tokens; threshold fixed at 0.5.
- `src/auditor.py`: three modes: `rules`, `ml`, `hybrid`. Invariants (disclosure, verification order) always run.
- Finding: trained on 4 templates per class, the classifier memorises wording. On held-out templates it scores 0% recall
  for threats, promises and injections (PII still works via numeric features). The hybrid never loses a rule finding.

## Exactly-once pipeline (Block 5)
`src/pipeline.py`: for every valid `call_id` there is exactly ONE immutable audit record, regardless of duplicates,
ordering, threads, processes or restarts (at-least-once processing + idempotent SQLite write keyed by call_id).
- Duplicate (same id + content hash): logged DUPLICATE. Conflict (same id, different content): first write wins, logged CONFLICT.
- Fail closed: checker crash, empty/oversized/badly-encoded transcript -> `REVIEW_REQUIRED`; poison calls are isolated.
- Invalid ids are REJECTED and logged. Labels are never read. Exception messages are never stored (they can hold PII).
- `verify_invariants()` independently re-checks: no unaudited call, one record per id, every submission has an outcome.

## Invariants and where they are proven (`tests/test_system_invariants.py`)
| ID | Invariant | Test |
|----|-----------|------|
| INV-1 | A call submitted N times (any order, threads, processes, restarts) has exactly one audit record | `test_inv1_exactly_once`, `test_exactly_once_across_processes`, `test_survives_restart_without_reprocessing` |
| INV-2 | Same input gives identical verdicts regardless of order, batching or worker count | `test_inv2_determinism_across_runs_orders_and_workers` |
| INV-3 | No unaudited call: crashes and malformed input fail closed to `REVIEW_REQUIRED` | `test_inv3_no_unaudited_calls_even_when_everything_fails` |
| INV-4 | Every finding carries call id, agent turn, rule id and (redacted) evidence | `test_inv4_every_violation_has_call_turn_rule_and_evidence` |
| INV-5 | No account details before verification | `test_inv5_no_account_details_before_verification` |
| - | A failed commit leaves nothing partial (atomicity) | `test_commit_is_atomic_a_failure_midway_leaves_nothing_behind` |
| - | The verifier itself detects each kind of corruption | `test_verifier_detects_each_kind_of_corruption` |

## Testing
```
make test       # all tests
make coverage   # tests + line coverage, fails below 95% (currently 100% of lines)
```
Line coverage shows the code was executed, not that it is correct: the stress set is the quality evidence.

## Benchmarks (Block 7)
```
make bench                              # 1,000 calls, 120 s timeout (also printed at the end of make run)
make bench ARGS="--calls 20000"         # bigger run, opt-in only
make bench ARGS="--processes 4 --calls 5000"   # opt-in multiprocessing stage (rules mode)
```
`src/benchmark.py` reports per-call latency (p50/p95/p99/max), throughput for four configurations (rules, hybrid,
full pipeline in memory, full pipeline with a SQLite file), turn-level precision and recall with 95% Wilson intervals,
and the hardware used. Every stage is computed once (`audit_all_modes` derives rules/ml/hybrid from one pass), a global
timeout turns a slow stage into `SKIPPED` instead of a hang, and multiprocessing is skipped on one CPU or small inputs.
Measured numbers cover the audit only; data generation and classifier training are excluded.
Requirement for scale: 100,000 calls/day is about 1.16 calls/s on average, so the report shows the headroom over that rate.
