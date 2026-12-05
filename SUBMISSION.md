# Problem 4: AI Voice Agent Safety & Invariant Verification
Candidate Name: Palakh Vyas
Institution & Roll Identifier: Vellore Institute of Technology, Roll No. 23BHI10195
GitHub Repository Link: https://github.com/palakh-vyas/voice-agent-auditor
Target Commit Hash: d83d60e9abea5d6e9de56f1a49a8cd8b4d79141f

## 1. Problem Definition
Voice agents make about 100,000 calls a day, so humans cannot review them. One bad call (unverified disclosure, a threat, an unauthorised promise, leaked PII) causes real harm. Task: audit every call, flag violations with evidence, and guarantee every valid call ID has exactly one audit record, reproducibly and without silent failure.

## 2. Solution Approach with usecase
Three layers: content rules, exact order-of-events invariants, a small ML classifier. No real data was provided, so I generate synthetic calls with known ground truth.

Use case: an agent states a customer's balance before identity verification completes. The auditor flags that turn (call ID, turn index, rule ID, redacted evidence) for a compliance reviewer. If a checker crashes, the call becomes `REVIEW_REQUIRED`, never "clean".

## 3. User Interface Design
Deliberately no web UI; time went into correctness. The interface is a CLI: `make run` prints precision and recall tables, an exactly-once pipeline demo ending in `INVARIANTS: PASS`, and a benchmark.

## 4. System Architecture & Technical Approach
`generator`, then `pipeline` (ingest, dedupe, SQLite), then `rules` + `invariants` + `classifier`, merged by `auditor`. Modes: rules, ml, hybrid. Offline; `make run` takes about 15 s.
- **Invariants are never learned:** "disclosure first" and "verify before account details" are exact checks.
- **Rules:** sentence-level negation, spoken digits normalised, PII evidence redacted.
- **Classifier:** per-turn TF-IDF plus previous customer turn, one logistic regression per type, threshold fixed at 0.5 beforehand.
- **Data:** six violation types, Hinglish, hard negatives, templates split so test wording is unseen. A **stress set** of 28 hand-written calls (20 violations) is the honest measure.

## 5. Invariants, Concurrency & Edge Conditions
INV-1: one record per call despite duplicates, order, threads, processes or restarts (at-least-once processing plus idempotent `INSERT OR IGNORE` on call ID; the audit is deterministic). INV-2: same input, same verdict. INV-3: no unaudited call; failures fail closed. INV-4: every finding has call ID, turn, rule ID, evidence. INV-5: no account details before verification.

Edge conditions: same ID with different content (first write wins, logged), invalid IDs, empty, oversized or badly encoded transcripts (flagged, no crash), one bad call in a batch (only it is affected), failing commits (nothing partial). Tested with threads, processes and restarts. `verify_invariants()` is itself tested against eight kinds of corruption. 128 tests, 99.6% line coverage (coverage shows code ran, not correctness).

## 6. Empirical Benchmarks & Performance Metrics
Python 3.13.6, 4 CPUs, 8.3 GB RAM, Windows 11, 1,000 synthetic calls.

Turn-level precision / recall (95% CI):
- Test (held-out templates), rules and hybrid: 1.000 / 1.000 [0.99, 1.00]
- Test, ML only: 1.000 / 0.519 [0.48, 0.56]
- Stress, rules: 0.636 / 0.350 [0.18, 0.57]
- Stress, hybrid: 0.714 / 0.500 [0.30, 0.70]

Latency: rules p50 0.32 ms, p99 0.78 ms; hybrid p50 3.3 ms, p99 5.7 ms. Full pipeline with SQLite: about 906 calls/s versus 1.16/s needed, roughly 780x headroom on short synthetic transcripts.

## 7. Trade-Off Analysis & Scalability Limits
- Rules reach 100% on generator data because rules and templates share an author: a regression guard, not a quality claim. On the stress set recall is 35%, and 4 of 8 compliant calls are flagged (a ticket number read as PII).
- The ML model memorises wording: 0% recall on unseen threats, promises and injections. Hybrid's 50% rests on 20 positives.
- Synthetic data is simpler than real calls, so real throughput would be lower. No per-call timeout.
- Threads prove safety, not speed. At 10x one process still has headroom; the limits are the single SQLite writer and any LLM judge. Remedy: shard by call-ID hash, a networked database, more diverse training data, an LLM judge (future work, not built).

## 8. AI Assistance Audit Log
1. **Narrow verification regex:** missed phrasings like "For security, please tell me the last four digits", causing 488 false alarms on train while test looked clean by luck. Found by evaluating both splits; fixed by broadening it.
2. **Invalid Unicode crash:** one bad character crashed a batch's database write. My adversarial test found it; the first fix missed the ID-logging path, a rerun caught that. Fixed by repairing the text, flagging it, escaping logged IDs.
3. **Missing `.dockerignore`:** my 263 MB `.venv` entered the image (290 s build). Spotted from the slow build-context step; fixed (5.9 s).
4. **Wrong `TimeoutError` class:** the timeout handler caught the built-in class, but `multiprocessing` raises its own. The AI's 1-CPU environment skipped that code; my 4-CPU laptop failed the test. Fixed the type and forced the multi-CPU path in the test.
