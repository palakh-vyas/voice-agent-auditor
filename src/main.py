"""Entry point (`make run`): generate data, train the classifier, compare rules / ML / hybrid, then run the
exactly-once pipeline demo (duplicates, conflicts, bad input, restart, simulated crash) and verify invariants.
Block 7 adds throughput benchmarks."""
from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path

from .auditor import audit_all_modes, audit_calls
from .benchmark import format_benchmark, run_benchmark
from .classifier import TurnClassifier
from .dataio import write_jsonl
from .evaluate import evaluate, format_comparison
from .generator import generate_calls, summarize
from .pipeline import AuditPipeline, AuditStore, valid_call_id, verify_invariants
from .schema import Call
from .stress import stress_calls

import time


class _CrashingClassifier:
    """Demo only: simulates the ML component dying, to show the pipeline fails closed."""
    def findings(self, calls):
        raise RuntimeError("simulated classifier outage")


def _fmt(outcomes: dict[str, int]) -> str:
    return " | ".join(f"{k} {outcomes.get(k, 0)}" for k in ("NEW", "DUPLICATE", "CONFLICT", "REJECTED"))


def _pipeline_demo(out: Path, clf: TurnClassifier, test: list[Call], seed: int) -> None:
    rng = random.Random(seed)
    unique = list(test)
    dupes = rng.sample(unique, min(600, len(unique)))
    conflicts = [replace(c, turns=c.turns[:-1] + (replace(c.turns[-1], text=c.turns[-1].text + " (edited)"),))
                 for c in rng.sample(unique, min(5, len(unique)))]
    bad = [Call("", unique[0].turns), Call("   ", unique[0].turns), Call("empty-transcript", ())]
    stream = unique + dupes + conflicts + bad
    rng.shuffle(stream)

    db = out / "audit.db"
    for suffix in ("", "-wal", "-shm"):
        Path(str(db) + suffix).unlink(missing_ok=True)

    print("\n== Exactly-once pipeline (SQLite store, 4 worker threads, shuffled stream) ==")
    with AuditStore(db) as store:
        stats = AuditPipeline(store, clf, "hybrid", batch_size=250, workers=4).submit(stream)
        print(f"submitted {stats.submitted}: {len(unique)} unique + {len(dupes)} exact duplicates + "
              f"{len(conflicts)} same-id/different-content + {len(bad)} malformed")
        print(f"outcomes: {_fmt(stats.outcomes)}  ({stats.seconds:.1f}s)")
        distinct = len({c.call_id for c in stream if valid_call_id(c.call_id)})
        print(f"audit records in store: {store.count()} == distinct valid call ids submitted: {distinct}")
        print("(conflict policy: first write wins, so in a shuffled stream either copy may be the one kept)")
        direct = audit_calls(unique, clf, "hybrid")
        same = all(store.get(c.call_id).findings == tuple(direct[c.call_id]) for c in unique)
        print(f"pipeline findings identical to direct audit: {same}")
        review = [r.call_id for r in store.all_records() if r.status == "REVIEW_REQUIRED"]
        print(f"calls routed to human review (fail closed): {review}")
        problems = verify_invariants(store, stream)
        print("INVARIANTS:", "PASS" if not problems else f"FAIL {problems}")

    with AuditStore(db) as store:  # a restart: new process, same file
        stats = AuditPipeline(store, clf, "hybrid", batch_size=250).submit(unique)
        print(f"after restart, re-submitting {len(unique)} calls: {_fmt(stats.outcomes)} (no record changed)")
        problems = verify_invariants(store, stream + unique)
        print("INVARIANTS after restart:", "PASS" if not problems else f"FAIL {problems}")

    with AuditStore() as store:  # simulated crash of the ML component
        sample = unique[:200]
        AuditPipeline(store, _CrashingClassifier(), "hybrid").submit(sample)
        statuses = {r.status for r in store.all_records()}
        print(f"simulated classifier outage on {len(sample)} calls: {store.count()} records, statuses {sorted(statuses)}, "
              f"invariants {'PASS' if not verify_invariants(store, sample) else 'FAIL'}")


def main(out_dir: str = "output", n_train: int = 3000, n_test: int = 1000, seed: int = 42) -> None:
    out = Path(out_dir)
    train = generate_calls(n_train, seed, "train")
    test = generate_calls(n_test, seed, "test")
    stress = stress_calls()
    write_jsonl(train, out / "train_calls.jsonl")
    write_jsonl(test, out / "test_calls.jsonl")

    print("Yubi P4 Voice Agent Auditor")
    for name, calls in (("train", train), ("test", test)):
        s = summarize(calls)
        print(f"[{name}] {s['calls']} calls generated: {s['clean']} clean, {s['violating']} violating "
              f"({s['multi_violation']} multi-violation), {s['with_hard_negatives']} with hard negatives")

    t0 = time.perf_counter()
    clf = TurnClassifier().fit(train)
    print(f"\nClassifier trained on {n_train} train-split calls in {time.perf_counter() - t0:.1f}s (threshold fixed at {clf.threshold}).")

    results, acc = {}, {}
    for name, calls in (("test", test), ("stress", stress)):
        for mode, findings in audit_all_modes(calls, clf).items():  # each stage computed once, modes derived
            results[(name, mode)] = acc[f"{name}/{mode}"] = evaluate(calls, findings)
    print("\n== Rules vs ML vs hybrid (turn-level exact match) ==")
    print("test   = generator calls with HELD-OUT template wording (easy for rules: same author)")
    print("stress = 28 hand-written paraphrase / look-alike calls (the honest number)")
    print(format_comparison(results))

    _pipeline_demo(out, clf, test, seed)

    print("\n== Benchmark (small run: 1,000 calls, 120 s timeout; the 100,000-call run is never automatic) ==")
    print(format_benchmark(run_benchmark(clf, test, stress, accuracy=acc)))


if __name__ == "__main__":  # pragma: no cover
    main()
