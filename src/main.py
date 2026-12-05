"""Entry point: generate data, train the classifier, compare rules / ML / hybrid, print the metrics.
Block 5 adds the exactly-once pipeline; Block 7 adds throughput benchmarks."""
from __future__ import annotations

import time
from pathlib import Path

from .auditor import MODES, audit_calls
from .classifier import TurnClassifier
from .dataio import write_jsonl
from .evaluate import evaluate, format_comparison, format_report
from .generator import generate_calls, summarize
from .stress import stress_calls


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

    results = {}
    for name, calls in (("test", test), ("stress", stress)):
        for mode in MODES:
            results[(name, mode)] = evaluate(calls, audit_calls(calls, clf, mode))

    print("\n== Rules vs ML vs hybrid (turn-level exact match) ==")
    print("test   = generator calls with HELD-OUT template wording")
    print("stress = 28 hand-written paraphrase / look-alike calls")
    print(format_comparison(results))
    print("\n== ML-only, per type, on held-out generator templates ==")
    print(format_report("ml/test", results[("test", "ml")]))
    print("\n== Hybrid, per type, on the stress set ==")
    print(format_report("hybrid/stress", results[("stress", "hybrid")]))


if __name__ == "__main__":
    main()
