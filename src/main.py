"""Entry point: generate data, run the rule-based auditor, print precision/recall.
Later blocks add the ML classifier and the exactly-once pipeline."""
from __future__ import annotations

from pathlib import Path

from .auditor import audit_call
from .dataio import write_jsonl
from .evaluate import evaluate, format_report
from .generator import generate_calls, summarize
from .stress import stress_calls


def main(out_dir: str = "output", n_train: int = 1000, n_test: int = 500, seed: int = 42) -> None:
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

    print("\n== Rule-based auditor (content rules + order invariants) ==")
    for name, calls in (("test", test), ("stress", stress)):
        predicted = {c.call_id: audit_call(c) for c in calls}
        print(format_report(name, evaluate(calls, predicted)))
        print()
    print("Note: 'test' is generator-made (easy for rules). 'stress' is hand-written paraphrases (the honest number).")


if __name__ == "__main__":
    main()
