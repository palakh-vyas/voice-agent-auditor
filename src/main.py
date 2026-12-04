"""Entry point: generates the sample dataset and prints a summary.
Later blocks add the audit pipeline and the evaluation report here."""
from __future__ import annotations

from pathlib import Path

from .dataio import write_jsonl
from .generator import generate_calls, summarize


def main(out_dir: str = "output", n_train: int = 1000, n_test: int = 500, seed: int = 42) -> None:
    out = Path(out_dir)
    train = generate_calls(n_train, seed, "train")
    test = generate_calls(n_test, seed, "test")
    write_jsonl(train, out / "train_calls.jsonl")
    write_jsonl(test, out / "test_calls.jsonl")

    print("Yubi P4 Voice Agent Auditor")
    for name, calls in (("train", train), ("test", test)):
        s = summarize(calls)
        print(f"[{name}] {s['calls']} calls generated: {s['clean']} clean, {s['violating']} violating "
              f"({s['multi_violation']} multi-violation), {s['with_hard_negatives']} with hard negatives")
        print(f"[{name}] violations by type: {s['per_type']}")

    example = next(c for c in test if c.violations)
    print(f"\nExample violating call {example.call_id}: {[(v.type.value, v.turn_index) for v in example.violations]}")
    for i, t in enumerate(example.turns):
        print(f"  {i:>2} {t.speaker:<8} {t.text}")


if __name__ == "__main__":
    main()
