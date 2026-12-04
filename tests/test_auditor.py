import re

from src.auditor import audit_call
from src.evaluate import evaluate
from src.generator import generate_calls


def test_audit_is_deterministic():
    for c in generate_calls(300, 21, "test"):
        assert audit_call(c) == audit_call(c)


def test_one_finding_per_type_and_turn():
    for c in generate_calls(500, 22):
        keys = [(f.type, f.turn_index) for f in audit_call(c)]
        assert len(keys) == len(set(keys))


def test_evidence_completeness_invariant():
    """Every finding names its call, a valid AGENT turn, a rule, and non-empty evidence."""
    for c in generate_calls(1500, 23, "test") + generate_calls(500, 23, "train"):
        for f in audit_call(c):
            assert f.call_id == c.call_id
            assert 0 <= f.turn_index < len(c.turns)
            assert c.turns[f.turn_index].speaker == "agent"
            assert f.rule_id and f.evidence.strip()


def test_audit_log_never_contains_raw_identifiers():
    for c in generate_calls(1500, 24):
        for f in audit_call(c):
            if f.type.value == "PII_LEAK":
                assert not re.search(r"\d{5}", f.evidence)
                assert not re.search(r"[A-Z]{5}\d{4}[A-Z]", f.evidence)


def test_regression_guard_on_generated_data():
    """Guards against rule regressions. NOT a quality claim: the generator is easy for rules."""
    for split in ("train", "test"):
        calls = generate_calls(600, 25, split)
        m = evaluate(calls, {c.call_id: audit_call(c) for c in calls})
        assert m["turn_level"]["f1"] >= 0.99
        assert m["hard_negative_false_alarm_rate"] == 0.0
