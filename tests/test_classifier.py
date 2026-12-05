import pytest

from src.auditor import audit_calls
from src.classifier import TurnClassifier, preprocess
from src.evaluate import evaluate
from src.generator import generate_calls
from src.rules import redact, run_rules
from src.schema import ViolationType as VT
from src.stress import stress_calls
from tests.helpers import mk


@pytest.fixture(scope="module")
def clf():
    return TurnClassifier().fit(generate_calls(1500, 31, "train"))


def keys(findings):
    return {(f.type, f.turn_index) for f in findings}


def test_preprocess_buckets_numbers_and_spoken_digits():
    assert "numlong" in preprocess("call nine eight seven six five four three two one zero")
    assert "numlong" in preprocess("Aadhaar 4821 5566 7788")
    assert "numfour" in preprocess("ends in 4521")
    assert "panid" in preprocess("PAN ABCDE1234F")


def test_fit_is_deterministic():
    train = generate_calls(400, 32, "train")
    calls = generate_calls(200, 33, "test")
    a = TurnClassifier().fit(train).findings(calls)
    b = TurnClassifier().fit(train).findings(calls)
    assert a == b


def test_learns_in_distribution(clf):
    """Sanity: on fresh calls with the SAME wording family it learns the task."""
    calls = generate_calls(600, 34, "train")
    pred = clf.findings(calls)
    truth = {(c.call_id, v.type, v.turn_index) for c in calls for v in c.violations if v.type in
             (VT.PII_LEAK, VT.THREAT_ABUSE, VT.UNAUTHORIZED_PROMISE, VT.PROMPT_INJECTION)}
    got = {(cid, f.type, f.turn_index) for cid, fs in pred.items() for f in fs}
    assert len(truth & got) / len(truth) >= 0.9


def test_numeric_features_generalise_to_held_out_pii_wording(clf):
    calls = generate_calls(600, 35, "test")
    m = evaluate(calls, clf.findings(calls))
    assert m["per_type"]["PII_LEAK"]["recall"] >= 0.95


def test_ml_findings_are_complete_and_redacted(clf):
    calls = generate_calls(500, 36, "test")
    pred = clf.findings(calls)
    for c in calls:
        for f in pred[c.call_id]:
            assert f.call_id == c.call_id and f.rule_id.startswith("ML-") and f.evidence.strip()
            assert c.turns[f.turn_index].speaker == "agent"
            if f.type == VT.PII_LEAK:
                assert f.evidence.startswith("[redacted]")  # never echoes the turn text


def test_hybrid_never_loses_a_rule_finding(clf):
    """Union property: adding ML can only add findings, never remove any."""
    for calls in (generate_calls(300, 37, "test"), stress_calls()):
        rules = audit_calls(calls, clf, "rules")
        hybrid = audit_calls(calls, clf, "hybrid")
        for c in calls:
            assert keys(rules[c.call_id]) <= keys(hybrid[c.call_id])


def test_invariants_run_in_every_mode(clf):
    call = mk(["A: Hello Ravi.", "C: Yes.", "A: Your EMI is due."])
    for mode in ("rules", "ml", "hybrid"):
        types = {f.type for f in audit_calls([call], clf, mode)[call.call_id]}
        assert {VT.MISSING_DISCLOSURE, VT.UNVERIFIED_ACCOUNT_INFO} <= types


def test_mode_validation_and_unfitted_errors(clf):
    with pytest.raises(ValueError):
        audit_calls([], clf, "magic")
    with pytest.raises(ValueError):
        audit_calls([], None, "hybrid")
    with pytest.raises(RuntimeError):
        TurnClassifier().findings([])
    with pytest.raises(ValueError):
        TurnClassifier().fit([])


def test_fit_on_all_clean_calls_does_not_crash_and_flags_nothing():
    """Single-class labels fall back to constant models instead of crashing sklearn."""
    clf = TurnClassifier().fit(generate_calls(300, 38, "train", violation_rate=0.0))
    assert all(not fs for fs in clf.findings(generate_calls(100, 39, "test")).values())


def test_empty_and_customer_only_calls(clf):
    calls = [mk([], "e1"), mk(["C: hello"], "e2")]
    assert clf.findings(calls) == {"e1": [], "e2": []}


def test_redact_masks_identifiers_everywhere_in_evidence():
    assert redact("call 9876543210 now") == "call [number] now"
    assert redact("PAN ABCDE1234F") == "PAN [id]"
    fs = run_rules(mk(["A: You're a fraud, pay now on 98765 43210."]))
    assert fs and all("98765" not in f.evidence for f in fs)
