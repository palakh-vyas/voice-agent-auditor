"""The five headline invariants (INV-1..INV-5) proven end to end through the pipeline, plus tests that
deliberately BREAK things to show the safeguards and the verifier really work.
Section 5 of SUBMISSION.md maps to this file."""
import random
from dataclasses import replace

import pytest

from src.auditor import audit_calls
from src.classifier import TurnClassifier
from src.evaluate import evaluate, format_report
from src.generator import generate_calls
from src.pipeline import (AuditPipeline, AuditRecord, AuditStore, MAX_TURNS, verify_invariants)
from src.schema import Call, Finding, Turn, ViolationType as VT


@pytest.fixture(scope="module")
def clf():
    return TurnClassifier().fit(generate_calls(1200, 61, "train"))


@pytest.fixture
def calls():
    return generate_calls(300, 62, "test")


# ====================================================================== INV-1..INV-5
def test_inv1_exactly_once(calls):
    """A call submitted N times (any order, many workers) yields one audit record."""
    stream = calls * 5
    random.Random(3).shuffle(stream)
    with AuditStore() as store:
        AuditPipeline(store, batch_size=37, workers=4).submit(stream)
        assert store.count() == len(calls)
        assert store.outcome_counts() == {"NEW": 300, "DUPLICATE": 1200}
        assert verify_invariants(store, stream) == []


def test_inv2_determinism_across_runs_orders_and_workers(clf, calls):
    """Same input -> identical verdicts, however it is scheduled."""
    runs = []
    for seed, workers, batch in ((1, 1, 300), (2, 4, 13), (3, 2, 100)):
        stream = list(calls)
        random.Random(seed).shuffle(stream)
        with AuditStore() as store:
            AuditPipeline(store, clf, "hybrid", batch_size=batch, workers=workers).submit(stream)
            runs.append(store.all_records())
    assert runs[0] == runs[1] == runs[2]


def test_inv3_no_unaudited_calls_even_when_everything_fails(calls):
    """Crashing ML + malformed inputs + bad ids: every valid id still ends with a verdict."""
    class Boom:
        def findings(self, c):
            raise RuntimeError("down")

    weird = [Call("w-empty", ()), Call("w-huge-turns", tuple(Turn("agent", "x") for _ in range(MAX_TURNS + 5))),
             Call("w-int-text", (Turn("agent", 123),)), Call("", (Turn("agent", "x"),))]
    stream = calls + weird
    with AuditStore() as store:
        AuditPipeline(store, Boom(), "hybrid").submit(stream)
        valid = {c.call_id for c in stream if c.call_id}
        assert {r.call_id for r in store.all_records()} == valid
        assert all(r.status == "REVIEW_REQUIRED" for r in store.all_records())
        assert verify_invariants(store, stream) == []


def test_inv4_every_violation_has_call_turn_rule_and_evidence(clf, calls):
    with AuditStore() as store:
        AuditPipeline(store, clf, "hybrid").submit(calls)
        by_id = {c.call_id: c for c in calls}
        n = 0
        for r in store.all_records():
            for f in r.findings:
                n += 1
                assert f.call_id == r.call_id
                assert by_id[r.call_id].turns[f.turn_index].speaker == "agent"
                assert f.rule_id and f.evidence.strip()
        assert n > 0


def test_inv5_no_account_details_before_verification(calls):
    """The order invariant matches ground truth exactly on 300 generated calls."""
    with AuditStore() as store:
        AuditPipeline(store).submit(calls)
        for c in calls:
            truth = {v.turn_index for v in c.violations if v.type == VT.UNVERIFIED_ACCOUNT_INFO}
            got = {f.turn_index for f in store.get(c.call_id).findings if f.type == VT.UNVERIFIED_ACCOUNT_INFO}
            assert got == truth


# ====================================================================== break things on purpose
def test_commit_is_atomic_a_failure_midway_leaves_nothing_behind():
    good = AuditRecord("a", "h1", "CLEAN", (), ())
    bad = AuditRecord("b", "h2", "CLEAN", (), ({1},))  # a set is not JSON-serialisable -> fails mid-transaction
    with AuditStore() as store:
        with pytest.raises(TypeError):
            store.commit([("a", "h1", False), ("b", "h2", False)], {"a": good, "b": bad})
        assert store.count() == 0 and store.outcome_counts() == {}  # nothing partial: "a" was rolled back too
        assert store.commit([("a", "h1", False)], {"a": good}) == ["NEW"]  # and the store is still usable


def test_sanitizer_repairs_and_flags_bad_text_and_too_many_turns():
    many = Call("many", tuple(Turn("agent", "hello") for _ in range(MAX_TURNS + 10)))
    bad_text = Call("bt", (Turn("agent", 123),))
    with AuditStore() as store:
        AuditPipeline(store).submit([many, bad_text])
        assert "TOO_MANY_TURNS" in store.get("many").errors
        assert store.get("bt").errors == ("BAD_TEXT:0",)


def _stub(records, counts):
    class Stub:
        def all_records(self):
            return records

        def outcome_counts(self):
            return counts
    return Stub()


def _call(cid="a"):
    return Call(cid, (Turn("agent", "x"),))


def test_verifier_detects_each_kind_of_corruption():
    f_ok = Finding("a", VT.PII_LEAK, 0, "R", "evidence")
    cases = {
        "duplicate audit records": _stub([AuditRecord("a", "h", "CLEAN", (), ())] * 2, {"NEW": 2}),
        "never submitted": _stub([AuditRecord("zzz", "h", "CLEAN", (), ())], {"NEW": 1}),
        "ingest log has": _stub([AuditRecord("a", "h", "CLEAN", (), ())], {"NEW": 1, "DUPLICATE": 9}),
        "invalid status": _stub([AuditRecord("a", "h", "MAYBE", (), ())], {"NEW": 1}),
        "CLEAN but has": _stub([AuditRecord("a", "h", "CLEAN", (f_ok,), ())], {"NEW": 1}),
        "without a reason": _stub([AuditRecord("a", "h", "REVIEW_REQUIRED", (), ())], {"NEW": 1}),
        "incomplete finding": _stub([AuditRecord("a", "h", "VIOLATIONS", (replace(f_ok, evidence="  "),), ())], {"NEW": 1}),
        "NO audit record": _stub([], {}),
    }
    for expected, store in cases.items():
        problems = verify_invariants(store, [_call("a")])
        assert any(expected in p for p in problems), (expected, problems)


def test_verifier_passes_a_healthy_stub():
    ok = AuditRecord("a", "h", "VIOLATIONS", (Finding("a", VT.PII_LEAK, 0, "R", "evidence"),), ())
    assert verify_invariants(_stub([ok], {"NEW": 1}), [_call("a")]) == []
    assert ok.flagged and not AuditRecord("a", "h", "CLEAN", (), ()).flagged


def test_format_report_lists_every_type_and_the_totals():
    calls = generate_calls(100, 63, "test")
    text = format_report("t", evaluate(calls, audit_calls(calls, None, "rules")))
    for vt in VT:
        assert vt.value in text
    assert "TURN-LEVEL" in text and "false alarms" in text
