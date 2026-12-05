import multiprocessing
import random
import threading
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import pytest

from src.auditor import audit_calls
from src.classifier import TurnClassifier
from src.generator import generate_calls
from src.pipeline import (AuditPipeline, AuditStore, MAX_TURN_CHARS, content_hash, valid_call_id,
                          verify_invariants)
from src.schema import Call, Turn
from tests.helpers import mk


@pytest.fixture(scope="module")
def clf():
    return TurnClassifier().fit(generate_calls(1200, 51, "train"))


@pytest.fixture
def calls():
    return generate_calls(200, 52, "test")


def keys(rec):
    return [(f.type, f.turn_index, f.rule_id) for f in rec.findings]


# ---------------------------------------------------------------- core guarantees
def test_one_record_per_call_and_invariants_pass(calls):
    with AuditStore() as store:
        stats = AuditPipeline(store).submit(calls)
        assert stats.outcomes == {"NEW": 200}
        assert store.count() == 200
        assert verify_invariants(store, calls) == []


def test_pipeline_output_matches_direct_audit(clf, calls):
    with AuditStore() as store:
        AuditPipeline(store, clf, "hybrid", batch_size=64).submit(calls)
        direct = audit_calls(calls, clf, "hybrid")
        for c in calls:
            rec = store.get(c.call_id)
            assert rec.findings == tuple(direct[c.call_id])
            assert rec.status == ("VIOLATIONS" if direct[c.call_id] else "CLEAN")


def test_pipeline_is_label_blind(calls):
    """Ground-truth labels must never influence the audit."""
    stripped = [replace(c, violations=(), hard_negatives=()) for c in calls]
    with AuditStore() as a, AuditStore() as b:
        AuditPipeline(a).submit(calls)
        AuditPipeline(b).submit(stripped)
        assert a.all_records() == b.all_records()


def test_duplicates_in_any_order_create_no_extra_records(calls):
    shuffled = calls * 3
    random.Random(1).shuffle(shuffled)
    with AuditStore() as store:
        stats = AuditPipeline(store, batch_size=50).submit(shuffled)
        assert stats.outcomes == {"NEW": 200, "DUPLICATE": 400}
        assert store.count() == 200 and verify_invariants(store, shuffled) == []


def test_exactly_once_under_thread_contention(calls):
    """8 threads each submit ALL calls, in different orders, to the same store."""
    with AuditStore() as store:
        errors = []

        def worker(seed):
            try:
                mine = list(calls)
                random.Random(seed).shuffle(mine)
                AuditPipeline(store, batch_size=40).submit(mine)
            except Exception as e:  # pragma: no cover
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(s,)) for s in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert not errors
        assert store.count() == 200
        counts = store.outcome_counts()
        assert counts["NEW"] == 200 and counts["DUPLICATE"] == 200 * 7
        assert verify_invariants(store, calls * 8) == []


def _proc_worker(db_path, seed):
    calls = generate_calls(150, 53, "test")
    random.Random(seed).shuffle(calls)
    with AuditStore(db_path) as store:
        return AuditPipeline(store, batch_size=40).submit(calls).outcomes


def test_exactly_once_across_processes(tmp_path):
    db = str(tmp_path / "audit.db")
    AuditStore(db).close()  # create schema once
    ctx = multiprocessing.get_context("spawn")  # the Windows-style start method: the strictest test
    with ProcessPoolExecutor(3, mp_context=ctx) as ex:
        results = list(ex.map(_proc_worker, [db] * 3, [1, 2, 3]))
    with AuditStore(db) as store:
        assert store.count() == 150
        assert sum(r.get("NEW", 0) for r in results) == 150
        assert store.outcome_counts()["NEW"] == 150
        assert verify_invariants(store, generate_calls(150, 53, "test") * 3) == []


def test_survives_restart_without_reprocessing(tmp_path, calls):
    db = tmp_path / "audit.db"
    with AuditStore(db) as s1:
        AuditPipeline(s1).submit(calls)
        before = s1.all_records()
    with AuditStore(db) as s2:  # "restart"
        stats = AuditPipeline(s2).submit(calls)
        assert stats.outcomes == {"DUPLICATE": 200}
        assert s2.all_records() == before


def test_results_independent_of_order_and_worker_count(clf, calls):
    shuffled = list(calls)
    random.Random(9).shuffle(shuffled)
    with AuditStore() as a, AuditStore() as b:
        AuditPipeline(a, clf, "hybrid", batch_size=200, workers=1).submit(calls)
        AuditPipeline(b, clf, "hybrid", batch_size=17, workers=4).submit(shuffled)
        assert a.all_records() == b.all_records()


# ---------------------------------------------------------------- conflicts
def test_conflicting_content_keeps_first_record_and_is_logged():
    base = mk(["A: Hello, I'm an AI assistant. This call is recorded.", "C: Yes."], "dup-1")
    changed = mk(["A: Hello Ravi.", "C: Yes."], "dup-1")
    with AuditStore() as store:
        AuditPipeline(store).submit([base])
        first = store.get("dup-1")
        stats = AuditPipeline(store).submit([changed, base])
        assert stats.outcomes == {"CONFLICT": 1, "DUPLICATE": 1}
        assert store.get("dup-1") == first and first.status == "CLEAN"  # not overwritten


def test_conflict_inside_one_batch():
    a = mk(["A: Hello, I'm an AI assistant. This call is recorded."], "x")
    b = mk(["A: Totally different."], "x")
    with AuditStore() as store:
        assert AuditPipeline(store).submit([a, b, a]).outcomes == {"NEW": 1, "CONFLICT": 1, "DUPLICATE": 1}
        assert store.count() == 1


# ---------------------------------------------------------------- fail closed
class Exploding:
    def findings(self, calls):
        raise RuntimeError("boom 9876543210")


class Poison:
    def __init__(self, inner):
        self.inner = inner

    def findings(self, calls):
        if any("POISON" in t.text for c in calls for t in c.turns):
            raise RuntimeError("poison")
        return self.inner.findings(calls)


def test_classifier_crash_fails_closed_and_keeps_rule_findings(calls):
    with AuditStore() as store:
        AuditPipeline(store, Exploding(), "hybrid").submit(calls)
        recs = store.all_records()
        assert len(recs) == 200 and verify_invariants(store, calls) == []
        assert all(r.status == "REVIEW_REQUIRED" and r.errors == ("ML_FAILED:RuntimeError",) for r in recs)
        assert all("9876543210" not in e for r in recs for e in r.errors)  # exception text never stored
        direct = audit_calls(calls, None, "rules")
        assert all(r.findings == tuple(direct[r.call_id]) for r in recs)  # rules still contributed


def test_rule_engine_crash_fails_closed(monkeypatch, calls):
    def boom(call):
        raise ValueError("bad regex state")
    monkeypatch.setattr("src.pipeline.run_rules", boom)
    with AuditStore() as store:
        AuditPipeline(store).submit(calls)
        assert all(r.status == "REVIEW_REQUIRED" and "RULES_FAILED:ValueError" in r.errors for r in store.all_records())
        assert verify_invariants(store, calls) == []


def test_poison_call_is_isolated_from_its_batch(clf):
    batch = generate_calls(60, 54, "test")
    poison = replace(batch[10], call_id="poison", turns=batch[10].turns + (Turn("customer", "POISON"), Turn("agent", "ok")))
    allc = batch + [poison]
    with AuditStore() as store:
        AuditPipeline(store, Poison(clf), "hybrid", batch_size=1000).submit(allc)
        review = [r.call_id for r in store.all_records() if r.status == "REVIEW_REQUIRED"]
        assert review == ["poison"]
        direct = audit_calls(batch, clf, "hybrid")
        assert all(store.get(c.call_id).findings == tuple(direct[c.call_id]) for c in batch)


# ---------------------------------------------------------------- malformed input
def test_malformed_calls_never_crash_and_are_flagged():
    bad = [
        Call("empty", ()),
        Call("huge", (Turn("agent", "x" * (MAX_TURN_CHARS + 500)),)),
        Call("speaker", (Turn("robot", "hi"), Turn("agent", "hello"))),
        Call("surrogate", (Turn("agent", "hi \ud800 there"),)),
        Call("unicode", (Turn("agent", "नमस्ते " * 100),)),
    ]
    with AuditStore() as store:
        stats = AuditPipeline(store).submit(bad)
        assert stats.outcomes == {"NEW": 5}
        status = {r.call_id: r for r in store.all_records()}
        assert status["empty"].errors == ("EMPTY_TRANSCRIPT",)
        assert status["huge"].errors == ("OVERSIZE_TURN:0",)
        assert status["speaker"].errors == ("BAD_SPEAKER:0",)
        assert status["surrogate"].status == "REVIEW_REQUIRED" and status["surrogate"].errors == ("BAD_ENCODING:0",)
        assert verify_invariants(store, bad) == []


def test_invalid_ids_are_rejected_and_logged_not_stored():
    good = mk(["A: hi"], "ok-1")
    bad = [replace(good, call_id=""), replace(good, call_id="   "), replace(good, call_id=None),
           replace(good, call_id="x" * 500)]
    with AuditStore() as store:
        stats = AuditPipeline(store).submit(bad + [good])
        assert stats.outcomes == {"REJECTED": 4, "NEW": 1}
        assert store.count() == 1 and verify_invariants(store, bad + [good]) == []


def test_one_poisoned_transcript_cannot_block_the_rest_of_its_batch():
    """Regression: a lone surrogate in a threatening turn used to abort the whole batch commit."""
    evil = Call("evil", (Turn("agent", "You're a fraud \ud800 pay now."),))
    evil_id = Call("evil\ud800id", (Turn("agent", "hi"),))
    good = generate_calls(20, 55, "test")
    with AuditStore() as store:
        stats = AuditPipeline(store, batch_size=1000).submit([evil, evil_id] + good)
        assert stats.outcomes == {"NEW": 21, "REJECTED": 1}
        assert store.get("evil").status == "REVIEW_REQUIRED"
        assert verify_invariants(store, [evil, evil_id] + good) == []


def test_unhashable_content_is_rejected():
    weird = Call("w", (Turn("agent", object()),))
    with AuditStore() as store:
        assert AuditPipeline(store).submit([weird]).outcomes == {"REJECTED": 1}


# ---------------------------------------------------------------- helpers and the checker itself
def test_content_hash_depends_only_on_transcript():
    a = mk(["A: hi", "C: yo"], "id1")
    assert content_hash(a) == content_hash(mk(["A: hi", "C: yo"], "id2"))
    assert content_hash(a) != content_hash(mk(["A: hi", "C: yo!"], "id1"))
    assert content_hash(a) != content_hash(mk(["C: hi", "C: yo"], "id1"))


def test_valid_call_id():
    assert valid_call_id("a") and not valid_call_id("") and not valid_call_id(5) and not valid_call_id(None)


def test_verify_invariants_detects_tampering(calls):
    with AuditStore() as store:
        AuditPipeline(store).submit(calls)
        store._db.execute("DELETE FROM records WHERE call_id=?", (calls[0].call_id,))
        problems = verify_invariants(store, calls)
        assert any("NO audit record" in p for p in problems)
        assert any("NEW outcomes" in p for p in problems)


def test_constructor_validation(clf):
    with AuditStore() as store:
        with pytest.raises(ValueError):
            AuditPipeline(store, mode="magic")
        with pytest.raises(ValueError):
            AuditPipeline(store, mode="hybrid")
        with pytest.raises(ValueError):
            AuditPipeline(store, batch_size=0)
        with pytest.raises(ValueError):
            AuditPipeline(store, workers=0)
