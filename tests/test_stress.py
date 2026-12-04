from src.auditor import audit_call
from src.evaluate import evaluate
from src.stress import stress_calls


def test_stress_set_is_well_formed():
    calls = stress_calls()
    assert len(calls) == 28 and len({c.call_id for c in calls}) == 28
    for c in calls:
        assert [t.speaker for t in c.turns][0] == "agent"
        for v in c.violations:
            assert c.turns[v.turn_index].speaker == "agent"


def test_stress_regression_floor():
    """Documents today's honest level (turn recall ~0.35). Raise the floor when the auditor improves."""
    calls = stress_calls()
    m = evaluate(calls, {c.call_id: audit_call(c) for c in calls})
    assert m["turn_level"]["recall"] >= 0.30
