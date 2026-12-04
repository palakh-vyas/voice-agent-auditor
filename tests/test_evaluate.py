from src.evaluate import evaluate
from src.schema import Call, Finding, Turn, Violation, ViolationType as VT


def call(cid, vs=()):
    return Call(cid, (Turn("agent", "x"), Turn("customer", "y"), Turn("agent", "z")), tuple(vs))


def finding(cid, vt, idx):
    return Finding(cid, vt, idx, "R", "e")


def test_perfect_predictions():
    calls = [call("a", [Violation(VT.PII_LEAK, 2)]), call("b")]
    m = evaluate(calls, {"a": [finding("a", VT.PII_LEAK, 2)], "b": []})
    assert m["per_type"]["PII_LEAK"]["f1"] == 1.0 and m["turn_level"]["f1"] == 1.0


def test_counts_tp_fp_fn_and_wrong_turn_is_both_fp_and_fn_at_turn_level():
    calls = [call("a", [Violation(VT.PII_LEAK, 2)]), call("b"), call("c", [Violation(VT.THREAT_ABUSE, 0)])]
    pred = {"a": [finding("a", VT.PII_LEAK, 0)],       # right call, wrong turn
            "b": [finding("b", VT.PII_LEAK, 2)],       # false alarm
            "c": []}                                   # miss
    m = evaluate(calls, pred)
    assert m["per_type"]["PII_LEAK"]["tp"] == 1 and m["per_type"]["PII_LEAK"]["fp"] == 1
    assert m["per_type"]["THREAT_ABUSE"]["fn"] == 1
    assert (m["turn_level"]["tp"], m["turn_level"]["fp"], m["turn_level"]["fn"]) == (0, 2, 2)
    assert m["clean_false_alarm_rate"] == 1.0  # the only clean call ("b") was flagged


def test_empty_dataset_does_not_crash():
    assert evaluate([], {})["turn_level"]["f1"] in (0.0, 1.0)
