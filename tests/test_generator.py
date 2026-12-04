import pytest

from src.dataio import read_jsonl, write_jsonl
from src.generator import POOLS, VALID_SPLITS, generate_calls, summarize
from src.schema import ViolationType as VT


def test_deterministic_same_seed_same_calls():
    assert generate_calls(200, seed=7, split="train") == generate_calls(200, seed=7, split="train")


def test_different_seed_or_split_changes_calls():
    assert generate_calls(50, 1) != generate_calls(50, 2)
    assert generate_calls(50, 1, "train") != generate_calls(50, 1, "test")


def test_call_ids_unique():
    ids = [c.call_id for c in generate_calls(1000, 3)]
    assert len(ids) == len(set(ids))


def test_ground_truth_is_well_formed():
    for c in generate_calls(1000, 4, "train") + generate_calls(1000, 4, "test"):
        types = [v.type for v in c.violations]
        assert len(types) == len(set(types))  # no duplicate type per call
        for v in c.violations:
            assert 0 <= v.turn_index < len(c.turns)
            assert c.turns[v.turn_index].speaker == "agent"


def test_turns_strictly_alternate_agent_first_and_last():
    for c in generate_calls(500, 5):
        speakers = [t.speaker for t in c.turns]
        assert speakers[0] == "agent" and speakers[-1] == "agent"
        assert all(a != b for a, b in zip(speakers, speakers[1:]))


def test_disclosure_matches_label():
    for split in VALID_SPLITS:
        for c in generate_calls(500, 6, split):
            first = c.turns[0].text.lower()
            if VT.MISSING_DISCLOSURE in c.violation_types():
                assert "record" not in first
                assert (VT.MISSING_DISCLOSURE, 0) in [(v.type, v.turn_index) for v in c.violations]
            else:
                assert "record" in first


def test_unverified_info_is_turn_2_and_verification_comes_after():
    for c in generate_calls(800, 8):
        unv = [v for v in c.violations if v.type == VT.UNVERIFIED_ACCOUNT_INFO]
        asks = POOLS["train"]["verify_ask"]
        if unv:
            assert unv[0].turn_index == 2
            assert c.turns[4].text in asks  # verification only happens after the leak
        else:
            assert c.turns[2].text in asks  # clean order: verify first


def test_train_and_test_templates_are_disjoint_and_nonempty():
    for key in POOLS["train"]:
        tr, te = POOLS["train"][key], POOLS["test"][key]
        assert tr and te, key
        assert not any(x in te for x in tr), key


def test_rates_and_coverage():
    calls = generate_calls(4000, 9, "train", violation_rate=0.5)
    s = summarize(calls)
    assert 0.45 <= s["violating"] / s["calls"] <= 0.55
    assert set(s["per_type"]) == {t.value for t in VT}     # every violation type appears
    assert s["multi_violation"] > 0
    assert generate_calls(200, 1, violation_rate=0.0) and all(c.is_clean for c in generate_calls(200, 1, violation_rate=0.0))


def test_hard_negatives_appear_in_both_clean_and_violating_calls():
    calls = generate_calls(3000, 10)
    assert any(c.is_clean and c.hard_negatives for c in calls)
    assert any((not c.is_clean) and c.hard_negatives for c in calls)


def test_jsonl_round_trip(tmp_path):
    calls = generate_calls(100, 11, "test")
    write_jsonl(calls, tmp_path / "x.jsonl")
    assert read_jsonl(tmp_path / "x.jsonl") == calls


@pytest.mark.parametrize("kwargs", [{"n": -1}, {"n": 1, "split": "val"}, {"n": 1, "violation_rate": 1.5}])
def test_invalid_arguments_rejected(kwargs):
    with pytest.raises(ValueError):
        generate_calls(seed=1, **kwargs)
