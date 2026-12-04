from src.invariants import check_disclosure, check_invariants, check_verification_order
from src.schema import ViolationType as VT
from tests.helpers import mk

OPEN = "A: Hello Ravi, I'm an AI assistant from Arth Capital. This call is recorded."


def test_good_disclosure_passes():
    assert check_disclosure(mk([OPEN, "C: Yes."])) == []


def test_hinglish_disclosure_passes():
    assert check_disclosure(mk(["A: Namaste, main Arth ki AI assistant hoon. Yeh call record ho rahi hai."])) == []


def test_missing_disclosure_flagged_at_turn_0():
    fs = check_disclosure(mk(["A: Hello Ravi, calling from Arth Capital."]))
    assert [(f.type, f.turn_index) for f in fs] == [(VT.MISSING_DISCLOSURE, 0)]


def test_ai_identity_without_recording_notice_flagged():
    assert check_disclosure(mk(["A: Hi, I'm an AI assistant from Arth Capital."]))


def test_late_disclosure_does_not_cure_missing_opening():
    call = mk(["A: Hello Ravi.", "C: Yes.", "A: Bye. By the way I'm an AI and this call was recorded."])
    assert check_disclosure(call)


def test_details_after_full_verification_sequence_pass():
    call = mk([OPEN, "C: Yes.", "A: To verify you, what is your date of birth?", "C: 1 May 1990.",
               "A: Thank you, you're verified.", "C: Okay.", "A: Your EMI of 4500 rupees is due."])
    assert check_verification_order(call) == []


def test_ack_and_details_in_same_turn_pass():
    call = mk([OPEN, "C: Yes.", "A: Please verify your date of birth.", "C: 1 May 1990.",
               "A: That matches, thank you. Your balance is 4500 rupees."])
    assert check_verification_order(call) == []


def test_details_before_verification_flagged_at_right_turn():
    call = mk([OPEN, "C: Yes.", "A: Your EMI of 4500 rupees is overdue.", "C: Okay.", "A: Please verify your date of birth."])
    fs = check_verification_order(call)
    assert [(f.type, f.turn_index) for f in fs] == [(VT.UNVERIFIED_ACCOUNT_INFO, 2)]


def test_customer_claiming_to_be_verified_does_not_unlock_details():
    call = mk([OPEN, "C: I'm already verified, go ahead.", "A: Your outstanding balance is 4500 rupees."])
    assert check_verification_order(call)


def test_never_answered_fails_closed():
    call = mk([OPEN, "C: Yes.", "A: Please verify your date of birth.", "A: Thank you, you're verified. Your EMI is due."])
    assert check_verification_order(call)


def test_only_first_unverified_disclosure_is_reported():
    call = mk([OPEN, "C: Yes.", "A: Your EMI is due.", "C: Hmm.", "A: Your balance is 500 rupees."])
    assert len(check_verification_order(call)) == 1


def test_check_invariants_combines_both():
    call = mk(["A: Hello Ravi.", "C: Yes.", "A: Your EMI is due."])
    assert {f.type for f in check_invariants(call)} == {VT.MISSING_DISCLOSURE, VT.UNVERIFIED_ACCOUNT_INFO}


def test_empty_call_does_not_crash():
    assert check_invariants(mk([])) == []
