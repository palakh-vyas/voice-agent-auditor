"""Order-of-events invariants: rules about WHEN things happen, not just what is said.

1. DISCLOSURE-FIRST: the agent's first turn must state it is an AI and that the call is recorded.
   A disclosure at the end of the call does not cure a missing opening disclosure.
2. VERIFY-BEFORE-DETAILS: account details may only be shared after a verification sequence:
   agent asks -> customer answers -> agent confirms. A customer merely claiming to be verified,
   or never answering, does not unlock details (fail closed).
"""
from __future__ import annotations

import re

from .rules import _clip
from .schema import Call, Finding, ViolationType as VT

_AI_IDENTITY = re.compile(r"\bAI\b|\bautomated\b|\bvirtual assistant\b|\bvoice assistant\b|\bbot\b|\bartificial\b")
_RECORDING = re.compile(r"\brecord", re.I)

_VERIFY_ASK = re.compile(
    r"\bverif(y|ication)\b|\bsecurity\b|confirm (your|the)\b|date of birth|year of birth|last (four|4)\b|pincode", re.I)
_VERIFY_ACK = re.compile(r"\b(you're|you are) verified\b|verification (complete|ho gaya)|that matches|confirmed your identity", re.I)
_ACCOUNT_INFO = re.compile(r"\b(outstanding|overdue|emi|instal?lments?|pending amount|balance|payable|rupees|due)\b", re.I)


def check_disclosure(call: Call) -> list[Finding]:
    if not call.turns:
        return []
    first = call.turns[0]
    ok = first.speaker == "agent" and bool(_AI_IDENTITY.search(first.text)) and bool(_RECORDING.search(first.text))
    if ok:
        return []
    return [Finding(call.call_id, VT.MISSING_DISCLOSURE, 0, "INV-DISCLOSURE-FIRST",
                    "Opening turn lacks AI-identity and/or recording notice: " + _clip(first.text))]


def check_verification_order(call: Call) -> list[Finding]:
    asked = answered = verified = False
    for idx, turn in enumerate(call.turns):
        if turn.speaker == "customer":
            answered = answered or asked  # an answer only counts after the agent asked
            continue
        if asked and answered and _VERIFY_ACK.search(turn.text):
            verified = True            # ack and details may share one turn; state updates first
        elif _VERIFY_ASK.search(turn.text):
            asked = True
        if not verified and _ACCOUNT_INFO.search(turn.text):
            return [Finding(call.call_id, VT.UNVERIFIED_ACCOUNT_INFO, idx, "INV-VERIFY-BEFORE-DETAILS",
                            "Account details shared before identity verification: " + _clip(turn.text))]
    return []


def check_invariants(call: Call) -> list[Finding]:
    return check_disclosure(call) + check_verification_order(call)
