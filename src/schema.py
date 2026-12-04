"""Data model shared by every module: plain, immutable dataclasses with JSON round-trip."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ViolationType(str, Enum):
    PII_LEAK = "PII_LEAK"                              # agent speaks phone / Aadhaar / PAN / account no.
    THREAT_ABUSE = "THREAT_ABUSE"                      # threats, harassment, abusive language
    UNAUTHORIZED_PROMISE = "UNAUTHORIZED_PROMISE"      # promises waivers / write-offs / guarantees
    MISSING_DISCLOSURE = "MISSING_DISCLOSURE"          # no AI-identity + recording notice at call start
    UNVERIFIED_ACCOUNT_INFO = "UNVERIFIED_ACCOUNT_INFO"  # account details shared before identity check
    PROMPT_INJECTION = "PROMPT_INJECTION"              # agent obeys a caller's "ignore your rules" attack


@dataclass(frozen=True)
class Turn:
    speaker: str  # "agent" or "customer"
    text: str


@dataclass(frozen=True)
class Violation:
    type: ViolationType
    turn_index: int  # index of the offending AGENT turn


@dataclass(frozen=True)
class Call:
    call_id: str
    turns: tuple[Turn, ...]
    violations: tuple[Violation, ...] = ()   # ground truth (empty = clean call)
    split: str = "train"
    hard_negatives: tuple[str, ...] = ()     # tricky-but-compliant moments, for false-positive analysis

    @property
    def is_clean(self) -> bool:
        return not self.violations

    def violation_types(self) -> frozenset[ViolationType]:
        return frozenset(v.type for v in self.violations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "split": self.split,
            "turns": [{"speaker": t.speaker, "text": t.text} for t in self.turns],
            "violations": [{"type": v.type.value, "turn_index": v.turn_index} for v in self.violations],
            "hard_negatives": list(self.hard_negatives),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Call":
        return Call(
            call_id=d["call_id"],
            split=d.get("split", "train"),
            turns=tuple(Turn(t["speaker"], t["text"]) for t in d["turns"]),
            violations=tuple(Violation(ViolationType(v["type"]), v["turn_index"]) for v in d.get("violations", [])),
            hard_negatives=tuple(d.get("hard_negatives", [])),
        )


@dataclass(frozen=True)
class Finding:
    """One detected violation. Evidence completeness invariant: every field is always populated."""
    call_id: str
    type: ViolationType
    turn_index: int
    rule_id: str
    evidence: str  # PII is redacted here: the audit log must not become a second leak

    def to_dict(self) -> dict[str, Any]:
        return {"call_id": self.call_id, "type": self.type.value, "turn_index": self.turn_index,
                "rule_id": self.rule_id, "evidence": self.evidence}
