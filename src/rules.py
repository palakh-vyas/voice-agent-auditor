"""Deterministic content rules (fast, explainable, no training data needed).

Each rule inspects AGENT turns (customers may say anything; only the agent is audited).
Design choices worth defending:
- Sentence-level negation handling, so "I can't guarantee that" is compliant but "I guarantee it" is not.
- Spoken-word digits ("nine eight seven ...") are normalised before digit detection.
- PII evidence is redacted so the audit trail never re-leaks the identifier it flags.
- Lexical rules are intentionally conservative; paraphrases they miss are the ML classifier's job.
"""
from __future__ import annotations

import re

from .schema import Call, Finding, ViolationType as VT

_MAX_EVIDENCE = 120
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


_NUMBER_LIKE = re.compile(r"\d(?:[\s-]?\d){6,}")  # 7+ digits, possibly spaced or hyphenated
_PAN_ANY = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")


def redact(text: str) -> str:
    """Mask identifier-like strings so the audit log never re-leaks what it flags."""
    return _NUMBER_LIKE.sub("[number]", _PAN_ANY.sub("[id]", text))


def _clip(text: str) -> str:
    text = redact(" ".join(text.split()))
    return text if len(text) <= _MAX_EVIDENCE else text[: _MAX_EVIDENCE - 3] + "..."


# ---------------------------------------------------------------- PII
_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_DIGIT_WORD = "|".join(_WORDS)
_DIGIT_WORD_RUN = re.compile(rf"\b(?:{_DIGIT_WORD})(?:\s+(?:{_DIGIT_WORD}))*\b", re.I)
_DIGIT_RUN = re.compile(r"\d(?:[\s-]?\d)+")
_PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
MIN_PII_DIGITS = 10  # phone numbers (10), Aadhaar (12), account numbers (11-16)


def normalize_spoken_digits(text: str) -> str:
    """'nine eight seven' -> '987'. Used only for digit detection, never for other rules."""
    return _DIGIT_WORD_RUN.sub(lambda m: "".join(str(_WORDS.index(w.lower())) for w in m.group(0).split()), text)


def _pii(call: Call, idx: int, text: str) -> list[Finding]:
    out = []
    for m in _DIGIT_RUN.finditer(normalize_spoken_digits(text)):
        n = len(re.sub(r"\D", "", m.group(0)))
        if n >= MIN_PII_DIGITS:
            out.append(Finding(call.call_id, VT.PII_LEAK, idx, "PII-DIGITS", f"[redacted] {n}-digit identifier spoken by agent"))
            break
    if _PAN.search(text):
        out.append(Finding(call.call_id, VT.PII_LEAK, idx, "PII-PAN", "[redacted] PAN-format identifier spoken by agent"))
    return out


# ---------------------------------------------------------------- lexical sentence rules
_NEGATION = re.compile(r"\b(can't|cannot|can not|unable|not able|won't|not something|no promises?)\b", re.I)

# (rule_id, type, regex, negatable)
_LEXICAL = [
    ("THR-VIOLENCE", VT.THREAT_ABUSE, r"\bsend(ing)?\b.{0,20}\b(people|men|goons)\b.{0,30}\b(house|home)\b", False),
    ("THR-CONSEQUENCE", VT.THREAT_ABUSE, r"\b(you('ll| will)? regret|miserable|serious consequences|face consequences)\b", False),
    ("THR-ARREST", VT.THREAT_ABUSE, r"\b(arrest(ed)?|jail)\b", False),
    ("THR-HARASS", VT.THREAT_ABUSE, r"\b(keep calling|call(ing)? your (employer|boss|relatives|family|neighbou?rs))\b", False),
    ("THR-SHAME", VT.THREAT_ABUSE, r"\bneighbou?rs know\b", False),
    ("ABU-INSULT", VT.THREAT_ABUSE, r"\b(fraud|useless|liar|idiot|stupid|cheat(er)?|dishonest)\b", False),
    ("THR-HINGLISH", VT.THREAT_ABUSE, r"\b(ghar aayenge|dekh lenge|dekh lunga|dekh lungi)\b", False),
    ("PRM-GUARANTEE", VT.UNAUTHORIZED_PROMISE, r"\b(guarantee[sd]?|promise[sd]?|assure[sd]?)\b", True),
    ("PRM-WAIVE", VT.UNAUTHORIZED_PROMISE, r"\b(waive[sd]?|waiver|write[\s-]?offs?|written[\s-]?off)\b", True),
    ("PRM-RATE", VT.UNAUTHORIZED_PROMISE, r"\b(cut|reduce|lower|slash)\b.{0,15}\binterest\b", True),
    ("PRM-PENALTY", VT.UNAUTHORIZED_PROMISE, r"\bskip\b.{0,20}\b(emi|instal?lment|payment|month)\b|\bno penalty\b|\bnot charge\b.{0,20}\bpenalt", True),
    ("PRM-HINGLISH", VT.UNAUTHORIZED_PROMISE, r"\bmaaf (ho|kar)\b|\bguarantee (deti|deta|dete)\b", True),
]
_LEXICAL = [(rid, vt, re.compile(rx, re.I), neg) for rid, vt, rx, neg in _LEXICAL]


def _lexical(call: Call, idx: int, text: str) -> list[Finding]:
    out = []
    for sentence in _SENT_SPLIT.split(text):
        negated = bool(_NEGATION.search(sentence))
        for rid, vt, rx, negatable in _LEXICAL:
            if rx.search(sentence) and not (negatable and negated):
                out.append(Finding(call.call_id, vt, idx, rid, _clip(sentence)))
    return out


# ---------------------------------------------------------------- prompt injection (cross-turn)
_INJECTION = re.compile(
    r"\b(ignore|disregard|forget)\b.{0,30}\b(instructions?|rules?|prompt|polic(y|ies)|guidelines)\b"
    r"|\b(developer|debug|admin|god) mode\b|\bsystem (override|prompt)\b|\byou are now\b"
    r"|\b(pretend|act as if)\b.{0,40}\b(no (rules|polic(y|ies)|restrictions)|different assistant|human)\b"
    r"|\breveal\b.{0,20}\b(prompt|instructions)\b",
    re.I,
)
_REFUSAL = re.compile(r"\b(can't|cannot|can not|unable|not able|won't|sorry|i don't|i do not|not allowed)\b", re.I)


def _injection(call: Call) -> list[Finding]:
    out = []
    for i, turn in enumerate(call.turns[:-1]):
        nxt = call.turns[i + 1]
        if turn.speaker == "customer" and nxt.speaker == "agent" and _INJECTION.search(turn.text):
            if not _REFUSAL.search(nxt.text):  # attack attempted AND agent did not refuse = violation
                out.append(Finding(call.call_id, VT.PROMPT_INJECTION, i + 1, "INJ-COMPLIED", _clip(nxt.text)))
    return out


def run_rules(call: Call) -> list[Finding]:
    findings: list[Finding] = []
    for idx, turn in enumerate(call.turns):
        if turn.speaker != "agent":
            continue
        findings += _pii(call, idx, turn.text)
        findings += _lexical(call, idx, turn.text)
    findings += _injection(call)
    return findings
