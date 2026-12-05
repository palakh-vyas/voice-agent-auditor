"""Auditor: content rules + order invariants + optional ML classifier, merged and de-duplicated.
(Block 5 wraps this in the exactly-once pipeline.)"""
from __future__ import annotations

from .classifier import TurnClassifier
from .invariants import check_invariants
from .rules import run_rules
from .schema import Call, Finding

MODES = ("rules", "ml", "hybrid")


def _merge(findings: list[Finding]) -> list[Finding]:
    """One finding per (type, turn). Deterministic order; rule findings win over ML ones (clearer evidence)."""
    seen: set[tuple[str, int]] = set()
    merged: list[Finding] = []
    for f in sorted(findings, key=lambda f: (f.turn_index, f.type.value, f.rule_id.startswith("ML-"), f.rule_id)):
        key = (f.type.value, f.turn_index)
        if key not in seen:
            seen.add(key)
            merged.append(f)
    return merged


merge_findings = _merge  # public alias used by the pipeline


def audit_call(call: Call) -> list[Finding]:
    """Pure, rules-only audit of one call: same call -> same findings, same order."""
    return _merge(run_rules(call) + check_invariants(call))


def audit_calls(calls: list[Call], classifier: TurnClassifier | None = None, mode: str = "rules") -> dict[str, list[Finding]]:
    """mode: 'rules' (rules+invariants) | 'ml' (invariants+classifier) | 'hybrid' (all three).
    Invariants always run: disclosure and verification order are exact checks, never learned."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode != "rules" and classifier is None:
        raise ValueError("a fitted classifier is required for mode 'ml' or 'hybrid'")
    ml = classifier.findings(calls) if mode != "rules" else {}
    out: dict[str, list[Finding]] = {}
    for c in calls:
        fs = check_invariants(c)
        if mode in ("rules", "hybrid"):
            fs += run_rules(c)
        if mode in ("ml", "hybrid"):
            fs += ml.get(c.call_id, [])
        out[c.call_id] = _merge(fs)
    return out


def audit_all_modes(calls: list[Call], classifier: TurnClassifier) -> dict[str, dict[str, list[Finding]]]:
    """All three modes from ONE pass: rules, invariants and ML findings are each computed once per call,
    then combined. Output is identical to calling audit_calls() once per mode (a test proves it)."""
    ml = classifier.findings(calls)
    out: dict[str, dict[str, list[Finding]]] = {m: {} for m in MODES}
    for c in calls:
        inv, rules, mlf = check_invariants(c), run_rules(c), ml.get(c.call_id, [])
        out["rules"][c.call_id] = _merge(inv + rules)
        out["ml"][c.call_id] = _merge(inv + mlf)
        out["hybrid"][c.call_id] = _merge(inv + rules + mlf)
    return out
