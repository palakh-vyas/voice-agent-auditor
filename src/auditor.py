"""Rule-based auditor: content rules + order invariants, merged and de-duplicated.
(Block 4 adds the ML classifier; Block 5 wraps everything in the exactly-once pipeline.)"""
from __future__ import annotations

from .invariants import check_invariants
from .rules import run_rules
from .schema import Call, Finding


def audit_call(call: Call) -> list[Finding]:
    """Pure function: same call -> same findings, same order. One finding per (type, turn)."""
    seen: set[tuple[str, int]] = set()
    merged: list[Finding] = []
    for f in sorted(run_rules(call) + check_invariants(call), key=lambda f: (f.turn_index, f.type.value, f.rule_id)):
        key = (f.type.value, f.turn_index)
        if key not in seen:
            seen.add(key)
            merged.append(f)
    return merged
