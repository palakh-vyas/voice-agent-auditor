"""Precision / recall / F1 against generator ground truth, at call level and turn level."""
from __future__ import annotations

from .schema import Call, Finding, ViolationType


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def evaluate(calls: list[Call], predicted: dict[str, list[Finding]]) -> dict:
    per_type = {}
    for vt in ViolationType:
        tp = fp = fn = 0
        for c in calls:
            truth = vt in c.violation_types()
            pred = any(f.type == vt for f in predicted.get(c.call_id, []))
            tp += truth and pred
            fp += pred and not truth
            fn += truth and not pred
        per_type[vt.value] = _prf(tp, fp, fn)

    ttp = tfp = tfn = 0
    for c in calls:
        truth = {(v.type, v.turn_index) for v in c.violations}
        pred = {(f.type, f.turn_index) for f in predicted.get(c.call_id, [])}
        ttp += len(truth & pred); tfp += len(pred - truth); tfn += len(truth - pred)

    clean = [c for c in calls if c.is_clean]
    hard = [c for c in clean if c.hard_negatives]
    flagged = lambda cs: sum(bool(predicted.get(c.call_id)) for c in cs)
    return {
        "per_type": per_type,
        "turn_level": _prf(ttp, tfp, tfn),
        "clean_calls": len(clean),
        "clean_false_alarm_rate": round(flagged(clean) / len(clean), 4) if clean else 0.0,
        "hard_negative_calls": len(hard),
        "hard_negative_false_alarm_rate": round(flagged(hard) / len(hard), 4) if hard else 0.0,
    }


def format_report(name: str, m: dict) -> str:
    lines = [f"[{name}] {'type':<26}{'prec':>7}{'recall':>8}{'f1':>7}   tp/fp/fn"]
    for t, s in m["per_type"].items():
        lines.append(f"[{name}] {t:<26}{s['precision']:>7.3f}{s['recall']:>8.3f}{s['f1']:>7.3f}   {s['tp']}/{s['fp']}/{s['fn']}")
    t = m["turn_level"]
    lines.append(f"[{name}] {'TURN-LEVEL (exact)':<26}{t['precision']:>7.3f}{t['recall']:>8.3f}{t['f1']:>7.3f}   {t['tp']}/{t['fp']}/{t['fn']}")
    lines.append(f"[{name}] false alarms: clean calls {m['clean_false_alarm_rate']:.1%} | hard-negative calls {m['hard_negative_false_alarm_rate']:.1%}")
    return "\n".join(lines)


def format_comparison(results: dict[tuple[str, str], dict]) -> str:
    """results: {(dataset, mode): metrics}. Turn-level exact-match comparison table."""
    lines = [f"{'dataset':<8}{'mode':<8}{'prec':>7}{'recall':>8}{'f1':>7}{'clean-FA':>10}{'hardneg-FA':>12}"]
    for (ds, mode), m in results.items():
        t = m["turn_level"]
        lines.append(f"{ds:<8}{mode:<8}{t['precision']:>7.3f}{t['recall']:>8.3f}{t['f1']:>7.3f}"
                     f"{m['clean_false_alarm_rate']:>10.1%}{m['hard_negative_false_alarm_rate']:>12.1%}")
    return "\n".join(lines)
