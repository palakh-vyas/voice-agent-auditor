"""Block 7: lean benchmarks (latency percentiles, throughput, accuracy with confidence intervals).

Design rules (all deliberate, all defensible)
- Small by default (1,000 calls). Nothing here ever runs 100,000 calls unless the caller asks with --calls.
- Every stage is computed ONCE. Rules, invariants and ML findings are computed one time and the three modes
  (rules / ml / hybrid) are derived from them (see auditor.audit_all_modes).
- A global timeout (default 120 s) is checked between stages and inside every loop. A stage that runs out
  of time is reported as SKIPPED instead of hanging, and the report says the run is incomplete.
- Multiprocessing is opt-in (--processes N). It is skipped on a single CPU or when there are too few calls,
  because worker start-up would cost more than the work.
- Timings use time.perf_counter(). Data generation and classifier training are NOT part of the audit timings.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import tempfile
import time
from multiprocessing import TimeoutError as PoolTimeout  # NOT the builtin TimeoutError: a different class
from multiprocessing import get_context
from pathlib import Path

from .auditor import audit_all_modes, audit_call
from .classifier import TurnClassifier
from .evaluate import evaluate
from .generator import generate_calls
from .pipeline import AuditPipeline, AuditStore
from .schema import Call
from .stress import stress_calls

REQUIRED_CALLS_PER_DAY = 100_000
REQUIRED_CALLS_PER_SECOND = REQUIRED_CALLS_PER_DAY / 86_400  # about 1.16
DEFAULT_CALLS = 1_000
DEFAULT_TIMEOUT_S = 120.0
LATENCY_SAMPLE = 300          # per-call latency is measured on at most this many calls
HYBRID_LATENCY_SAMPLE = 100   # single-call ML prediction is slower, so sample fewer
PIPELINE_CHUNK = 250
MIN_CALLS_FOR_PROCESSES = 2_000


# ------------------------------------------------------------------------------------ helpers
class Deadline:
    """A wall-clock budget. expired() is cheap enough to call inside loops."""

    def __init__(self, seconds: float):
        self.seconds = seconds
        self._end = time.perf_counter() + seconds

    def expired(self) -> bool:
        return time.perf_counter() >= self._end

    def remaining(self) -> float:
        return max(0.0, self._end - time.perf_counter())


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolation percentile, q in [0, 100]. Raises on empty input (no silent zeros)."""
    if not values:
        raise ValueError("percentile of an empty list")
    if not 0 <= q <= 100:
        raise ValueError("q must be within [0, 100]")
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion. With n == 0 nothing is known: (0, 1), not (1, 1)."""
    if n <= 0:
        return (0.0, 1.0)
    if not 0 <= successes <= n:
        raise ValueError("successes must be within [0, n]")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _ram_gb() -> float | None:
    try:
        if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
            return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
        import ctypes  # pragma: no cover - Windows branch

        class _Mem(ctypes.Structure):  # pragma: no cover
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        m = _Mem()  # pragma: no cover
        m.dwLength = ctypes.sizeof(_Mem)  # pragma: no cover
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))  # type: ignore[attr-defined]  # pragma: no cover
        return round(m.ullTotalPhys / 1e9, 1)  # pragma: no cover
    except Exception:  # noqa: BLE001  # pragma: no cover - hardware info is best effort
        return None


def hardware_info() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count() or 1,
        "ram_gb": _ram_gb(),
    }


def _latency_stats(seconds: list[float]) -> dict:
    ms = [s * 1000 for s in seconds]
    return {"n": len(ms), "p50_ms": round(percentile(ms, 50), 3), "p95_ms": round(percentile(ms, 95), 3),
            "p99_ms": round(percentile(ms, 99), 3), "max_ms": round(max(ms), 3)}


def _rate(n: int, seconds: float) -> dict:
    return {"calls": n, "seconds": round(seconds, 4), "calls_per_s": round(n / seconds, 1) if seconds > 0 else None}


# ------------------------------------------------------------------------------------ stages
def _measure_latency(calls: list[Call], clf: TurnClassifier, deadline: Deadline, skipped: list[str]) -> dict:
    out: dict = {}
    sample = calls[:LATENCY_SAMPLE]
    times: list[float] = []
    for c in sample:
        if deadline.expired():
            break
        t0 = time.perf_counter()
        audit_call(c)
        times.append(time.perf_counter() - t0)
    if times:
        out["rules_per_call"] = _latency_stats(times)
    else:
        skipped.append("latency/rules: timeout")

    times = []
    for c in calls[:HYBRID_LATENCY_SAMPLE]:
        if deadline.expired():
            break
        t0 = time.perf_counter()
        audit_all_modes([c], clf)  # worst case: one call at a time through the ML model
        times.append(time.perf_counter() - t0)
    if times:
        out["hybrid_single_call"] = _latency_stats(times)
    else:
        skipped.append("latency/hybrid: timeout")
    return out


def _timed_chunks(fn, calls: list[Call], deadline: Deadline, chunk: int = PIPELINE_CHUNK) -> dict:
    """Run fn(chunk) over the calls in chunks; stop at the deadline and report only what was processed."""
    done, spent = 0, 0.0
    for i in range(0, len(calls), chunk):
        if deadline.expired():
            break
        part = calls[i:i + chunk]
        t0 = time.perf_counter()
        fn(part)
        spent += time.perf_counter() - t0
        done += len(part)
    if done == 0:
        return {"skipped": "timeout before any work"}
    res = _rate(done, spent)
    if done < len(calls):
        res["partial"] = True
    return res


def _audit_chunk_rules(calls: list[Call]) -> int:
    """Top-level (picklable) worker for the opt-in multiprocessing stage."""
    return sum(bool(audit_call(c)) for c in calls)


def _measure_processes(calls: list[Call], processes: int, deadline: Deadline, min_calls: int) -> dict:
    cpus = os.cpu_count() or 1
    if cpus < 2:
        return {"skipped": "only 1 CPU available"}
    if len(calls) < min_calls:
        return {"skipped": f"only {len(calls)} calls (< {min_calls}); worker start-up would dominate"}
    chunks = [calls[i::processes * 4] for i in range(processes * 4)]
    t0 = time.perf_counter()
    ctx = get_context("spawn")  # same start method as Windows, so results transfer to the reviewer's machine
    with ctx.Pool(processes) as pool:
        job = pool.map_async(_audit_chunk_rules, chunks)
        try:
            job.get(timeout=max(deadline.remaining(), 0.001))
        except PoolTimeout:
            return {"skipped": "timeout"}
    res = _rate(len(calls), time.perf_counter() - t0)
    res["processes"] = processes
    res["note"] = "rules mode, includes pool start-up"
    return res


def _accuracy(datasets: dict[str, list[Call]], clf: TurnClassifier, deadline: Deadline, skipped: list[str]) -> dict:
    acc: dict = {}
    for name, calls in datasets.items():
        if deadline.expired():
            skipped.append(f"accuracy/{name}: timeout")
            continue
        for mode, findings in audit_all_modes(calls, clf).items():
            acc[f"{name}/{mode}"] = evaluate(calls, findings)
    return acc


def _accuracy_summary(acc: dict) -> dict:
    out = {}
    for key, m in acc.items():
        t = m["turn_level"]
        lo, hi = wilson_ci(t["tp"], t["tp"] + t["fn"])
        out[key] = {"precision": t["precision"], "recall": t["recall"], "recall_ci95": [round(lo, 3), round(hi, 3)],
                    "positives": t["tp"] + t["fn"], "clean_false_alarm_rate": m["clean_false_alarm_rate"]}
    return out


# ------------------------------------------------------------------------------------ driver
def run_benchmark(clf: TurnClassifier, test: list[Call], stress: list[Call], *, timeout: float = DEFAULT_TIMEOUT_S,
                  processes: int = 0, min_calls_for_processes: int = MIN_CALLS_FOR_PROCESSES,
                  accuracy: dict | None = None) -> dict:
    """Run every stage once. `accuracy` may carry already-computed evaluate() results to avoid recomputation."""
    deadline = Deadline(timeout)
    skipped: list[str] = []
    started = time.perf_counter()

    latency = _measure_latency(test, clf, deadline, skipped)

    throughput: dict = {}
    throughput["rules_direct"] = _timed_chunks(lambda p: [audit_call(c) for c in p], test, deadline)
    throughput["hybrid_direct"] = _timed_chunks(lambda p: audit_all_modes(p, clf), test, deadline)

    with AuditStore() as store:
        pipe = AuditPipeline(store, clf, "hybrid", batch_size=PIPELINE_CHUNK)
        throughput["pipeline_hybrid_memory"] = _timed_chunks(pipe.submit, test, deadline)
    with tempfile.TemporaryDirectory() as d, AuditStore(Path(d) / "bench.db") as store:
        pipe = AuditPipeline(store, clf, "hybrid", batch_size=PIPELINE_CHUNK)
        throughput["pipeline_hybrid_file"] = _timed_chunks(pipe.submit, test, deadline)

    if processes > 1:
        throughput["rules_multiprocess"] = _measure_processes(test, processes, deadline, min_calls_for_processes)
    for k, v in throughput.items():
        if "skipped" in v:
            skipped.append(f"throughput/{k}: {v['skipped']}")

    if accuracy is None:
        accuracy = _accuracy({"test": test, "stress": stress}, clf, deadline, skipped)

    best = throughput.get("pipeline_hybrid_file", {})
    rate = best.get("calls_per_s")
    capacity = None
    if rate:
        capacity = {"basis": "pipeline_hybrid_file, 1 process", "calls_per_s": rate,
                    "calls_per_day": int(rate * 86_400), "required_calls_per_s": round(REQUIRED_CALLS_PER_SECOND, 2),
                    "headroom_x": round(rate / REQUIRED_CALLS_PER_SECOND, 1)}

    return {"environment": hardware_info(),
            "config": {"calls": len(test), "timeout_s": timeout, "latency_sample": min(len(test), LATENCY_SAMPLE)},
            "latency": latency, "throughput": throughput, "accuracy": _accuracy_summary(accuracy),
            "capacity": capacity, "skipped": skipped, "complete": not skipped,
            "total_seconds": round(time.perf_counter() - started, 2)}


def format_benchmark(r: dict) -> str:
    env, cfg = r["environment"], r["config"]
    ram = f"{env['ram_gb']} GB RAM" if env["ram_gb"] else "RAM unknown"
    lines = [f"Environment: Python {env['python']}, {env['cpu_count']} CPU(s), {ram}, {env['platform']}",
             f"Data: {cfg['calls']} synthetic test calls (generator, held-out templates); timeout {cfg['timeout_s']:.0f}s",
             "", "Latency per call (ms)", f"  {'path':<22}{'n':>5}{'p50':>9}{'p95':>9}{'p99':>9}{'max':>9}"]
    for name, s in r["latency"].items():
        lines.append(f"  {name:<22}{s['n']:>5}{s['p50_ms']:>9.3f}{s['p95_ms']:>9.3f}{s['p99_ms']:>9.3f}{s['max_ms']:>9.3f}")
    lines += ["", "Throughput", f"  {'stage':<26}{'calls':>7}{'seconds':>9}{'calls/s':>10}"]
    for name, s in r["throughput"].items():
        if "skipped" in s:
            lines.append(f"  {name:<26}SKIPPED: {s['skipped']}")
        else:
            tag = " (partial)" if s.get("partial") else ""
            lines.append(f"  {name:<26}{s['calls']:>7}{s['seconds']:>9.3f}{s['calls_per_s']:>10.1f}{tag}")
    cap = r["capacity"]
    if cap:
        lines.append(f"  Capacity ({cap['basis']}): {cap['calls_per_s']} calls/s = {cap['calls_per_day']:,} calls/day; "
                     f"need {cap['required_calls_per_s']}/s for 100,000/day -> {cap['headroom_x']}x headroom")
    lines += ["", "Accuracy (turn-level exact match; recall with 95% Wilson interval)",
              f"  {'dataset/mode':<16}{'prec':>7}{'recall':>8}{'95% CI':>16}{'pos':>6}{'clean-FA':>10}"]
    for key, a in r["accuracy"].items():
        ci = f"[{a['recall_ci95'][0]:.2f}, {a['recall_ci95'][1]:.2f}]"
        lines.append(f"  {key:<16}{a['precision']:>7.3f}{a['recall']:>8.3f}{ci:>16}{a['positives']:>6}"
                     f"{a['clean_false_alarm_rate']:>10.1%}")
    lines.append("")
    lines.append("Run complete." if r["complete"] else "RUN INCOMPLETE, skipped: " + "; ".join(r["skipped"]))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="Lean benchmark (default 1,000 calls, 120 s timeout).")
    ap.add_argument("--calls", type=int, default=DEFAULT_CALLS)
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--processes", type=int, default=0, help="opt-in multiprocessing stage (rules mode)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json", type=str, default="", help="also write the result to this JSON file")
    args = ap.parse_args(argv)
    if args.calls < 1 or args.train < 1:
        ap.error("--calls and --train must be >= 1")

    train = generate_calls(args.train, args.seed, "train")
    test = generate_calls(args.calls, args.seed, "test")
    clf = TurnClassifier().fit(train)
    result = run_benchmark(clf, test, stress_calls(), timeout=args.timeout, processes=args.processes)
    print(format_benchmark(result))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":  # pragma: no cover
    main(sys.argv[1:])
