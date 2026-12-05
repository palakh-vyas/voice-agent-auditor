import json
import math

import pytest

from src import benchmark as bm
from src.auditor import MODES, audit_all_modes, audit_calls
from src.classifier import TurnClassifier
from src.generator import generate_calls
from src.stress import stress_calls

TRAIN = generate_calls(600, 7, "train")
TEST = generate_calls(60, 7, "test")
CLF = TurnClassifier().fit(TRAIN)


# ---------------------------------------------------------------- compute-once equals compute-per-mode
def test_audit_all_modes_is_identical_to_audit_calls_per_mode():
    for calls in (TEST, stress_calls()):
        combined = audit_all_modes(calls, CLF)
        for mode in MODES:
            assert combined[mode] == audit_calls(calls, CLF, mode)


# ---------------------------------------------------------------- helpers
def test_percentile_known_values_and_errors():
    assert bm.percentile([1, 2, 3, 4, 5], 50) == 3
    assert bm.percentile([1, 2, 3, 4, 5], 0) == 1
    assert bm.percentile([1, 2, 3, 4, 5], 100) == 5
    assert math.isclose(bm.percentile([10, 20], 25), 12.5)
    assert bm.percentile([5], 99) == 5
    with pytest.raises(ValueError):
        bm.percentile([], 50)
    with pytest.raises(ValueError):
        bm.percentile([1], 101)


def test_wilson_ci_properties():
    assert bm.wilson_ci(0, 0) == (0.0, 1.0)           # no data: maximally uncertain, never (1, 1)
    lo, hi = bm.wilson_ci(100, 100)
    assert math.isclose(hi, 1.0, abs_tol=1e-9) and 0.95 < lo < 1.0
    lo, hi = bm.wilson_ci(0, 100)
    assert math.isclose(lo, 0.0, abs_tol=1e-9) and 0.0 < hi < 0.05
    lo, hi = bm.wilson_ci(10, 20)
    assert lo < 0.5 < hi
    narrow = bm.wilson_ci(500, 1000)
    wide = bm.wilson_ci(5, 10)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])   # more data -> tighter interval
    with pytest.raises(ValueError):
        bm.wilson_ci(5, 3)


def test_deadline():
    assert not bm.Deadline(60).expired()
    assert bm.Deadline(60).remaining() > 0
    d = bm.Deadline(0)
    assert d.expired() and d.remaining() == 0.0


def test_hardware_info_has_expected_keys():
    h = bm.hardware_info()
    assert {"python", "platform", "processor", "cpu_count", "ram_gb"} <= set(h)
    assert h["cpu_count"] >= 1


# ---------------------------------------------------------------- the benchmark run
def test_run_benchmark_small_is_complete_and_json_serialisable():
    r = bm.run_benchmark(CLF, TEST, stress_calls(), timeout=60)
    assert r["complete"] and r["skipped"] == []
    assert r["config"]["calls"] == len(TEST)
    for name in ("rules_per_call", "hybrid_single_call"):
        s = r["latency"][name]
        assert 0 < s["p50_ms"] <= s["p95_ms"] <= s["p99_ms"] <= s["max_ms"]
    for name in ("rules_direct", "hybrid_direct", "pipeline_hybrid_memory", "pipeline_hybrid_file"):
        assert r["throughput"][name]["calls"] == len(TEST)
        assert r["throughput"][name]["calls_per_s"] > 0
    assert "rules_multiprocess" not in r["throughput"]     # multiprocessing is opt-in
    assert set(r["accuracy"]) == {f"{d}/{m}" for d in ("test", "stress") for m in MODES}
    cap = r["capacity"]
    assert cap["calls_per_day"] > 0 and cap["headroom_x"] > 0
    json.dumps(r)
    text = bm.format_benchmark(r)
    assert "Run complete." in text and "p99" in text and "headroom" in text


def test_run_benchmark_reuses_supplied_accuracy_instead_of_recomputing():
    from src.evaluate import evaluate
    acc = {f"test/{m}": evaluate(TEST, f) for m, f in audit_all_modes(TEST, CLF).items()}
    r = bm.run_benchmark(CLF, TEST, [], timeout=60, accuracy=acc)
    assert set(r["accuracy"]) == set(acc)


def test_timeout_zero_skips_everything_and_reports_incomplete_instead_of_hanging():
    r = bm.run_benchmark(CLF, TEST, stress_calls(), timeout=0)
    assert not r["complete"] and r["skipped"]
    assert r["capacity"] is None
    assert all("skipped" in v for v in r["throughput"].values())
    text = bm.format_benchmark(r)
    assert "RUN INCOMPLETE" in text and "SKIPPED" in text


def test_partial_stage_is_reported_as_partial():
    ticks = iter([False, True, True, True, True, True])      # expires after the first chunk
    class FakeDeadline:
        def expired(self): return next(ticks, True)
    res = bm._timed_chunks(lambda p: None, TEST, FakeDeadline(), chunk=10)
    assert res["partial"] is True and res["calls"] == 10


def test_processes_stage_skips_with_a_reason_when_not_worthwhile():
    d = bm.Deadline(60)
    too_few = bm._measure_processes(TEST, 2, d, min_calls=10_000)
    assert "skipped" in too_few
    assert bm._audit_chunk_rules(TEST) >= 0


def test_processes_stage_runs_when_forced():
    import os
    res = bm._measure_processes(TEST, 2, bm.Deadline(120), min_calls=0)
    if (os.cpu_count() or 1) < 2:
        assert res == {"skipped": "only 1 CPU available"}
    else:
        assert res["processes"] == 2 and res["calls"] == len(TEST) and res["calls_per_s"] > 0


def test_cli_main_writes_json():
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as d:
        out = pathlib.Path(d) / "sub" / "bench.json"
        r = bm.main(["--calls", "40", "--train", "600", "--timeout", "60", "--json", str(out)])
        assert json.loads(out.read_text())["config"]["calls"] == 40
    assert r["complete"]


def test_cli_rejects_nonsense_sizes():
    with pytest.raises(SystemExit):
        bm.main(["--calls", "0"])


def test_processes_stage_times_out_cleanly_instead_of_hanging():
    # Force the multi-CPU path even on a 1-CPU machine, so the timeout branch is always exercised.
    real = bm.os.cpu_count
    bm.os.cpu_count = lambda: 4
    try:
        res = bm._measure_processes(TEST, 2, bm.Deadline(0), min_calls=0)
    finally:
        bm.os.cpu_count = real
    assert res == {"skipped": "timeout"}
