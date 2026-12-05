"""Exactly-once audit pipeline.

Guarantee (what we claim, precisely): for every valid call_id there is EXACTLY ONE immutable audit
record, no matter how many times, in what order, from how many threads/processes, or across how many
restarts the call is submitted. Mechanism: at-least-once processing + an idempotent write keyed by call_id
(SQLite PRIMARY KEY + INSERT OR IGNORE inside one transaction that also appends the ingest log).
Because the audit is a pure deterministic function, a duplicate computation produces the identical record,
so losing a race is harmless.

Policies worth defending
- Duplicate (same id, same content hash): no new record; logged DUPLICATE.
- Conflict (same id, DIFFERENT content): first write wins, the record is never overwritten; logged CONFLICT
  for human review (silently replacing evidence would let a bad actor rewrite history).
- Fail closed: a crashing checker, oversized/empty/malformed transcript -> status REVIEW_REQUIRED, never a
  silent "clean" and never a lost call. Poison calls are isolated so one bad call cannot sink its batch.
- Invalid ids are REJECTED (logged), not guessed at.
- The pipeline never reads ground-truth labels; error strings carry exception TYPE only (messages can hold PII).
- Infrastructure failure (e.g. disk full) raises loudly and rolls back; re-submitting is always safe.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

from .auditor import MODES, merge_findings
from .classifier import TurnClassifier
from .invariants import check_invariants
from .rules import run_rules
from .schema import Call, Finding, Turn, ViolationType

AUDIT_VERSION = "p4-1"
STATUSES = ("CLEAN", "VIOLATIONS", "REVIEW_REQUIRED")
OUTCOMES = ("NEW", "DUPLICATE", "CONFLICT", "REJECTED")
MAX_TURN_CHARS = 20_000
MAX_TURNS = 2_000
MAX_ID_LEN = 200


# ------------------------------------------------------------------------------------ records
@dataclass(frozen=True)
class AuditRecord:
    call_id: str
    content_hash: str
    status: str
    findings: tuple[Finding, ...]
    errors: tuple[str, ...]
    audit_version: str = AUDIT_VERSION

    @property
    def flagged(self) -> bool:
        return self.status != "CLEAN"


def valid_call_id(cid: object) -> bool:
    if not (isinstance(cid, str) and cid.strip() and len(cid) <= MAX_ID_LEN):
        return False
    try:
        cid.encode("utf-8")  # an id that cannot be stored (e.g. lone surrogate) would abort a whole batch commit
    except UnicodeEncodeError:
        return False
    return True


def content_hash(call: Call) -> str:
    """Hash of the transcript content only (speaker + text). Labels, split, etc. never influence it."""
    payload = json.dumps([[t.speaker, t.text] for t in call.turns], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8", "surrogatepass")).hexdigest()


def _finding_from_dict(d: dict) -> Finding:
    return Finding(d["call_id"], ViolationType(d["type"]), d["turn_index"], d["rule_id"], d["evidence"])


# ------------------------------------------------------------------------------------ store
_SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    call_id TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    findings_json TEXT NOT NULL,
    errors_json TEXT NOT NULL,
    audit_version TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ingest_log (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    call_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    outcome TEXT NOT NULL
);
"""


class AuditStore:
    """SQLite-backed (stdlib, no extra dependency). One lock per connection; BEGIN IMMEDIATE makes
    concurrent PROCESSES serialise their commits too."""

    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, timeout=60, isolation_level=None)
        if self.path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> "AuditStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- reads
    def existing_hashes(self, ids: list[str]) -> dict[str, str]:
        out: dict[str, str] = {}
        with self._lock:
            for i in range(0, len(ids), 500):
                chunk = ids[i:i + 500]
                q = f"SELECT call_id, content_hash FROM records WHERE call_id IN ({','.join('?' * len(chunk))})"
                out.update(self._db.execute(q, chunk).fetchall())
        return out

    @staticmethod
    def _row_to_record(row) -> AuditRecord:
        cid, h, status, fj, ej, ver = row
        return AuditRecord(cid, h, status, tuple(_finding_from_dict(d) for d in json.loads(fj)),
                           tuple(json.loads(ej)), ver)

    def get(self, call_id: str) -> AuditRecord | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM records WHERE call_id=?", (call_id,)).fetchone()
        return self._row_to_record(row) if row else None

    def all_records(self) -> list[AuditRecord]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM records ORDER BY call_id").fetchall()
        return [self._row_to_record(r) for r in rows]

    def outcome_counts(self) -> dict[str, int]:
        with self._lock:
            return dict(self._db.execute("SELECT outcome, COUNT(*) FROM ingest_log GROUP BY outcome").fetchall())

    def count(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM records").fetchone()[0]

    # -- the single write path
    def commit(self, submissions: list[tuple[str, str, bool]], records: dict[str, AuditRecord]) -> list[str]:
        """Atomically record every submission's outcome (and the first-seen audit record per call_id).
        submissions: (call_id, content_hash, rejected). Returns one outcome per submission, in order."""
        outcomes: list[str] = []
        with self._lock:
            db = self._db
            db.execute("BEGIN IMMEDIATE")
            try:
                for cid, h, rejected in submissions:
                    if rejected:
                        outcome = "REJECTED"
                    else:
                        rec = records.get(cid)
                        inserted = False
                        if rec is not None and rec.content_hash == h:
                            cur = db.execute(
                                "INSERT OR IGNORE INTO records VALUES (?,?,?,?,?,?)",
                                (rec.call_id, rec.content_hash, rec.status,
                                 json.dumps([f.to_dict() for f in rec.findings], ensure_ascii=False),
                                 json.dumps(list(rec.errors)), rec.audit_version))
                            inserted = cur.rowcount == 1
                        if inserted:
                            outcome = "NEW"
                        else:
                            row = db.execute("SELECT content_hash FROM records WHERE call_id=?", (cid,)).fetchone()
                            outcome = "DUPLICATE" if row and row[0] == h else "CONFLICT"
                    db.execute("INSERT INTO ingest_log(call_id, content_hash, outcome) VALUES (?,?,?)", (cid, h, outcome))
                    outcomes.append(outcome)
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return outcomes


# ------------------------------------------------------------------------------------ auditing
def _sanitize(call: Call) -> tuple[Call, list[str]]:
    """Bound the work per call (ReDoS / memory), strip ground-truth labels, report what was off.
    Anything that had to be cut or repaired is an error -> fail closed (REVIEW_REQUIRED)."""
    errors: list[str] = []
    turns = list(call.turns)
    if not turns:
        errors.append("EMPTY_TRANSCRIPT")
    if len(turns) > MAX_TURNS:
        turns = turns[:MAX_TURNS]
        errors.append("TOO_MANY_TURNS")
    fixed = []
    for i, t in enumerate(turns):
        text = t.text
        if t.speaker not in ("agent", "customer"):
            errors.append(f"BAD_SPEAKER:{i}")
        if not isinstance(text, str):
            errors.append(f"BAD_TEXT:{i}")
            text = ""
        if len(text) > MAX_TURN_CHARS:
            text = text[:MAX_TURN_CHARS]
            errors.append(f"OVERSIZE_TURN:{i}")
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:  # lone surrogates would crash storage of the evidence: repair and flag
            text = text.encode("utf-8", "replace").decode("utf-8")
            errors.append(f"BAD_ENCODING:{i}")
        fixed.append(Turn(t.speaker, text))
    return replace(call, turns=tuple(fixed), violations=(), hard_negatives=()), errors


def _audit_batch(calls: list[Call], hashes: dict[str, str], classifier, mode: str) -> dict[str, AuditRecord]:
    use_rules = mode in ("rules", "hybrid")
    use_ml = mode in ("ml", "hybrid")
    clean_calls: list[Call] = []
    errors: dict[str, list[str]] = {}
    findings: dict[str, list[Finding]] = {}
    for c in calls:
        s, errs = _sanitize(c)
        clean_calls.append(s)
        errors[c.call_id] = errs
        findings[c.call_id] = []

    for s in clean_calls:
        checks = [("INVARIANTS", check_invariants)] + ([("RULES", run_rules)] if use_rules else [])
        for name, fn in checks:
            try:
                findings[s.call_id] += fn(s)
            except Exception as e:  # noqa: BLE001 - fail closed, record the TYPE only (messages may hold PII)
                errors[s.call_id].append(f"{name}_FAILED:{type(e).__name__}")

    if use_ml:
        try:
            ml = classifier.findings(clean_calls)
        except Exception:  # noqa: BLE001 - isolate the poison call: retry one by one
            ml = {}
            for s in clean_calls:
                try:
                    ml.update(classifier.findings([s]))
                except Exception as e:  # noqa: BLE001
                    errors[s.call_id].append(f"ML_FAILED:{type(e).__name__}")
        for cid, fs in ml.items():
            findings[cid] += fs

    out: dict[str, AuditRecord] = {}
    for c in calls:
        fs = tuple(merge_findings(findings[c.call_id]))
        errs = tuple(sorted(set(errors[c.call_id])))
        status = "REVIEW_REQUIRED" if errs else ("VIOLATIONS" if fs else "CLEAN")
        out[c.call_id] = AuditRecord(c.call_id, hashes[c.call_id], status, fs, errs)
    return out


# ------------------------------------------------------------------------------------ pipeline
@dataclass(frozen=True)
class RunStats:
    submitted: int
    outcomes: dict[str, int]
    seconds: float


class AuditPipeline:
    def __init__(self, store: AuditStore, classifier: TurnClassifier | None = None, mode: str = "rules",
                 batch_size: int = 500, workers: int = 1):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode != "rules" and classifier is None:
            raise ValueError("a classifier is required for mode 'ml' or 'hybrid'")
        if batch_size < 1 or workers < 1:
            raise ValueError("batch_size and workers must be >= 1")
        self.store, self.classifier, self.mode = store, classifier, mode
        self.batch_size, self.workers = batch_size, workers

    def _process_batch(self, calls: list[Call]) -> Counter:
        submissions: list[tuple[str, str, bool]] = []
        accepted: list[tuple[Call, str]] = []
        for c in calls:
            cid = getattr(c, "call_id", None)
            if not valid_call_id(cid):
                submissions.append((ascii(cid)[:MAX_ID_LEN], "", True))  # ascii(): escapes anything unstorable
                continue
            try:
                h = content_hash(c)
            except Exception:  # noqa: BLE001 - unhashable content cannot be deduplicated: reject, don't guess
                submissions.append((cid, "", True))
                continue
            accepted.append((c, h))
            submissions.append((cid, h, False))

        known = self.store.existing_hashes(sorted({c.call_id for c, _ in accepted}))
        to_compute: dict[str, Call] = {}
        hashes: dict[str, str] = {}
        for c, h in accepted:
            if c.call_id not in known and c.call_id not in to_compute:
                to_compute[c.call_id] = c
                hashes[c.call_id] = h
        records = _audit_batch(list(to_compute.values()), hashes, self.classifier, self.mode) if to_compute else {}
        return Counter(self.store.commit(submissions, records))

    def submit(self, calls: Iterable[Call]) -> RunStats:
        calls = list(calls)
        t0 = time.perf_counter()
        batches = [calls[i:i + self.batch_size] for i in range(0, len(calls), self.batch_size)]
        total: Counter = Counter()
        if self.workers == 1:
            for b in batches:
                total.update(self._process_batch(b))
        else:
            with ThreadPoolExecutor(self.workers) as ex:
                for c in ex.map(self._process_batch, batches):
                    total.update(c)
        return RunStats(len(calls), dict(total), time.perf_counter() - t0)


# ------------------------------------------------------------------------------------ verification
def verify_invariants(store: AuditStore, submitted: Iterable[Call]) -> list[str]:
    """Independent post-hoc check of the guarantees. Returns problems; an empty list means PASS.
    `submitted` must be every call ever submitted to this store."""
    submitted = list(submitted)
    problems: list[str] = []
    valid_ids = {c.call_id for c in submitted if valid_call_id(c.call_id)}
    records = store.all_records()
    ids = [r.call_id for r in records]
    if len(ids) != len(set(ids)):
        problems.append("duplicate audit records for one call_id")
    missing, extra = valid_ids - set(ids), set(ids) - valid_ids
    if missing:
        problems.append(f"{len(missing)} submitted call(s) have NO audit record (unaudited)")
    if extra:
        problems.append(f"{len(extra)} audit record(s) for calls never submitted")
    counts = store.outcome_counts()
    if sum(counts.values()) != len(submitted):
        problems.append(f"ingest log has {sum(counts.values())} outcomes for {len(submitted)} submissions")
    if counts.get("NEW", 0) != len(records):
        problems.append(f"NEW outcomes ({counts.get('NEW', 0)}) != records ({len(records)})")
    for r in records:
        if r.status not in STATUSES:
            problems.append(f"{r.call_id}: invalid status {r.status}")
        if r.status == "CLEAN" and (r.findings or r.errors):
            problems.append(f"{r.call_id}: CLEAN but has findings/errors")
        if r.status == "REVIEW_REQUIRED" and not r.errors:
            problems.append(f"{r.call_id}: REVIEW_REQUIRED without a reason")
        for f in r.findings:
            if f.call_id != r.call_id or not f.rule_id or not f.evidence.strip() or f.turn_index < 0:
                problems.append(f"{r.call_id}: incomplete finding evidence")
    return problems
