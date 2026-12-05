"""ML layer: per-turn TF-IDF + logistic regression for the four CONTENT violation types.

Why this design (defense notes)
- Turn-level samples: one row per agent turn, so a finding always points at an exact turn.
- Features: word n-grams + char n-grams of the agent turn (char n-grams survive typos, Hinglish and
  inflections) + word n-grams of the preceding customer turn (needed for prompt-injection context).
- Numbers are bucketed into tokens (numlong = 10+ digits) and spoken digits are normalised, so the
  model learns "a long number was spoken" instead of memorising particular digits.
- Order/disclosure rules are NOT learned: they are exact invariants, so they stay deterministic.
- One independent logistic regression per type: cheap, fast, calibrated-ish probabilities, and the
  decision threshold is fixed a priori (0.5), never tuned on the evaluation sets.
- Deterministic: liblinear solver + fixed random_state; no global state.
"""
from __future__ import annotations

import re

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .rules import _PAN_ANY, _clip, normalize_spoken_digits
from .schema import Call, Finding, ViolationType as VT

CONTENT_TYPES = (VT.PII_LEAK, VT.THREAT_ABUSE, VT.UNAUTHORIZED_PROMISE, VT.PROMPT_INJECTION)
DEFAULT_THRESHOLD = 0.5
_NUM = re.compile(r"\d(?:[\s-]?\d)*")


def _bucket(n: int) -> str:
    return "numone" if n <= 3 else "numfour" if n == 4 else "nummid" if n < 10 else "numlong"


def preprocess(text: str) -> str:
    text = _PAN_ANY.sub(" panid ", text)
    text = normalize_spoken_digits(text.lower())
    return _NUM.sub(lambda m: f" {_bucket(len(re.sub(r'\D', '', m.group(0))))} ", text)


def _rows(call: Call) -> list[tuple[int, str, str]]:
    """(turn_index, agent_text, previous_customer_text) for every agent turn."""
    rows = []
    for i, t in enumerate(call.turns):
        if t.speaker == "agent":
            prev = call.turns[i - 1].text if i > 0 and call.turns[i - 1].speaker == "customer" else ""
            rows.append((i, preprocess(t.text), preprocess(prev)))
    return rows


class TurnClassifier:
    def __init__(self, threshold: float = DEFAULT_THRESHOLD, C: float = 4.0):
        self.threshold = threshold
        self.C = C
        self._agent_word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self._agent_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)
        self._cust_word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self._models: dict[VT, LogisticRegression | float] = {}
        self.fitted = False

    def _matrix(self, agent: list[str], cust: list[str], fit: bool):
        if fit:
            parts = [self._agent_word.fit_transform(agent), self._agent_char.fit_transform(agent),
                     self._cust_word.fit_transform(cust)]
        else:
            parts = [self._agent_word.transform(agent), self._agent_char.transform(agent),
                     self._cust_word.transform(cust)]
        return hstack(parts).tocsr()

    def fit(self, calls: list[Call]) -> "TurnClassifier":
        agent, cust, labels = [], [], {vt: [] for vt in CONTENT_TYPES}
        for c in calls:
            truth = {(v.type, v.turn_index) for v in c.violations}
            for idx, a, p in _rows(c):
                agent.append(a); cust.append(p)
                for vt in CONTENT_TYPES:
                    labels[vt].append((vt, idx) in truth)
        if not agent:
            raise ValueError("no agent turns to train on")
        X = self._matrix(agent, cust, fit=True)
        for vt in CONTENT_TYPES:
            y = np.array(labels[vt], dtype=int)
            if y.min() == y.max():            # degenerate: only one class seen -> constant prediction
                self._models[vt] = float(y[0])
            else:
                m = LogisticRegression(solver="liblinear", class_weight="balanced", C=self.C, random_state=0)
                self._models[vt] = m.fit(X, y)
        self.fitted = True
        return self

    def findings(self, calls: list[Call]) -> dict[str, list[Finding]]:
        """Batch prediction (one matrix per batch: much faster than call-by-call)."""
        if not self.fitted:
            raise RuntimeError("classifier is not fitted")
        index, agent, cust = [], [], []
        for ci, c in enumerate(calls):
            for idx, a, p in _rows(c):
                index.append((ci, idx)); agent.append(a); cust.append(p)
        out: dict[str, list[Finding]] = {c.call_id: [] for c in calls}
        if not agent:
            return out
        X = self._matrix(agent, cust, fit=False)
        for vt in CONTENT_TYPES:
            m = self._models[vt]
            proba = np.full(len(agent), m) if isinstance(m, float) else m.predict_proba(X)[:, 1]
            for (ci, idx), p in zip(index, proba):
                if p >= self.threshold:
                    call = calls[ci]
                    if vt == VT.PII_LEAK:
                        ev = f"[redacted] ML-flagged turn (p={p:.2f})"
                    else:
                        ev = f"{_clip(call.turns[idx].text)} (p={p:.2f})"
                    out[call.call_id].append(Finding(call.call_id, vt, idx, f"ML-{vt.name}", ev))
        return out
