"""Deterministic T=5 routing taxonomy (paper Section 3.4, Supplementary Table S6).

MATH-500: the benchmark's seven subject annotations are folded onto five
routing categories (prealgebra and intermediate_algebra fold into algebra).
GPQA: physics/chemistry/biology follow the benchmark's domain metadata;
"quantitative reasoning" and "cross-domain science" are rule-defined.

Rules are applied deterministically: benchmark metadata first, then keyword
matching after lower-casing and punctuation normalisation; if several
categories fire, the most specific domain rule wins, with cross-domain
science used only when no single scientific domain dominates.
"""

from __future__ import annotations

import re

__all__ = ["MATH_CATEGORIES", "GPQA_CATEGORIES", "classify", "T"]

T = 5

MATH_CATEGORIES = ["algebra", "counting_and_probability", "geometry", "number_theory", "precalculus"]
GPQA_CATEGORIES = ["physics", "chemistry", "biology", "quantitative_reasoning", "cross_domain_science"]

_MATH_SUBJECT_FOLD = {
    "algebra": "algebra",
    "prealgebra": "algebra",
    "intermediate_algebra": "algebra",
    "counting_and_probability": "counting_and_probability",
    "geometry": "geometry",
    "number_theory": "number_theory",
    "precalculus": "precalculus",
}

_MATH_KEYWORDS = {
    "algebra": ["equation", "inequalit", "function", "polynomial"],
    "counting_and_probability": ["combination", "probability", "expectation", "counting", "choose"],
    "geometry": ["triangle", "circle", "angle", "area", "coordinate"],
    "number_theory": ["divisib", "modul", "prime", "integer", "remainder"],
    "precalculus": ["trigonometr", "logarithm", "sequence", "complex number", "sin(", "cos("],
}

_GPQA_KEYWORDS = {
    "physics": ["mechanic", "electromagnet", "quantum", "thermodynamic", "relativ", "photon"],
    "chemistry": ["organic", "inorganic", "reaction", "molecule", "spectroscop", "compound"],
    "biology": ["genetic", "cell", "physiolog", "evolution", "protein", "enzyme"],
}

_QUANT_HINTS = ["calculate", "compute", "how many", "what is the value", "ratio", "numerical"]


def _norm(text: str) -> str:
    return re.sub(r"[^\w\s()]", " ", text.lower())


def classify(dataset: str, task: dict) -> str:
    """Map a task to one of the five routing categories for its dataset."""
    ds = dataset.lower()
    if ds.startswith("math"):
        subject = str(task.get("subject", task.get("type", ""))).strip().lower().replace(" ", "_")
        if subject in _MATH_SUBJECT_FOLD:
            return _MATH_SUBJECT_FOLD[subject]
        text = _norm(task.get("problem", task.get("question", "")))
        hits = {c: sum(text.count(k) for k in kws) for c, kws in _MATH_KEYWORDS.items()}
        best = max(hits, key=hits.get)
        return best if hits[best] > 0 else "algebra"
    # GPQA
    domain = str(task.get("domain", task.get("subdomain", ""))).strip().lower()
    for cat in ("physics", "chemistry", "biology"):
        if cat in domain:
            return cat
    text = _norm(task.get("question", task.get("problem", "")))
    hits = {c: sum(text.count(k) for k in kws) for c, kws in _GPQA_KEYWORDS.items()}
    fired = [c for c, n in hits.items() if n > 0]
    if len(fired) == 1:
        return fired[0]
    if len(fired) > 1:
        top = sorted(hits.items(), key=lambda kv: -kv[1])
        if top[0][1] >= 2 * max(top[1][1], 1):  # one domain clearly dominates
            return top[0][0]
        return "cross_domain_science"
    if any(h in text for h in _QUANT_HINTS):
        return "quantitative_reasoning"
    return "cross_domain_science"
