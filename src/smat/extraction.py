"""Deterministic, rule-based answer extraction and scoring (no LLM involvement).

Implements the corrected extractor described in Section 4.2 of the paper:

MATH-500 — the final answer is located by precedence:
  (i)   the content of the last ``\\boxed{}`` expression;
  (ii)  the span following the last occurrence of "the answer is";
  (iii) the last free-standing mathematical expression on the final line.

The extracted answer is compared with the reference in two stages:
  (1) if both sides parse as SymPy expressions, equivalence is decided by
      ``sympy.simplify(a - b) == 0``;
  (2) otherwise both strings are normalised (whitespace and trailing periods
      removed, ``\\frac{a}{b}`` rewritten as ``a/b``, lower-cased) and compared
      literally, consistent with the MATH evaluation harness of
      Hendrycks et al. (2021).

GPQA — the final option letter (A-D) is parsed from the answer line.

Malformed or non-matching outputs are counted as incorrect.
"""

from __future__ import annotations

import re

__all__ = ["extract_math_answer", "extract_gpqa_answer", "answers_equivalent", "score"]

_BOXED_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
_ANSWER_IS_RE = re.compile(r"the answer is[:\s]*", re.IGNORECASE)
_EXPR_RE = re.compile(r"[-+]?[\d\w\\/^*.,()\[\]{}]+")
_GPQA_LETTER_RE = re.compile(r"\b([A-D])\b")


def extract_math_answer(output: str) -> str | None:
    """Three-tier precedence extraction for MATH-500 outputs."""
    if not output:
        return None
    # (i) last \boxed{...}
    boxed = _BOXED_RE.findall(output)
    if boxed:
        return boxed[-1].strip()
    # (ii) span after the last "the answer is"
    matches = list(_ANSWER_IS_RE.finditer(output))
    if matches:
        tail = output[matches[-1].end():].strip()
        line = tail.splitlines()[0].strip() if tail else ""
        if line:
            return line.rstrip(". ")
    # (iii) last free-standing mathematical expression on the final line
    for line in reversed(output.strip().splitlines()):
        exprs = _EXPR_RE.findall(line)
        if exprs:
            return exprs[-1].strip()
    return None


def extract_gpqa_answer(output: str) -> str | None:
    """Final option letter (A-D) from the answer line."""
    if not output:
        return None
    boxed = _BOXED_RE.findall(output)
    if boxed:
        letters = _GPQA_LETTER_RE.findall(boxed[-1])
        if letters:
            return letters[-1]
    matches = list(_ANSWER_IS_RE.finditer(output))
    if matches:
        letters = _GPQA_LETTER_RE.findall(output[matches[-1].end():][:20])
        if letters:
            return letters[0]
    for line in reversed(output.strip().splitlines()):
        letters = _GPQA_LETTER_RE.findall(line)
        if letters:
            return letters[-1]
    return None


def _normalise(s: str) -> str:
    s = s.strip().rstrip(".")
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\(left|right|,|;|!)", "", s)
    s = s.replace("\\times", "*").replace("\\cdot", "*").replace("^", "**")
    s = re.sub(r"\s+", "", s)
    return s.lower()


def _try_sympy(s: str):
    try:
        import sympy
        from sympy.parsing.sympy_parser import parse_expr, standard_transformations, \
            implicit_multiplication_application
        expr = parse_expr(
            _normalise(s),
            transformations=standard_transformations + (implicit_multiplication_application,),
            evaluate=True,
        )
        return expr
    except Exception:
        return None


def answers_equivalent(candidate: str, reference: str) -> bool:
    """Two-stage equivalence: SymPy symbolic, then normalised string."""
    if candidate is None or reference is None:
        return False
    a, b = _try_sympy(candidate), _try_sympy(reference)
    if a is not None and b is not None:
        try:
            import sympy
            if sympy.simplify(a - b) == 0:
                return True
        except Exception:
            pass
    return _normalise(candidate) == _normalise(reference)


def score(dataset: str, output: str, reference: str) -> bool:
    """Score one model output against the ground-truth reference."""
    if dataset.lower().startswith("gpqa"):
        letter = extract_gpqa_answer(output)
        return letter is not None and letter.upper() == reference.strip().upper()
    candidate = extract_math_answer(output)
    return candidate is not None and answers_equivalent(candidate, reference)
