"""Unit tests for the corrected extractor, self-model, arbitration, and Hedge."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smat.extraction import (extract_math_answer, extract_gpqa_answer,
                             answers_equivalent, score)
from smat.self_model import (SelfModel, TaskRecord, confidence_to_grade,
                             outcome_grade)
from smat.arbitration import arbitrate
from smat.hedge import HedgeWeights
from smat.taxonomy import classify


# ---- extraction: three-tier precedence -----------------------------------

def test_extract_boxed_takes_precedence():
    out = "the answer is 7\nSo we get \\boxed{42}."
    assert extract_math_answer(out) == "42"


def test_extract_answer_is_fallback():
    out = "Working through it... The answer is 3/4."
    assert extract_math_answer(out) == "3/4"


def test_extract_plaintext_decimal_no_boxed():
    # the Qwen failure mode that motivated the corrected extractor
    out = "Compute: 12 * 4 = 48\n48"
    assert extract_math_answer(out) == "48"


def test_gpqa_letter():
    assert extract_gpqa_answer("Considering all options, the answer is (B).") == "B"
    assert extract_gpqa_answer("Final choice:\nC") == "C"


# ---- extraction: two-stage equivalence ------------------------------------

def test_sympy_equivalence():
    assert answers_equivalent("1/2", "0.5")
    assert answers_equivalent("\\frac{1}{2}", "0.5")
    assert answers_equivalent("2*(x+1)", "2x+2")


def test_string_fallback():
    assert answers_equivalent("east ", "East.")
    assert not answers_equivalent("7", "8")


def test_score_end_to_end():
    assert score("MATH-500", "So \\boxed{\\frac{3}{4}} is final.", "0.75")
    assert not score("MATH-500", "no answer here at all", "5")


# ---- self-model ------------------------------------------------------------

def _fill(sm, agent, cat, outcomes, conf=4):
    for k, ok in enumerate(outcomes):
        sm.log_task(TaskRecord(agent=agent, category=cat,
                               predicted_conf=conf, correct=ok, task_id=str(k)))


def test_ewma_and_refresh_interval():
    sm = SelfModel(n_agents=3, categories=["algebra"])
    _fill(sm, 0, "algebra", [True] * 5)
    assert sm.c_hat[(0, "algebra")] == 1.0


def test_blind_spot_requires_five_observations():
    sm = SelfModel(n_agents=3, categories=["algebra"])
    # overconfident and wrong, but only 4 observations -> never flagged
    _fill(sm, 0, "algebra", [False] * 4, conf=5)
    sm.refresh()
    assert (0, "algebra") not in sm.blind_spots


def test_blind_spot_flags_anticorrelated_cell():
    sm = SelfModel(n_agents=3, categories=["algebra"])
    # high confidence on failures, low on successes -> negative rank correlation
    recs = [(5, False), (5, False), (5, False), (1, True), (1, True),
            (5, False), (1, True), (5, False), (1, True), (5, False)]
    for k, (c, ok) in enumerate(recs):
        sm.log_task(TaskRecord(agent=0, category="algebra",
                               predicted_conf=c, correct=ok, task_id=str(k)))
    assert (0, "algebra") in sm.blind_spots


def test_grade_mappings():
    assert confidence_to_grade(5) == "S" and confidence_to_grade(1) == "F"
    assert outcome_grade(0.75) == "B+" and outcome_grade(0.50) == "C"


def test_dispatch_prefers_stronger_agent():
    sm = SelfModel(n_agents=2, categories=["algebra"])
    _fill(sm, 0, "algebra", [True] * 10)
    _fill(sm, 1, "algebra", [True, False] * 5)
    rule = sm.dispatch("algebra")
    assert rule.primary == 0


# ---- arbitration -----------------------------------------------------------

def test_arbitration_scores_and_near_tie():
    res = arbitrate([0.80, 0.70], [0.05, 0.05], [1, 1])
    assert res.winner == 0 and not res.reconcile
    tie = arbitrate([0.700, 0.695], [0.0, 0.0], [0, 0])
    assert tie.reconcile


# ---- hedge -----------------------------------------------------------------

def test_hedge_downweights_wrong_agent():
    hw = HedgeWeights(n_agents=3)
    for _ in range(5):
        hw.update([True, True, False])
    w = hw.normalised()
    assert w[2] < w[0] == w[1]


def test_hedge_vote_weighted():
    hw = HedgeWeights(n_agents=3, weights=[3.0, 1.0, 1.0])
    ans, share = hw.vote(["A", "B", "B"], lambda a, b: a == b)
    assert ans == "A" and abs(share - 0.6) < 1e-9


# ---- taxonomy ---------------------------------------------------------------

def test_math_subject_fold():
    assert classify("MATH-500", {"subject": "Prealgebra"}) == "algebra"
    assert classify("MATH-500", {"subject": "Intermediate Algebra"}) == "algebra"
    assert classify("MATH-500", {"subject": "Number Theory"}) == "number_theory"


def test_gpqa_metadata_and_rules():
    assert classify("GPQA", {"domain": "Physics", "question": ""}) == "physics"
    assert classify("GPQA", {"domain": "", "question": "calculate the ratio"}) \
        == "quantitative_reasoning"
