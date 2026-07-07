"""The nine experimental conditions of the paper (Section 4.1).

    Single_Agent          one agent (planner), no voting/verification/state
    Baseline_NoSelfModel  3 agents in parallel, plurality vote, no state
    Hedge                 feedback-matched online weighted majority (T = 1)
    Self_Consistency      k samples from one agent, majority vote (k = 3/5/10)
    Debate                3 agents x 3 rounds of cross-critique, final plurality
    DAAO_Style            difficulty-aware routing without persistent state
    SMAT_No_CapMatrix     SMAT without capability ranking (round-robin fallback)
    SMAT_No_BlindSpot     SMAT without blind-spot-triggered verification
    Full_SMAT             complete shared state + verification + arbitration

Every condition runs under the prequential (test-then-learn) protocol: a task
is scored before its outcome is fed back; only Hedge and the SMAT variants
consume that feedback. Task presentation order is the canonical benchmark
order; the three runs per cell differ only in decoding seed.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field

from .extraction import extract_math_answer, extract_gpqa_answer, answers_equivalent, score
from .taxonomy import classify, MATH_CATEGORIES, GPQA_CATEGORIES
from .self_model import SelfModel, TaskRecord
from .arbitration import arbitrate, NEAR_TIE_THRESHOLD
from .hedge import HedgeWeights
from .llm_backend import Message

__all__ = ["CONDITIONS", "run_condition", "TaskOutcome"]

ROLES = ["planner", "executor", "reviewer"]
_CONF_RE = re.compile(r"confidence[:\s]*([1-5])", re.IGNORECASE)

_CONF_INSTRUCTION = (
    "\n\nAfter your final answer, state your confidence on a 1-5 scale "
    "on its own line as 'Confidence: N'."
)
_VERIFIER_PROMPT = (
    "You are a careful verifier. Independently solve the task, then check "
    "whether the candidate rationale below supports its final answer. End with "
    "'Consistent: yes' or 'Consistent: no', your own final answer, and "
    "'Confidence: N' (1-5)."
)


@dataclass
class TaskOutcome:
    task_id: str
    category: str
    correct: bool
    answer: str | None
    tokens: int
    reconciled: bool = False
    agents_used: list[int] = field(default_factory=list)


def _tokens_of(resp) -> int:
    for attr in ("tokens_used", "total_tokens", "tokens"):
        v = getattr(resp, attr, None)
        if isinstance(v, int):
            return v
    return max(1, len(getattr(resp, "content", "") or "") // 4)


def _parse_confidence(text: str) -> int:
    m = _CONF_RE.search(text or "")
    return int(m.group(1)) if m else 3


def _extract(dataset: str, text: str) -> str | None:
    if dataset.lower().startswith("gpqa"):
        return extract_gpqa_answer(text)
    return extract_math_answer(text)


def _equiv(dataset: str):
    if dataset.lower().startswith("gpqa"):
        return lambda a, b: (a or "").strip().upper() == (b or "").strip().upper()
    return lambda a, b: answers_equivalent(a or "", b or "")


def _question(task: dict) -> str:
    return task.get("problem") or task.get("question") or ""


async def _ask(backend, system_prompt: str, question: str, temperature: float = 0.7):
    resp = await backend.chat(
        [Message(role="system", content=system_prompt + _CONF_INSTRUCTION),
         Message(role="user", content=question)],
        temperature=temperature,
    )
    text = getattr(resp, "content", "") or ""
    return text, _parse_confidence(text), _tokens_of(resp)


def _plurality(dataset: str, answers: list[str | None], confidences: list[int]):
    eq = _equiv(dataset)
    buckets: list[list[int]] = []
    for i, a in enumerate(answers):
        for b in buckets:
            if eq(answers[b[0]], a):
                b.append(i)
                break
        else:
            buckets.append([i])
    buckets.sort(key=lambda b: (len(b), max(confidences[i] for i in b)), reverse=True)
    return answers[buckets[0][0]]


# --------------------------------------------------------------------------
# reference conditions
# --------------------------------------------------------------------------

async def _single_agent(backend, prompts, dataset, task, state):
    text, _, tok = await _ask(backend, prompts["planner"], _question(task))
    ans = _extract(dataset, text)
    return ans, tok, False, [0]


async def _baseline(backend, prompts, dataset, task, state):
    outs = await asyncio.gather(*[
        _ask(backend, prompts[r], _question(task)) for r in ROLES
    ])
    answers = [_extract(dataset, t) for t, _, _ in outs]
    confs = [c for _, c, _ in outs]
    return _plurality(dataset, answers, confs), sum(t for *_, t in outs), False, [0, 1, 2]


async def _hedge(backend, prompts, dataset, task, state):
    hw: HedgeWeights = state["hedge"]
    outs = await asyncio.gather(*[
        _ask(backend, prompts[r], _question(task)) for r in ROLES
    ])
    answers = [_extract(dataset, t) for t, _, _ in outs]
    tokens = sum(t for *_, t in outs)
    winner, share = hw.vote([a or "" for a in answers], _equiv(dataset))
    reconciled = False
    shares = sorted(hw.normalised(), reverse=True)
    if len(shares) > 1 and share < 0.5 + NEAR_TIE_THRESHOLD:
        # near-tie in weighted mass: one reconciliation pass from the top-weight agent
        top = max(range(len(ROLES)), key=lambda i: hw.weights[i])
        text, _, tok = await _ask(backend, prompts[ROLES[top]], _question(task))
        tokens += tok
        winner = _extract(dataset, text) or winner
        reconciled = True
    # prequential feedback (after scoring; see run_condition)
    state["hedge_answers"] = answers
    return winner, tokens, reconciled, [0, 1, 2]


async def _self_consistency(backend, prompts, dataset, task, state, k: int = 5):
    outs = await asyncio.gather(*[
        _ask(backend, prompts["planner"], _question(task)) for _ in range(k)
    ])
    answers = [_extract(dataset, t) for t, _, _ in outs]
    confs = [c for _, c, _ in outs]
    return _plurality(dataset, answers, confs), sum(t for *_, t in outs), False, [0]


async def _debate(backend, prompts, dataset, task, state, rounds: int = 3):
    tokens = 0
    history = ["" for _ in ROLES]
    for rnd in range(rounds):
        ctx = ""
        if rnd > 0:
            ctx = "\n\nOther agents' previous answers:\n" + "\n---\n".join(history)
        outs = await asyncio.gather(*[
            _ask(backend, prompts[r], _question(task) + ctx) for r in ROLES
        ])
        history = [t for t, _, _ in outs]
        tokens += sum(t for *_, t in outs)
    answers = [_extract(dataset, t) for t in history]
    confs = [_parse_confidence(t) for t in history]
    return _plurality(dataset, answers, confs), tokens, False, [0, 1, 2]


def _difficulty(dataset: str, task: dict) -> str:
    """Deterministic difficulty proxy from benchmark metadata and prompt features."""
    if dataset.lower().startswith("math"):
        level = str(task.get("level", "")).strip()
        m = re.search(r"(\d)", level)
        lv = int(m.group(1)) if m else 3
        return "high" if lv >= 4 else ("medium" if lv == 3 else "low")
    q = _question(task)
    terms = len(re.findall(r"\b[A-Za-z]{10,}\b", q))
    if len(q) > 900 or terms > 12:
        return "high"
    if len(q) > 450 or terms > 6:
        return "medium"
    return "low"


async def _daao_style(backend, prompts, dataset, task, state):
    diff = _difficulty(dataset, task)
    tokens = 0
    if diff == "low":
        text, _, tok = await _ask(backend, prompts["planner"], _question(task))
        return _extract(dataset, text), tok, False, [0]
    text, conf, tok = await _ask(backend, prompts["planner"], _question(task))
    tokens += tok
    ans = _extract(dataset, text)
    verify = diff == "high" or (diff == "medium" and conf <= 3)
    reconciled = False
    if verify:
        vtext, _, vtok = await _ask(backend, _VERIFIER_PROMPT,
                                    _question(task) + "\n\nCandidate rationale:\n" + text)
        tokens += vtok
        vans = _extract(dataset, vtext)
        if vans is not None and not _equiv(dataset)(vans, ans):
            reconciled = True
            rtext, _, rtok = await _ask(backend, prompts["executor"], _question(task))
            tokens += rtok
            ans = _extract(dataset, rtext) or ans
    return ans, tokens, reconciled, [0, 1]


async def _smat(backend, prompts, dataset, task, state,
                use_capability: bool = True, use_blind_spots: bool = True):
    sm: SelfModel = state["self_model"]
    cat = classify(dataset, task)
    rule = sm.dispatch(cat, use_capability=use_capability, use_blind_spots=use_blind_spots)
    eq = _equiv(dataset)
    tokens = 0
    used = []

    if rule.full_ensemble or not use_capability:
        # No usable ranking (or below the 0.60 floor): all agents answer;
        # ablated conditions reconcile more often as the fallback hedge.
        outs = await asyncio.gather(*[
            _ask(backend, prompts[r], _question(task)) for r in ROLES
        ])
        tokens += sum(t for *_, t in outs)
        answers = [_extract(dataset, t) for t, _, _ in outs]
        confs = [c for _, c, _ in outs]
        ans = _plurality(dataset, answers, confs)
        used = [0, 1, 2]
        agent_answers = answers
        agent_confs = confs
        reconciled = False
        if not use_capability:
            # mandatory reconciliation where no agent has a demonstrated advantage
            text, _, tok = await _ask(backend, prompts["reviewer"], _question(task))
            tokens += tok
            reconciled = True
            ans = _extract(dataset, text) or ans
    else:
        i = rule.primary
        text, conf, tok = await _ask(backend, prompts[ROLES[i]], _question(task))
        tokens += tok
        ans = _extract(dataset, text)
        used = [i]
        agent_answers = [None] * len(ROLES)
        agent_confs = [3] * len(ROLES)
        agent_answers[i], agent_confs[i] = ans, conf
        reconciled = False
        verifier = rule.verifier if use_blind_spots else None
        # Without the blind-spot registry the dispatch policy compensates by
        # lowering its confidence threshold for a reconciliation pass.
        low_conf_trigger = 4 if not use_blind_spots else 2
        if verifier is not None or conf <= low_conf_trigger and not use_blind_spots:
            v = verifier if verifier is not None else (i + 1) % len(ROLES)
            vtext, vconf, vtok = await _ask(
                backend, _VERIFIER_PROMPT,
                _question(task) + "\n\nCandidate rationale:\n" + text)
            tokens += vtok
            used.append(v)
            vans = _extract(dataset, vtext)
            agent_answers[v], agent_confs[v] = vans, vconf
            if vans is not None and not eq(vans, ans):
                consistent = "consistent: yes" in vtext.lower()
                res = arbitrate(
                    capabilities=[sm.c_hat.get((i, cat), 0.5), sm.c_hat.get((v, cat), 0.5)],
                    calibration_errors=[sm.calibration_error(i, cat), sm.calibration_error(v, cat)],
                    verifier_consistency=[1 if consistent else 0, 1],
                )
                ans = [ans, vans][res.winner]
                if res.reconcile:
                    reconciled = True
                    rtext, _, rtok = await _ask(backend, prompts[ROLES[i]], _question(task))
                    tokens += rtok
                    ans = _extract(dataset, rtext) or ans
    state["smat_agent_answers"] = agent_answers
    state["smat_agent_confs"] = agent_confs
    state["smat_category"] = cat
    state["smat_used"] = used
    return ans, tokens, reconciled, used


CONDITIONS = {
    "Single_Agent": _single_agent,
    "Baseline_NoSelfModel": _baseline,
    "Hedge": _hedge,
    "Self_Consistency": lambda b, p, d, t, s: _self_consistency(b, p, d, t, s, k=5),
    "Self_Consistency_k3": lambda b, p, d, t, s: _self_consistency(b, p, d, t, s, k=3),
    "Self_Consistency_k10": lambda b, p, d, t, s: _self_consistency(b, p, d, t, s, k=10),
    "Debate": _debate,
    "DAAO_Style": _daao_style,
    "SMAT_No_CapMatrix": lambda b, p, d, t, s: _smat(b, p, d, t, s, use_capability=False),
    "SMAT_No_BlindSpot": lambda b, p, d, t, s: _smat(b, p, d, t, s, use_blind_spots=False),
    "Full_SMAT": _smat,
}


async def run_condition(condition: str, backend, prompts, dataset: str,
                        tasks: list[dict]) -> list[TaskOutcome]:
    """Run one condition over a task list under the prequential protocol."""
    fn = CONDITIONS[condition]
    state: dict = {}
    categories = MATH_CATEGORIES if dataset.lower().startswith("math") else GPQA_CATEGORIES
    if condition.startswith(("Full_SMAT", "SMAT_")):
        state["self_model"] = SelfModel(n_agents=len(ROLES), categories=list(categories))
    if condition == "Hedge":
        state["hedge"] = HedgeWeights(n_agents=len(ROLES))
    outcomes: list[TaskOutcome] = []
    for idx, task in enumerate(tasks):  # canonical benchmark order
        ref = str(task.get("answer") or task.get("solution") or "")
        ans, tokens, reconciled, used = await fn(backend, prompts, dataset, task, state)
        correct = ans is not None and score(dataset, f"\\boxed{{{ans}}}", ref)
        cat = state.get("smat_category") or classify(dataset, task)
        outcomes.append(TaskOutcome(task_id=str(task.get("id", idx)), category=cat,
                                    correct=correct, answer=ans, tokens=tokens,
                                    reconciled=reconciled, agents_used=used))
        # prequential feedback (after scoring, before the next task)
        if "self_model" in state:
            eqf = _equiv(dataset)
            for a_idx in used:
                a_ans = state.get("smat_agent_answers", [None] * 3)[a_idx]
                a_conf = state.get("smat_agent_confs", [3] * 3)[a_idx]
                a_ok = a_ans is not None and score(dataset, f"\\boxed{{{a_ans}}}", ref)
                state["self_model"].log_task(TaskRecord(
                    agent=a_idx, category=cat, predicted_conf=a_conf,
                    correct=a_ok, task_id=str(task.get("id", idx))))
        if "hedge" in state:
            answers = state.get("hedge_answers", [None] * 3)
            state["hedge"].update([
                a is not None and score(dataset, f"\\boxed{{{a}}}", ref) for a in answers
            ])
    return outcomes
