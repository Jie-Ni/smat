"""Persistent team-level self-model S = (C_hat, B, Q) and the derived dispatch policy D.

Implements Section 3.3/3.5 and Algorithm 1 of the paper:

* Capability matrix  C_hat[i][j]: EWMA of correctness with decay lambda = 0.9.
* Blind-spot registry B: (agent, category) pairs whose rank correlation between
  self-assessed confidence and outcome over the most recent min(|L_ij|, 10)
  observations falls below tau = 0.60, once at least five observations exist.
* Calibration tracker Q: 5x7 predicted-to-actual grade confusion matrix.
  Predicted grade from the agent's five-point confidence by the fixed mapping
  c=5->S, 4->A, 3->B, 2->D, 1->F; the B+ and C grades occur only on the
  actual-outcome axis (rolling category accuracy in 0.72-0.82 -> B+,
  0.45-0.60 -> C). Raw confidence-correctness residuals (confidence
  normalised to [0,1]) feed the dispatch penalty.
* Dispatch policy D (derived, never stored as part of S): rank agents by
  C_hat[i][j] minus delta * 1[e_ij > 0.15] with delta = 0.10; top agent is
  primary; if (primary, j) in B, append the second-ranked agent as verifier;
  if max_i C_hat[i][j] < 0.60, flag the category for full-ensemble processing.

The state refreshes every k = 5 completed tasks from the cumulative log.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["TaskRecord", "DispatchRule", "SelfModel", "GRADES",
           "confidence_to_grade", "outcome_grade"]

GRADES = ["S", "A", "B+", "B", "C", "D", "F"]
GRADE_ORDER = GRADES  # backward-compatible alias
_CONF_TO_GRADE = {5: "S", 4: "A", 3: "B", 2: "D", 1: "F"}

REFRESH_INTERVAL = 5
DECAY_LAMBDA = 0.90
BLIND_SPOT_TAU = 0.60
BLIND_SPOT_WINDOW = 10
BLIND_SPOT_MIN_OBS = 5
MISCAL_TRIGGER = 0.15
MISCAL_PENALTY_DELTA = 0.10
FULL_ENSEMBLE_FLOOR = 0.60


def confidence_to_grade(c: int) -> str:
    """Fixed forward mapping from 5-point confidence to predicted grade."""
    return _CONF_TO_GRADE[int(c)]


def outcome_grade(rolling_accuracy: float) -> str:
    """Actual-outcome grade from rolling category accuracy (7-point axis)."""
    a = rolling_accuracy
    if a > 0.90:
        return "S"
    if a > 0.82:
        return "A"
    if a > 0.72:
        return "B+"
    if a > 0.60:
        return "B"
    if a > 0.45:
        return "C"
    if a > 0.30:
        return "D"
    return "F"


def _rank_correlation(xs: list[float], ys: list[float]) -> float:
    """Spearman rank correlation with midranks for ties."""
    n = len(xs)
    if n < 2:
        return 1.0

    def ranks(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            mid = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = mid
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    if dx == 0 or dy == 0:
        return 1.0
    return num / (dx * dy)


@dataclass
class TaskRecord:
    agent: int
    category: str
    predicted_conf: int      # 1..5
    correct: bool
    task_id: str = ""


@dataclass
class DispatchRule:
    primary: int
    verifier: int | None
    full_ensemble: bool


@dataclass
class SelfModel:
    n_agents: int = 3
    categories: list[str] = field(default_factory=list)
    log: list[TaskRecord] = field(default_factory=list)
    frozen: bool = False
    c_hat: dict = field(default_factory=dict)        # (agent, cat) -> float
    blind_spots: set = field(default_factory=set)    # {(agent, cat)}
    confusion: dict = field(default_factory=dict)    # (pred_grade, actual_grade) -> int
    residuals: dict = field(default_factory=dict)    # (agent, cat) -> mean |c/5 - y|
    _since_refresh: int = 0

    def records(self, agent: int, cat: str) -> list[TaskRecord]:
        return [r for r in self.log if r.agent == agent and r.category == cat]

    def log_task(self, record: TaskRecord) -> bool:
        """Append to the cumulative log; refresh S every k tasks. Returns True on refresh."""
        self.log.append(record)
        self._since_refresh += 1
        if self.frozen:
            return False
        if self._since_refresh >= REFRESH_INTERVAL:
            self.refresh()
            self._since_refresh = 0
            return True
        return False

    def refresh(self) -> None:
        """Algorithm 1: capability update, blind-spot detection, calibration update."""
        self.blind_spots.clear()
        for i in range(self.n_agents):
            for cat in self.categories:
                recs = self.records(i, cat)
                if not recs:
                    continue
                # EWMA capability estimate (most recent observation weighted highest)
                num = den = 0.0
                m = len(recs)
                for s, r in enumerate(recs, start=1):
                    w = DECAY_LAMBDA ** (m - s)
                    num += w * (1.0 if r.correct else 0.0)
                    den += w
                self.c_hat[(i, cat)] = num / den
                # blind-spot detection on the most recent min(|L|,10) observations
                window = recs[-BLIND_SPOT_WINDOW:]
                if len(window) >= BLIND_SPOT_MIN_OBS:
                    rho = _rank_correlation(
                        [float(r.predicted_conf) for r in window],
                        [1.0 if r.correct else 0.0 for r in window],
                    )
                    if rho < BLIND_SPOT_TAU:
                        self.blind_spots.add((i, cat))
                # calibration: residuals (confidence normalised to [0,1]) and 5x7 confusion
                self.residuals[(i, cat)] = sum(
                    abs(r.predicted_conf / 5.0 - (1.0 if r.correct else 0.0)) for r in recs
                ) / len(recs)
                rolling = sum(1.0 for r in window if r.correct) / len(window) if window else 0.0
                for r in window:
                    key = (confidence_to_grade(r.predicted_conf), outcome_grade(rolling))
                    self.confusion[key] = self.confusion.get(key, 0) + 1

    def calibration_error(self, agent: int, category: str) -> float:
        return self.residuals.get((agent, category), 0.0)

    def dispatch(self, category: str, use_capability: bool = True,
                 use_blind_spots: bool = True) -> DispatchRule:
        """Derive the dispatch rule for one category from S (the policy D)."""
        agents = list(range(self.n_agents))
        if use_capability:
            def key(i):
                c = self.c_hat.get((i, category), 0.5)
                e = self.residuals.get((i, category), 0.0)
                return c - (MISCAL_PENALTY_DELTA if e > MISCAL_TRIGGER else 0.0)
            ranked = sorted(agents, key=key, reverse=True)
        else:
            # fallback without capability ranking: round-robin by observation count
            ranked = sorted(agents, key=lambda i: len(self.records(i, category)))
        primary = ranked[0]
        verifier = None
        if use_blind_spots and (primary, category) in self.blind_spots and len(ranked) > 1:
            verifier = ranked[1]
        seen = [self.c_hat.get((i, category)) for i in agents
                if (i, category) in self.c_hat]
        full = bool(use_capability and seen and max(seen) < FULL_ENSEMBLE_FLOOR)
        return DispatchRule(primary=primary, verifier=verifier, full_ensemble=full)
