"""Hedge: the feedback-matched control condition (Section 4.1).

The same three agents and the same prequential outcome feedback as SMAT, but
the persistent state is a single exponentially weighted per-agent weight
vector used for weighted majority voting (Littlestone & Warmuth, 1994) ---
category-blind (T = 1), with no blind-spot verification and no arbitration.
Hedge isolates the value of online source weighting per se from the
category-conditioned state that SMAT maintains.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["HedgeWeights", "HEDGE_BETA"]

HEDGE_BETA = 0.90  # multiplicative down-weight applied on a wrong answer


@dataclass
class HedgeWeights:
    n_agents: int = 3
    beta: float = HEDGE_BETA
    weights: list[float] = field(default_factory=list)

    def __post_init__(self):
        if not self.weights:
            self.weights = [1.0] * self.n_agents

    def normalised(self) -> list[float]:
        s = sum(self.weights)
        return [w / s for w in self.weights]

    def vote(self, answers: list[str], equivalent) -> tuple[str, float]:
        """Weighted majority vote; returns (winning answer, winning weight share)."""
        buckets: list[tuple[str, float]] = []
        for ans, w in zip(answers, self.normalised()):
            for k, (rep, tot) in enumerate(buckets):
                if equivalent(ans, rep):
                    buckets[k] = (rep, tot + w)
                    break
            else:
                buckets.append((ans, w))
        buckets.sort(key=lambda kv: kv[1], reverse=True)
        return buckets[0]

    def update(self, corrects: list[bool]) -> None:
        """Prequential feedback: down-weight agents that answered incorrectly."""
        for i, ok in enumerate(corrects):
            if not ok:
                self.weights[i] *= self.beta
