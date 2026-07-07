"""Arbitration between a primary agent and a disagreeing verifier (Section 3.4).

Each candidate answer receives the score

    A_i = C_hat[i][j] - gamma * E_i + eta * v_i

with gamma = 0.10, eta = 0.05, and a near-tie threshold of 0.02. E_i is agent
i's recent calibration error on category j; v_i in {0, 1} is a binary
verifier-consistency indicator (does the candidate rationale support the
answer). The higher-scoring answer is returned; near-ties trigger one short
reconciliation pass.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["ARBITRATION_GAMMA", "ARBITRATION_ETA", "NEAR_TIE_THRESHOLD",
           "ArbitrationResult", "arbitrate"]

ARBITRATION_GAMMA = 0.10
ARBITRATION_ETA = 0.05
NEAR_TIE_THRESHOLD = 0.02


@dataclass
class ArbitrationResult:
    winner: int              # index into the candidate list
    scores: list[float]
    reconcile: bool          # True when a reconciliation pass is required


def arbitrate(capabilities: list[float], calibration_errors: list[float],
              verifier_consistency: list[int]) -> ArbitrationResult:
    """Score each candidate and decide the winner (or request reconciliation)."""
    scores = [
        c - ARBITRATION_GAMMA * e + ARBITRATION_ETA * v
        for c, e, v in zip(capabilities, calibration_errors, verifier_consistency)
    ]
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    winner = order[0]
    reconcile = len(scores) > 1 and (scores[order[0]] - scores[order[1]]) < NEAR_TIE_THRESHOLD
    return ArbitrationResult(winner=winner, scores=scores, reconcile=reconcile)
