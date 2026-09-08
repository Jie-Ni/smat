"""Synthetic offline checks of the preserved historical model-call execution path."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smat import DEFAULT_AGENT_PROMPTS, LLMResponse, Message, run_condition


class SyntheticBackend:
    def __init__(self) -> None:
        self.calls: list[list[Message]] = []

    async def chat(self, messages: list[Message], **kwargs: object) -> LLMResponse:
        self.calls.append(messages)
        return LLMResponse(
            content=r"The answer is \boxed{2}. Confidence: 5",
            tokens_used=7,
            model="synthetic-offline-test",
        )


@pytest.mark.parametrize("condition", ["Full_SMAT", "Hedge"])
def test_historical_condition_calls_backend_and_scores_each_task(condition: str) -> None:
    backend = SyntheticBackend()
    tasks = [
        {"id": "synthetic-a", "problem": "1 + 1", "answer": "2", "subject": "Algebra"},
        {"id": "synthetic-b", "problem": "1 + 2", "answer": "3", "subject": "Algebra"},
    ]
    outcomes = asyncio.run(
        run_condition(condition, backend, DEFAULT_AGENT_PROMPTS, "MATH-500", tasks)
    )
    assert [item.task_id for item in outcomes] == ["synthetic-a", "synthetic-b"]
    assert [item.correct for item in outcomes] == [True, False]
    assert backend.calls
    assert sum(item.tokens for item in outcomes) == 7 * len(backend.calls)
    assert all(any(message.role == "user" for message in call) for call in backend.calls)
