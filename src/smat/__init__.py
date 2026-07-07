"""Self-Modeling Agent Teams (SMAT).

Companion implementation for the paper
"Decision-level information fusion through persistent team-level self-models
in multi-agent large language model systems".
"""

from .self_model import (
    SelfModel,
    TaskRecord,
    DispatchRule,
    GRADES,
    confidence_to_grade,
    outcome_grade,
)
from .extraction import (
    extract_math_answer,
    extract_gpqa_answer,
    answers_equivalent,
    score,
)
from .taxonomy import classify, MATH_CATEGORIES, GPQA_CATEGORIES
from .arbitration import arbitrate, ArbitrationResult
from .hedge import HedgeWeights
from .conditions import CONDITIONS, run_condition, TaskOutcome
from .llm_backend import (
    LLMBackend,
    LLMResponse,
    Message,
    VLLMBackend,
    OpenAIBackend,
    AnthropicBackend,
    create_backend,
)
from .prompts import DEFAULT_AGENT_PROMPTS

__all__ = [
    "SelfModel", "TaskRecord", "DispatchRule", "GRADES",
    "confidence_to_grade", "outcome_grade",
    "extract_math_answer", "extract_gpqa_answer", "answers_equivalent", "score",
    "classify", "MATH_CATEGORIES", "GPQA_CATEGORIES",
    "arbitrate", "ArbitrationResult", "HedgeWeights",
    "CONDITIONS", "run_condition", "TaskOutcome",
    "LLMBackend", "LLMResponse", "Message", "VLLMBackend",
    "OpenAIBackend", "AnthropicBackend", "create_backend",
    "DEFAULT_AGENT_PROMPTS",
]
