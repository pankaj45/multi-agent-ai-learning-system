"""
src/llm/

Backend-agnostic LLM layer.

Every agent in the system constructs its LLM through `build_llm()` (LangChain
chat models) or `build_crewai_llm()` (CrewAI's LLM class). Both read a single
LiteLLM-style URI from `LLM_MODEL` (e.g. `anthropic/claude-sonnet-4-6`,
`openai/gpt-4o`, `ollama/qwen2.5:7b`) and dispatch to the matching provider.

Default: `ollama/qwen2.5:7b` (preserves the project's "runs on your machine"
default). If `LLM_MODEL` is unset, the factory falls back to the legacy
`OLLAMA_MODEL` env var.
"""

from llm.factory import build_crewai_llm, build_llm, parse_model_uri
from llm.schemas import (
    CoachingSchema,
    GradeSchema,
    QuestionSchema,
    QuestionsSchema,
    RoadmapSchema,
    TopicSchema,
)

__all__ = [
    "build_llm",
    "build_crewai_llm",
    "parse_model_uri",
    "RoadmapSchema",
    "TopicSchema",
    "QuestionsSchema",
    "QuestionSchema",
    "GradeSchema",
    "CoachingSchema",
]
