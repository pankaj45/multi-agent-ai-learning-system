"""
src/llm/schemas.py

Pydantic schemas for every structured LLM response in the system.

These replace the hand-written `json.loads()` + field-validation code that
was previously needed to coax JSON out of Ollama. With a backend-agnostic
factory, agents call `build_llm(structured_output=Schema).invoke(...)` and
receive a populated Pydantic instance directly.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class TopicSchema(BaseModel):
    """One topic in a study roadmap (LLM output shape)."""

    title: str
    description: str
    estimated_minutes: int
    prerequisites: list[str] = Field(default_factory=list)


class RoadmapSchema(BaseModel):
    """The Curriculum Planner's structured output."""

    goal: str
    total_weeks: int
    weekly_hours: int = 5
    # min_length=1 preserves the previous "non-empty topics" guarantee.
    topics: list[TopicSchema] = Field(min_length=1)


class QuestionSchema(BaseModel):
    """One quiz question (LLM output shape)."""

    question: str
    expected_answer: str
    difficulty: str = "medium"


class QuestionsSchema(BaseModel):
    """The Quiz Generator's structured output for question generation."""

    questions: list[QuestionSchema] = Field(min_length=1)


class GradeSchema(BaseModel):
    """The Quiz Generator's structured output for answer grading."""

    correct: bool
    score: float
    feedback: str
    missing_concept: str = ""


class CoachingSchema(BaseModel):
    """The Progress Coach's structured output."""

    summary: str
    encouragement: str
