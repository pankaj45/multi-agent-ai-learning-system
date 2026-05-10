"""
tests/test_curriculum_planner.py

Unit tests for the Curriculum Planner's structured output schema.

These tests validate that LLM output (or any equivalent JSON payload) is
correctly validated and coerced into the project's domain types WITHOUT
calling a real LLM. Fast, deterministic, runnable without a GPU.

Run: python -m pytest tests/test_curriculum_planner.py -v
"""

import json
import pytest
from pydantic import ValidationError

from agents.curriculum_planner import _to_dataclass
from graph.state import StudyRoadmap
from llm.schemas import RoadmapSchema


class TestRoadmapSchema:
    """Tests for the RoadmapSchema Pydantic model."""

    def _valid_payload(self, n_topics=3, include_prereqs=False) -> dict:
        topics = []
        for i in range(n_topics):
            topics.append({
                "title": f"Topic {i + 1}",
                "description": f"Description for topic {i + 1}",
                "estimated_minutes": 45 + i * 15,
                "prerequisites": [f"Topic {i}"] if include_prereqs and i > 0 else [],
            })
        return {
            "goal": "Learn Python closures",
            "total_weeks": 2,
            "weekly_hours": 5,
            "topics": topics,
        }

    def _valid_json(self, **kwargs) -> str:
        return json.dumps(self._valid_payload(**kwargs))

    def test_valid_payload_parses(self):
        schema = RoadmapSchema.model_validate_json(self._valid_json())
        assert isinstance(schema, RoadmapSchema)

    def test_correct_topic_count(self):
        schema = RoadmapSchema.model_validate_json(self._valid_json(n_topics=5))
        assert len(schema.topics) == 5

    def test_goal_is_preserved(self):
        schema = RoadmapSchema.model_validate_json(self._valid_json())
        assert schema.goal == "Learn Python closures"

    def test_prerequisites_are_parsed(self):
        schema = RoadmapSchema.model_validate_json(
            self._valid_json(n_topics=3, include_prereqs=True)
        )
        assert schema.topics[1].prerequisites == ["Topic 1"]
        assert schema.topics[2].prerequisites == ["Topic 2"]

    def test_invalid_json_raises(self):
        with pytest.raises(ValueError):
            RoadmapSchema.model_validate_json("this is { not valid json")

    def test_missing_goal_raises(self):
        data = {"total_weeks": 2, "topics": [
            {"title": "T", "description": "D", "estimated_minutes": 30}
        ]}
        with pytest.raises(ValidationError):
            RoadmapSchema.model_validate(data)

    def test_empty_topics_raises(self):
        data = {"goal": "Learn X", "total_weeks": 1, "topics": []}
        with pytest.raises(ValidationError):
            RoadmapSchema.model_validate(data)

    def test_topic_missing_required_field_raises(self):
        data = {
            "goal": "Learn X",
            "total_weeks": 1,
            "topics": [{"description": "D", "estimated_minutes": 30}],
        }
        with pytest.raises(ValidationError):
            RoadmapSchema.model_validate(data)

    def test_weekly_hours_defaults_when_missing(self):
        data = {
            "goal": "Learn X",
            "total_weeks": 1,
            "topics": [{"title": "T", "description": "D", "estimated_minutes": 30}],
        }
        schema = RoadmapSchema.model_validate(data)
        assert schema.weekly_hours == 5

    def test_estimated_minutes_coerced_to_int(self):
        """Pydantic coerces float→int; the agent's _to_dataclass casts again."""
        data = {
            "goal": "Learn X",
            "total_weeks": 1,
            "topics": [
                {"title": "T", "description": "D", "estimated_minutes": 45}
            ],
        }
        schema = RoadmapSchema.model_validate(data)
        assert isinstance(schema.topics[0].estimated_minutes, int)
        assert schema.topics[0].estimated_minutes == 45


class TestToDataclass:
    """Conversion from RoadmapSchema → StudyRoadmap dataclass."""

    def _make_schema(self) -> RoadmapSchema:
        return RoadmapSchema.model_validate({
            "goal": "Learn Python closures",
            "total_weeks": 2,
            "weekly_hours": 5,
            "topics": [
                {
                    "title": "Functions as values",
                    "description": "How Python treats functions as first-class objects",
                    "estimated_minutes": 45,
                    "prerequisites": [],
                },
                {
                    "title": "Lexical scoping",
                    "description": "How variable lookup works in nested scopes",
                    "estimated_minutes": 60,
                    "prerequisites": ["Functions as values"],
                },
            ],
        })

    def test_returns_study_roadmap(self):
        roadmap = _to_dataclass(self._make_schema(), goal="Learn Python closures")
        assert isinstance(roadmap, StudyRoadmap)
        assert roadmap.goal == "Learn Python closures"
        assert roadmap.total_weeks == 2

    def test_topics_become_topic_dataclasses(self):
        roadmap = _to_dataclass(self._make_schema(), goal="Learn Python closures")
        assert len(roadmap.topics) == 2
        assert roadmap.topics[0].title == "Functions as values"
        assert roadmap.topics[1].prerequisites == ["Functions as values"]

    def test_topics_default_to_pending_status(self):
        roadmap = _to_dataclass(self._make_schema(), goal="Learn Python closures")
        for topic in roadmap.topics:
            assert topic.status == "pending"
