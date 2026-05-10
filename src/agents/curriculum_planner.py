"""
src/agents/curriculum_planner.py

The Curriculum Planner agent.

Responsibility: take a learning goal string and produce a
structured StudyRoadmap with ordered topics, time estimates,
and prerequisites.

This is the simplest agent in the system:
  - No MCP tools
  - One LLM call with structured output (RoadmapSchema)
  - Conversion from Pydantic schema to the existing StudyRoadmap dataclass

It demonstrates the foundational pattern every agent follows:
  read from state → call LLM (structured) → return state update
"""

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from graph.state import StudyRoadmap, Topic
from llm.factory import build_llm
from llm.schemas import RoadmapSchema


PLANNER_SYSTEM_PROMPT = """You are an expert curriculum designer. Your job is to
create a structured study roadmap when given a learning goal.

The roadmap consists of:
  - The original learning goal restated.
  - A total duration in weeks (between 1 and 12) and weekly hours (3 to 10).
  - Between 4 and 6 topics, ordered from foundational to advanced.

Each topic has a short 3-6 word title, one clear sentence describing what it
covers, an estimated_minutes value between 30 and 120 for a focused study
session, and an optional list of prerequisites (titles of earlier topics that
must be studied first).

Rules:
- Order topics from foundational to advanced.
- prerequisites must reference earlier topic titles exactly as written.
- estimated_minutes is time for one focused study session, not total time.
- Aim for 4 to 6 topics, enough depth without being overwhelming.
- Every topic must have a clear, specific description.
"""


def _to_dataclass(schema: RoadmapSchema, goal: str) -> StudyRoadmap:
    """Convert the LLM's Pydantic output into the project's dataclass shape."""
    return StudyRoadmap(
        goal=schema.goal or goal,
        total_weeks=schema.total_weeks,
        weekly_hours=schema.weekly_hours,
        topics=[
            Topic(
                title=t.title,
                description=t.description,
                estimated_minutes=int(t.estimated_minutes),
                prerequisites=list(t.prerequisites),
                status="pending",
            )
            for t in schema.topics
        ],
    )


def curriculum_planner_node(state: dict) -> dict:
    """
    LangGraph node: Curriculum Planner

    Reads:
        state["goal"]: the user's learning goal

    Writes:
        state["roadmap"]  : populated StudyRoadmap on success
        state["messages"]: the LLM messages (prompt + response)
        state["error"]    : error message string on failure, None on success
    """
    goal = state.get("goal", "").strip()

    if not goal:
        return {"error": "No learning goal provided. Set state['goal'] before running."}

    print(f"\n[Curriculum Planner] Building roadmap for: '{goal}'")

    llm = build_llm(temperature=0.1, structured_output=RoadmapSchema)

    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=f"Create a study roadmap for this learning goal: {goal}"),
    ]

    print("[Curriculum Planner] Calling LLM...")
    try:
        schema = llm.invoke(messages)
    except Exception as e:
        print(f"[Curriculum Planner] LLM call failed: {e}")
        return {
            "error": f"LLM call failed: {e}",
            "messages": messages,
        }

    if not isinstance(schema, RoadmapSchema):
        try:
            schema = RoadmapSchema.model_validate(schema)
        except (ValidationError, TypeError) as e:
            print(f"[Curriculum Planner] Structured-output validation failed: {e}")
            return {
                "error": f"Invalid roadmap from LLM: {e}",
                "messages": messages,
            }

    roadmap = _to_dataclass(schema, goal)

    print(f"[Curriculum Planner] Created roadmap: {len(roadmap.topics)} topics, "
          f"{roadmap.total_weeks} weeks")
    for i, topic in enumerate(roadmap.topics, 1):
        prereqs = f" (needs: {', '.join(topic.prerequisites)})" if topic.prerequisites else ""
        print(f"  {i}. {topic.title}{prereqs}, {topic.estimated_minutes} min")

    return {
        "roadmap": roadmap,
        "messages": messages,
        "error": None,
    }
