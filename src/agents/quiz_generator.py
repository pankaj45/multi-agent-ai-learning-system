"""
src/agents/quiz_generator.py

The Quiz Generator agent.

Responsibilities:
  1. Generate quiz questions based on the explained topic
  2. Present questions to the user interactively via input()
  3. Grade each answer using the LLM as judge
  4. Return a QuizResult with score and identified weak areas

The same generate_questions and grade_answer functions are also reused
by the A2A service wrapper in src/a2a_services/quiz_service.py. The core
logic is identical in both modes; only the input/output mechanism changes
(terminal vs HTTP).

Architecture pattern:
  Two separate LLM calls with different purposes:
    - Generation call: creative, higher temperature, produces questions
    - Grading call: analytical, very low temperature, produces scores
  Separating these prevents the grader from being influenced by
  the generator's style or vice versa.
"""

import os
from datetime import datetime, timezone

from langchain_core.messages import HumanMessage, SystemMessage

from graph.state import QuizQuestion, QuizResult, get_current_topic
from llm.factory import build_llm
from llm.schemas import GradeSchema, QuestionsSchema


# ─────────────────────────────────────────────────────────────────────────────
# Question generation
# ─────────────────────────────────────────────────────────────────────────────

GENERATION_PROMPT = """You are a quiz designer for a student learning programming.

Given a topic and explanation, generate {n} quiz questions that test
genuine understanding, not just the ability to repeat memorized phrases.

Good questions require the student to:
  - Apply a concept to a new situation
  - Explain WHY something works, not just WHAT it does
  - Identify edge cases or common mistakes
  - Compare related concepts

For each question, supply:
  - question: clear, specific question text ending with ?
  - expected_answer: a model answer in 1-3 sentences
  - difficulty: one of "easy", "medium", "hard"

Rules:
  - Include at least one question about a common mistake or gotcha
  - expected_answer should be concise but complete
  - Avoid yes/no questions, ask for explanation or demonstration
"""

GRADING_PROMPT = """You are a fair teacher grading a student's answer.

Question: {question}
Model answer: {expected_answer}
Student's answer: {student_answer}

Grade the student's answer honestly. Be generous with partial credit:
  - Fundamentally correct with minor gaps: 0.7-0.9
  - Correct concept but imprecise: 0.5-0.7
  - Partially correct: 0.3-0.5
  - Fundamentally wrong: 0.0-0.2

Provide:
  - correct: boolean (true if score >= 0.5)
  - score: float between 0.0 and 1.0
  - feedback: one specific sentence of feedback
  - missing_concept: key concept missed, or empty string if answer is correct
"""


def generate_questions(topic: str, explanation: str, n: int = 3) -> list[dict]:
    """
    Call the LLM to generate n quiz questions about a topic.

    Args:
        topic:       The topic title being quizzed.
        explanation: The explanation the Explainer produced (context).
        n:           Number of questions to generate.

    Returns:
        List of question dicts with keys: question, expected_answer, difficulty.
        Falls back to one generic question if LLM output can't be parsed.
    """
    llm = build_llm(temperature=0.4, structured_output=QuestionsSchema)

    prompt = GENERATION_PROMPT.format(n=n)
    try:
        result = llm.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content=f"Topic: {topic}\n\nExplanation:\n{explanation}"),
        ])
    except Exception as e:
        print(f"[Quiz Generator] LLM call failed during question generation: {e}")
        # Fallback: one generic question so the quiz can still run
        print("[Quiz Generator] Warning: using fallback question")
        return [{
            "question": f"In your own words, explain the key concept of {topic} and why it matters.",
            "expected_answer": "A clear explanation demonstrating conceptual understanding.",
            "difficulty": "medium",
        }]

    if isinstance(result, QuestionsSchema) and result.questions:
        return [q.model_dump() for q in result.questions]

    print("[Quiz Generator] Warning: empty/invalid questions, using fallback")
    return [{
        "question": f"In your own words, explain the key concept of {topic} and why it matters.",
        "expected_answer": "A clear explanation demonstrating conceptual understanding.",
        "difficulty": "medium",
    }]


def grade_answer(question: str, expected: str, student_answer: str) -> dict:
    """
    Use the LLM to grade a student's answer against the expected answer.

    Args:
        question:       The question that was asked.
        expected:       The model answer.
        student_answer: What the student wrote.

    Returns:
        Dict with keys: correct (bool), score (float), feedback (str),
        missing_concept (str).
        Returns a safe default if LLM output can't be parsed.
    """
    # Very low temperature, grading should be consistent and analytical
    llm = build_llm(temperature=0.1, structured_output=GradeSchema)

    prompt = GRADING_PROMPT.format(
        question=question,
        expected_answer=expected,
        student_answer=student_answer,
    )

    try:
        result = llm.invoke([HumanMessage(content=prompt)])
    except Exception as e:
        print(f"[Quiz Generator] LLM call failed during grading: {e}")
        # Safe default so the session can continue
        return {
            "correct": False,
            "score": 0.0,
            "feedback": "Could not grade automatically, please review manually.",
            "missing_concept": "",
        }

    if isinstance(result, GradeSchema):
        return result.model_dump()

    return {
        "correct": False,
        "score": 0.0,
        "feedback": "Could not grade automatically, please review manually.",
        "missing_concept": "",
    }


# ─────────────────────────────────────────────────────────────────────────────
# A2A delegation
# ─────────────────────────────────────────────────────────────────────────────

def try_a2a_quiz_delegation(
    topic: str,
    explanation: str,
    answers: list[str],
    questions: list[dict] | None = None,
) -> dict | None:
    """
    Attempt to grade answers via the A2A Quiz Service.

    Called after questions have been generated and the student has
    answered all of them. Passes the original questions to the service
    so grading is always against the same questions the student saw.

    Returns the full result dict on success, None if the service is
    unavailable or returns an error (caller falls back to local grading).
    """
    use_a2a = os.getenv("USE_A2A_QUIZ", "true").lower() == "true"
    if not use_a2a:
        return None

    quiz_service_url = os.getenv("QUIZ_SERVICE_URL", "http://localhost:9001")

    try:
        from a2a_services.a2a_client import delegate_quiz_task, is_quiz_service_available

        if not is_quiz_service_available(quiz_service_url):
            print("[Quiz Generator] A2A service unavailable, grading locally")
            return None

        print("[Quiz Generator] Delegating grading to A2A service...")
        result = delegate_quiz_task(
            topic=topic,
            explanation=explanation,
            answers=answers,
            questions=questions,
            quiz_service_url=quiz_service_url,
        )

        if "error" in result or result.get("status") != "graded":
            print(f"[Quiz Generator] A2A grading failed: "
                  f"{result.get('error', result.get('status'))}")
            return None

        print(f"[Quiz Generator] A2A grading complete: "
              f"score={result.get('score', 0):.0%}")
        return result

    except ImportError:
        return None
    except Exception as e:
        print(f"[Quiz Generator] A2A error: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Interactive quiz runner
# ─────────────────────────────────────────────────────────────────────────────

def run_quiz(topic: str, explanation: str) -> QuizResult:
    """
    Run a complete interactive quiz on a topic.

    Generates questions, collects all answers via input(), then grades
    them — preferring the A2A Quiz Service and falling back to the local
    grade_answer() LLM if the service is unavailable.

    Args:
        topic:       The topic being quizzed.
        explanation: The Explainer's output (context for question generation).

    Returns:
        QuizResult with questions, scores, and identified weak areas.
    """
    print(f"\n{'='*60}")
    print(f"Quiz: {topic}")
    print(f"{'='*60}")
    print("Answer each question in your own words. Press Enter to submit.\n")

    questions_data = generate_questions(topic, explanation, n=3)

    # ── Collect all answers before grading ───────────────────────────
    user_answers = []
    for i, q_data in enumerate(questions_data, 1):
        difficulty = q_data.get("difficulty", "medium")
        print(f"Question {i} [{difficulty}]: {q_data['question']}")
        answer = input("Your answer: ").strip() or "(no answer provided)"
        user_answers.append(answer)
        print()

    # ── Grade: A2A service first, local LLM as fallback ──────────────
    print("Grading...")
    a2a_result = try_a2a_quiz_delegation(
        topic, explanation, user_answers, questions_data
    )

    graded_questions = []
    total_score = 0.0

    if a2a_result and a2a_result.get("graded_questions"):
        weak_areas = a2a_result.get("weak_areas", [])
        for q_data, user_answer, graded in zip(
            questions_data, user_answers, a2a_result["graded_questions"]
        ):
            score = float(graded.get("score", 0.0))
            correct = bool(graded.get("correct", False))
            feedback = graded.get("feedback", "")
            total_score += score
            status = "✓" if correct else "✗"
            print(f"{status} Score: {score:.0%}, {feedback}")
            graded_questions.append(QuizQuestion(
                question=q_data["question"],
                expected_answer=q_data["expected_answer"],
                user_answer=user_answer,
                correct=correct,
                feedback=feedback,
                score=score,
            ))
    else:
        weak_areas = []
        for q_data, user_answer in zip(questions_data, user_answers):
            grade = grade_answer(
                q_data["question"], q_data["expected_answer"], user_answer
            )
            score = float(grade.get("score", 0.0))
            correct = bool(grade.get("correct", False))
            feedback = grade.get("feedback", "")
            missing = grade.get("missing_concept", "")
            total_score += score
            if missing:
                weak_areas.append(missing)
            status = "✓" if correct else "✗"
            print(f"{status} Score: {score:.0%}, {feedback}")
            graded_questions.append(QuizQuestion(
                question=q_data["question"],
                expected_answer=q_data["expected_answer"],
                user_answer=user_answer,
                correct=correct,
                feedback=feedback,
                score=score,
            ))

    print()
    avg_score = total_score / len(questions_data) if questions_data else 0.0
    correct_count = sum(1 for q in graded_questions if q.correct)

    print(f"{'='*60}")
    print(f"Quiz complete! Score: {avg_score:.0%} "
          f"({correct_count}/{len(graded_questions)} correct)")
    if weak_areas:
        print(f"Areas to review: {', '.join(set(weak_areas))}")
    print(f"{'='*60}\n")

    return QuizResult(
        topic=topic,
        questions=graded_questions,
        score=avg_score,
        weak_areas=list(set(weak_areas)),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


# ─────────────────────────────────────────────────────────────────────────────
# The LangGraph node
# ─────────────────────────────────────────────────────────────────────────────

def quiz_generator_node(state: dict) -> dict:
    """
    LangGraph node: Quiz Generator

    Reads:
        state["roadmap"]             : to get the current topic
        state["current_topic_index"]: which topic we're on
        state["messages"]            : to extract the explanation

    Writes:
        state["quiz_results"]        : appends the new QuizResult
        state["weak_areas"]          : accumulated weak areas (deduplicated)
        state["error"]               : error string on failure
    """
    topic = get_current_topic(state)
    if topic is None:
        return {"error": "No current topic, Curriculum Planner must run first"}

    # Extract the most recent explanation from messages
    # The Explainer's final response is the last AIMessage with no tool calls
    from langchain_core.messages import AIMessage
    messages = state.get("messages", [])
    explanation = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content and not getattr(msg, "tool_calls", None):
            explanation = msg.content
            break

    if not explanation:
        print("[Quiz Generator] Warning: no explanation found, generating generic quiz")
        explanation = f"Topic: {topic.title}. {topic.description}"

    print(f"\n[Quiz Generator] Generating quiz for: '{topic.title}'")
    quiz_result = run_quiz(topic.title, explanation)

    # Accumulate results
    existing_results = state.get("quiz_results", [])
    all_weak_areas = list(set(
        state.get("weak_areas", []) + quiz_result.weak_areas
    ))

    return {
        "quiz_results": existing_results + [quiz_result],
        "weak_areas": all_weak_areas,
        "error": None,
        # Pass core state through explicitly, LangGraph 1.1.0 state propagation workaround
        "roadmap": state.get("roadmap"),
        "current_topic_index": state.get("current_topic_index", 0),
        "session_id": state.get("session_id", ""),
    }
