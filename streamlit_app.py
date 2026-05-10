"""
streamlit_app.py

Streamlit web interface for the Learning Accelerator.

Runs the same LangGraph graph as main.py, only the I/O mechanism
changes. Instead of terminal input/output, the app uses Streamlit
widgets and session state.

Run:
    streamlit run streamlit_app.py

Architecture:
    The app is a state machine with five screens:
    GOAL_INPUT → ROADMAP_APPROVAL → EXPLAINING → QUIZZING → COMPLETE

    A separate graph instance (ui_graph) is compiled with
    interrupt_before=["quiz_generator"] so the graph pauses before the
    quiz step and returns control to Streamlit. The UI handles quiz I/O
    directly (calling generate_questions and grade_answer), then injects
    the QuizResult into the checkpoint via graph.update_state() and
    resumes execution from progress_coach onward.

    This means:
    - Zero changes to quiz_generator_node or run_quiz()
    - The terminal interface (main.py) is completely unaffected
    - The LangGraph graph code is identical, only I/O changes
"""

import sys
from pathlib import Path

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent / "src"))

from dotenv import load_dotenv
load_dotenv()

import uuid
import streamlit as st
from langgraph.types import Command

from graph.workflow import build_graph
from graph.state import initial_state, StudyRoadmap, QuizResult, QuizQuestion
from observability.langfuse_setup import get_langfuse_config, flush_langfuse
from agents.quiz_generator import generate_questions, grade_answer


# ── Build a UI-specific graph with interrupt_before=["quiz_generator"] ────────
# This stops the graph before quiz_generator runs so the UI can handle
# quiz I/O without calling input() which would block Streamlit.
ui_graph = build_graph(
    db_path="data/checkpoints_ui.db",
    interrupt_before=["quiz_generator"],
)


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Learning Accelerator",
    page_icon="🎓",
    layout="centered",
)


# ── Session state initialisation ──────────────────────────────────────────────

def init_state():
    defaults = {
        "screen": "GOAL_INPUT",
        "session_id": None,
        "graph_config": None,
        "roadmap": None,
        "current_topic_index": 0,
        "quiz_questions": [],
        "collected_answers": [],
        "graded_answers": [],
        "current_quiz_missing_concepts": [],
        "quiz_results": [],
        "weak_areas": [],
        "explanation": "",
        "topic_title": "",
        "topic_description": "",
        "coaching_message": "",
        "error": None,
        "goal": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_state()


# ── Helpers ───────────────────────────────────────────────────────────────────

def go_to(screen: str):
    st.session_state.screen = screen


def get_roadmap() -> StudyRoadmap | None:
    r = st.session_state.roadmap
    if r is None:
        return None
    if isinstance(r, dict):
        return StudyRoadmap.from_dict(r)
    return r


def _extract_text(content) -> str:
    """Normalize AIMessage.content to a plain string.

    Gemini returns content as a list of typed blocks, e.g.
    [{"type": "text", "text": "..."}]. st.markdown() needs a plain string.
    """
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


def extract_explanation(messages: list) -> str:
    """Get the Explainer's final response, last AIMessage with no tool calls."""
    from langchain_core.messages import AIMessage
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content and not getattr(msg, "tool_calls", None):
            return _extract_text(msg.content)
    return ""



def get_topic_info(result: dict, idx: int):
    """Return (title, description) for topic at idx from result or session state."""
    roadmap = result.get("roadmap") or st.session_state.roadmap
    rm = roadmap
    if isinstance(rm, dict):
        rm = StudyRoadmap.from_dict(rm)
    if rm and idx < len(rm.topics):
        topic = rm.topics[idx]
        title = topic.title if hasattr(topic, "title") else topic.get("title", "")
        desc = topic.description if hasattr(topic, "description") else topic.get("description", "")
        return title, desc
    return "", ""


def _grade_answers(
    questions: list[dict],
    answers: list[str],
    topic: str,
    explanation: str,
) -> list[QuizQuestion]:
    """
    Grade all quiz answers in one batch.

    Tries the A2A quiz service first (same path as the terminal CLI).
    Falls back to local grade_answer() per question if unavailable.
    Side-effect: populates st.session_state.current_quiz_missing_concepts.
    """
    from agents.quiz_generator import try_a2a_quiz_delegation

    a2a_result = try_a2a_quiz_delegation(topic, explanation, answers, questions)

    if a2a_result and a2a_result.get("graded_questions"):
        st.session_state.current_quiz_missing_concepts = a2a_result.get("weak_areas", [])
        return [
            QuizQuestion(
                question=q["question"],
                expected_answer=q["expected_answer"],
                user_answer=ans,
                correct=bool(g.get("correct", False)),
                feedback=g.get("feedback", ""),
                score=float(g.get("score", 0.0)),
            )
            for q, ans, g in zip(questions, answers, a2a_result["graded_questions"])
        ]

    # Local fallback — mirrors run_quiz() behaviour
    result = []
    for q, ans in zip(questions, answers):
        grade = grade_answer(q["question"], q["expected_answer"], ans)
        missing = grade.get("missing_concept", "").strip()
        if missing:
            st.session_state.current_quiz_missing_concepts.append(missing)
        result.append(QuizQuestion(
            question=q["question"],
            expected_answer=q["expected_answer"],
            user_answer=ans,
            correct=bool(grade.get("correct", False)),
            feedback=grade.get("feedback", ""),
            score=float(grade.get("score", 0.0)),
        ))
    return result


def new_session():
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    init_state()


# ── Graph interaction ─────────────────────────────────────────────────────────

def start_session(goal: str):
    """
    Start a new session. Runs: curriculum_planner → human_approval (interrupt).
    """
    session_id = str(uuid.uuid4())[:8]
    config = get_langfuse_config(session_id)
    st.session_state.session_id = session_id
    st.session_state.graph_config = config
    st.session_state.goal = goal

    state = initial_state(goal, session_id)

    with st.spinner("Building your study roadmap..."):
        result = ui_graph.invoke(state, config=config)

    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        st.session_state.roadmap = payload.get("roadmap")
        go_to("ROADMAP_APPROVAL")
    elif result.get("error"):
        st.session_state.error = result["error"]
    else:
        st.session_state.error = "Unexpected: no interrupt after planner."


def approve_roadmap(approved: bool):
    """
    Resume after roadmap decision.

    If approved:
        Graph runs: human_approval_node → explainer_node
        Then pauses at interrupt_before=["quiz_generator"]
        We extract explanation and generate quiz questions.

    If rejected:
        Graph runs: human_approval_node → curriculum_planner → interrupt
        New roadmap is shown.
    """
    decision = "yes" if approved else "no"

    with st.spinner("Starting your study session..." if approved else "Generating a new plan..."):
        result = ui_graph.invoke(
            Command(resume=decision),
            config=st.session_state.graph_config,
        )

    if "__interrupt__" in result:
        # Roadmap rejected, new plan generated
        payload = result["__interrupt__"][0].value
        st.session_state.roadmap = payload.get("roadmap")
        go_to("ROADMAP_APPROVAL")
        return

    # Graph paused before quiz_generator, explainer has finished
    # result contains messages with the explanation
    messages = result.get("messages", [])
    explanation = extract_explanation(messages)
    st.session_state.explanation = explanation

    roadmap = result.get("roadmap") or st.session_state.roadmap
    st.session_state.roadmap = roadmap
    idx = result.get("current_topic_index", 0)
    st.session_state.current_topic_index = idx

    title, desc = get_topic_info(result, idx)
    st.session_state.topic_title = title
    st.session_state.topic_description = desc

    # Generate quiz questions now
    with st.spinner("Generating quiz questions..."):
        questions = generate_questions(title, explanation, n=3)

    st.session_state.quiz_questions = questions
    st.session_state.collected_answers = []
    st.session_state.graded_answers = []
    st.session_state.current_quiz_missing_concepts = []

    go_to("EXPLAINING")


def advance_after_quiz(quiz_result: QuizResult):
    """
    After the UI-handled quiz is complete:
    1. Inject the QuizResult into the checkpoint as if quiz_generator ran.
    2. Resume graph from progress_coach → (explainer or END).
    3. If explainer runs (more topics), pause again before next quiz_generator.
    """
    config = st.session_state.graph_config
    existing = st.session_state.quiz_results
    all_weak = list(set(st.session_state.weak_areas + quiz_result.weak_areas))

    # Tell LangGraph that quiz_generator has already run with this result.
    # This sets the checkpoint state as if quiz_generator_node returned normally.
    ui_graph.update_state(
        config,
        {
            "quiz_results": existing + [quiz_result],
            "weak_areas": all_weak,
            "roadmap": st.session_state.roadmap,
            "current_topic_index": st.session_state.current_topic_index,
            "error": None,
        },
        as_node="quiz_generator",
    )

    # Resume, runs progress_coach, then either explainer (next topic)
    # or END if all topics are done.
    # Because interrupt_before=["quiz_generator"], if there is a next topic,
    # the graph will pause again before quiz_generator for that topic.
    with st.spinner("Getting coaching feedback..."):
        result = ui_graph.invoke(None, config=config)

    messages = result.get("messages", [])
    st.session_state.coaching_message = result.get("coaching_summary", "")

    # Update accumulated state
    st.session_state.quiz_results = result.get("quiz_results", existing + [quiz_result])
    st.session_state.weak_areas = result.get("weak_areas", all_weak)
    new_idx = result.get("current_topic_index", st.session_state.current_topic_index + 1)
    st.session_state.current_topic_index = new_idx
    st.session_state.roadmap = result.get("roadmap", st.session_state.roadmap)

    rm = get_roadmap()

    # Session complete
    if rm is None or new_idx >= len(rm.topics):
        flush_langfuse()
        go_to("COMPLETE")
        return

    # More topics, graph paused before next quiz_generator
    # Extract explanation for the next topic from result messages
    explanation = extract_explanation(messages)
    st.session_state.explanation = explanation

    title, desc = get_topic_info(result, new_idx)
    st.session_state.topic_title = title
    st.session_state.topic_description = desc

    with st.spinner("Generating quiz questions..."):
        questions = generate_questions(title, explanation, n=3)

    st.session_state.quiz_questions = questions
    st.session_state.collected_answers = []
    st.session_state.graded_answers = []
    st.session_state.current_quiz_missing_concepts = []

    go_to("EXPLAINING")


# ── Screens ───────────────────────────────────────────────────────────────────

def screen_goal_input():
    st.title("🎓 Learning Accelerator")
    st.markdown(
        "Enter a learning goal and the system will build a personalised "
        "study plan, explain each topic using your notes, and quiz you "
        "as you go. Backend chosen by LLM_MODEL (default: ollama/qwen2.5:7b)."
    )

    with st.form("goal_form"):
        goal = st.text_input(
            "What do you want to learn?",
            placeholder="e.g. Learn Python closures and decorators from scratch",
        )
        submitted = st.form_submit_button("Build Study Plan →", type="primary")

    if submitted:
        if not goal.strip():
            st.error("Please enter a learning goal.")
        else:
            start_session(goal.strip())
            st.rerun()

    if st.session_state.error:
        st.error(f"Error: {st.session_state.error}")
        if st.button("Try again"):
            st.session_state.error = None
            st.rerun()


def screen_roadmap_approval():
    st.title("📋 Your Study Plan")
    rm = get_roadmap()

    if rm is None:
        st.error("No roadmap found.")
        if st.button("Start over"):
            new_session()
            st.rerun()
        return

    st.markdown(f"**Goal:** {rm.goal}")
    st.markdown(f"**Duration:** {rm.total_weeks} weeks @ {rm.weekly_hours} hrs/week")
    st.markdown("---")

    for i, topic in enumerate(rm.topics, 1):
        title = topic.title if hasattr(topic, "title") else topic.get("title", "")
        desc = topic.description if hasattr(topic, "description") else topic.get("description", "")
        mins = topic.estimated_minutes if hasattr(topic, "estimated_minutes") else topic.get("estimated_minutes", "?")
        prereqs = topic.prerequisites if hasattr(topic, "prerequisites") else topic.get("prerequisites", [])
        prereq_text = f" *(needs: {', '.join(prereqs)})*" if prereqs else ""
        st.markdown(f"**{i}. {title}**, {mins} min{prereq_text}")
        st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;{desc}")

    st.markdown("---")
    st.markdown("Does this study plan look good?")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Yes, start studying", type="primary", use_container_width=True):
            approve_roadmap(True)
            st.rerun()
    with col2:
        if st.button("🔄 No, generate a different plan", use_container_width=True):
            approve_roadmap(False)
            st.rerun()


def screen_explaining():
    rm = get_roadmap()
    total = len(rm.topics) if rm else 1
    idx = st.session_state.current_topic_index

    st.progress(idx / total, text=f"Topic {idx + 1} of {total}")
    st.title(f"📖 {st.session_state.topic_title}")
    st.caption(st.session_state.topic_description)
    st.markdown("---")

    if st.session_state.coaching_message:
        st.info(f"💬 **Coach:** {st.session_state.coaching_message}")
        st.markdown("---")

    if st.session_state.explanation:
        st.markdown("### Explanation")
        st.markdown(st.session_state.explanation)
    else:
        st.warning("No explanation available, starting quiz with topic context.")

    st.markdown("---")
    st.markdown(f"**Ready to test your knowledge of *{st.session_state.topic_title}*?**")

    if st.button("Start Quiz →", type="primary"):
        st.session_state.coaching_message = ""
        go_to("QUIZZING")
        st.rerun()


def screen_quizzing():
    questions = st.session_state.quiz_questions
    total_q = len(questions)
    collected = st.session_state.collected_answers   # raw answer strings
    graded = st.session_state.graded_answers         # QuizQuestion objects
    q_idx = len(collected)                           # next question to answer

    rm = get_roadmap()
    total_topics = len(rm.topics) if rm else 1
    topic_idx = st.session_state.current_topic_index

    st.progress(topic_idx / total_topics, text=f"Topic {topic_idx + 1} of {total_topics}")
    st.title(f"🧠 Quiz: {st.session_state.topic_title}")
    st.markdown("---")

    # ── Phase 1: Collect answers (no grading yet) ─────────────────────
    if q_idx < total_q:
        st.progress(q_idx / total_q, text=f"Question {q_idx + 1} of {total_q}")

        # Show already-answered questions (without grades — grading is batch)
        for i, (q, ans) in enumerate(zip(questions, collected)):
            with st.expander(f"Q{i + 1}: {q['question'][:80]}...", expanded=False):
                st.markdown(f"**Your answer:** {ans}")

        q = questions[q_idx]
        st.markdown(f"**Question {q_idx + 1} [{q.get('difficulty', 'medium')}]:**")
        st.markdown(q["question"])

        is_last = q_idx == total_q - 1
        with st.form(f"answer_form_{q_idx}"):
            answer = st.text_area(
                "Your answer:",
                placeholder="Type your answer here...",
                height=120,
                key=f"answer_input_{q_idx}",
            )
            label = "Submit & Finish →" if is_last else "Next Question →"
            submitted = st.form_submit_button(label, type="primary")

        if submitted:
            user_answer = answer.strip() or "(no answer provided)"
            st.session_state.collected_answers = collected + [user_answer]
            st.rerun()

    # ── Phase 2: All answers in — grade in batch ──────────────────────
    elif not graded:
        with st.spinner("Grading your answers..."):
            st.session_state.graded_answers = _grade_answers(
                questions,
                collected,
                st.session_state.topic_title,
                st.session_state.explanation,
            )
        st.rerun()

    # ── Phase 3: Show results and continue ────────────────────────────
    else:
        for i, g in enumerate(graded):
            status = "✅" if g.correct else "❌"
            with st.expander(f"{status} Q{i + 1}: {g.question[:80]}...", expanded=True):
                st.markdown(f"**Your answer:** {g.user_answer}")
                st.markdown(f"**Score:** {g.score:.0%}")
                st.markdown(f"**Feedback:** {g.feedback}")

        st.markdown("---")
        avg_score = sum(g.score for g in graded) / len(graded) if graded else 0.0
        weak_areas = list(dict.fromkeys(st.session_state.current_quiz_missing_concepts))

        st.success("✅ Quiz complete!")
        st.metric("Your score", f"{avg_score:.0%}")

        quiz_result = QuizResult(
            topic=st.session_state.topic_title,
            questions=graded,
            score=avg_score,
            weak_areas=weak_areas,
        )

        if st.button("Continue →", type="primary"):
            advance_after_quiz(quiz_result)
            st.rerun()


def screen_complete():
    st.title("🎉 Session Complete!")
    st.markdown("---")

    rm = get_roadmap()
    quiz_results = st.session_state.quiz_results

    if rm:
        st.markdown(f"**Goal:** {rm.goal}")

    if quiz_results:
        avg = sum(
            (r.score if hasattr(r, "score") else r.get("score", 0))
            for r in quiz_results
        ) / len(quiz_results)
        st.metric("Overall Average", f"{avg:.0%}")
        st.markdown("---")
        st.markdown("### Results by Topic")
        for r in quiz_results:
            if isinstance(r, dict):
                r = QuizResult.from_dict(r)
            status = "✅" if r.score >= 0.5 else "❌"
            weak = f", review: {', '.join(r.weak_areas[:2])}" if r.weak_areas else ""
            st.markdown(f"{status} **{r.topic}**: {r.score:.0%}{weak}")

    if st.session_state.weak_areas:
        st.markdown("---")
        st.markdown("### Topics to Revisit")
        for w in st.session_state.weak_areas[:5]:
            st.markdown(f"- {w}")

    st.markdown("---")
    st.markdown(f"**Session ID:** `{st.session_state.session_id}`")
    st.caption("Resume via terminal: `python main.py --resume <session-id>`")

    if st.button("🔄 Start a New Session", type="primary"):
        new_session()
        st.rerun()


# ── Error banner ──────────────────────────────────────────────────────────────

def display_error():
    if st.session_state.error:
        st.error(f"Something went wrong: {st.session_state.error}")
        if st.button("← Start over"):
            new_session()
            st.rerun()


# ── Router ────────────────────────────────────────────────────────────────────

screen = st.session_state.screen

if screen == "GOAL_INPUT":
    screen_goal_input()
elif screen == "ROADMAP_APPROVAL":
    display_error()
    screen_roadmap_approval()
elif screen == "EXPLAINING":
    display_error()
    screen_explaining()
elif screen == "QUIZZING":
    display_error()
    screen_quizzing()
elif screen == "COMPLETE":
    screen_complete()
else:
    st.error(f"Unknown screen: {screen}")
    if st.button("Reset"):
        new_session()
        st.rerun()
