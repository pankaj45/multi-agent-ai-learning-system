# Changes and Improvements

This document records all improvements made to the Learning Accelerator
after its initial production release. Changes are grouped by area.

---

## 1. Multi-provider LLM factory (replaces hardcoded Ollama)

**Files:** `src/llm/factory.py`, `src/llm/schemas.py`

### Before

Every agent instantiated `ChatOllama` directly and hardcoded connection
details:

```python
# old — repeated in every agent file
llm = ChatOllama(
    model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    temperature=0.3,
).bind_tools(...)
```

Only local Ollama was supported. Switching providers required editing every
agent file individually.

### After

A single factory function reads a LiteLLM-style URI from `LLM_MODEL` at
call time and returns the appropriate LangChain chat model:

```python
# .env
LLM_MODEL=anthropic/claude-sonnet-4-6   # or openai/gpt-4o, google/gemini-..., ollama/qwen2.5:7b

# every agent now does one line
llm = build_llm(temperature=0.3, tools=EXPLAINER_TOOLS)
```

Supported providers and the env vars they require:

| Provider | `LLM_MODEL` prefix | Key env var |
|---|---|---|
| Ollama (local, default) | `ollama/` | `OLLAMA_BASE_URL` (optional) |
| Anthropic | `anthropic/` | `ANTHROPIC_API_KEY` |
| OpenAI | `openai/` | `OPENAI_API_KEY` |
| Google Gemini | `google/` | `GOOGLE_API_KEY` |

`build_crewai_llm()` provides the equivalent for the CrewAI Study Buddy,
passing the same URI to LiteLLM under the hood.

### Structured output replaces manual JSON parsing

`src/llm/schemas.py` defines Pydantic models for every agent's response.
Agents pass a schema to `build_llm(structured_output=Schema)` and receive a
populated Pydantic instance directly — no `json.loads()` or manual field
validation needed:

| Agent | Schema |
|---|---|
| Curriculum Planner | `RoadmapSchema` |
| Quiz Generator — questions | `QuestionsSchema` |
| Quiz Generator — grading | `GradeSchema` |
| Progress Coach | `CoachingSchema` |

The Explainer uses `build_llm(tools=...)` instead (structured output and
tool calling are mutually exclusive).

---

## 2. LLM streaming for the Explainer

**File:** `src/agents/explainer.py`

The Explainer agent now streams tokens to the terminal in real time instead
of waiting for the full response before printing.

A `_stream_llm_call()` helper wraps every LLM call in the tool-calling loop.
It uses `.stream()` and prints content chunks as they arrive, but suppresses
output for tool-calling turns (detected via `tool_call_chunks`). Only the
final prose explanation is visible token by token — intermediate tool calls
remain silent.

```
# Before
response = llm.invoke(messages)

# After
response = _stream_llm_call(llm, messages)   # streams & prints in real time
```

---

## 3. A2A quiz grading wired into the quiz flow

**Files:** `src/agents/quiz_generator.py`, `src/agents/progress_coach.py`

### Problem

`try_a2a_quiz_delegation()` was defined in `progress_coach.py` but never
called anywhere. The A2A Quiz Service was completely unused at runtime.

### Root cause — two bugs

1. **Wrong location.** The function was in `progress_coach.py` but the
   progress coach only sees an already-graded `QuizResult`. It has no access
   to the raw answers needed to send to A2A for grading.

2. **Regeneration bug.** Even if called, the A2A service regenerated
   questions from scratch when grading, so answers were graded against
   *different* questions than the student saw.

### Fix

- `try_a2a_quiz_delegation()` moved to `quiz_generator.py` and given a
  `questions` parameter so the caller can pass the already-generated
  questions.
- `run_quiz()` restructured: collects **all answers first**, then calls
  `try_a2a_quiz_delegation(topic, explanation, answers, questions)` in one
  batch, falling back to local `grade_answer()` only if the service is down.
- `delegate_quiz_task()` in `a2a_client.py` updated to forward the
  `questions` list to the service.
- The A2A service updated to use provided questions when present, skipping
  regeneration.

### New flow

```
run_quiz()
  ├─ generate_questions()              ← local LLM, always
  ├─ input() × N                       ← collect all answers first
  └─ try_a2a_quiz_delegation()
       ├─ service up?  YES → batch grade via A2A (uses same questions)
       └─ service up?  NO  → grade_answer() per question, local LLM
```

---

## 4. A2A client updated for current SDK API

**File:** `src/a2a_services/a2a_client.py`

The A2A Python SDK updated its JSON-RPC API. Three breaking changes were
found and fixed:

| What | Old (broken) | New (correct) |
|---|---|---|
| Endpoint URL | `POST /tasks/send` | `POST /` (root) |
| RPC method | `"tasks/send"` | `"message/send"` |
| Message shape | `{"role", "parts"}` | `+ "kind": "message", "message_id": "<uuid>"` |
| Part discriminator | `"type": "text"` | `"kind": "text"` |
| Response location | `result.artifacts[0].parts` | `result.parts` (Message returned directly) |

---

## 5. A2A services updated for current SDK API

**Files:** `src/a2a_services/quiz_service.py`, `src/crewai_agent/study_buddy.py`

Three changes per service:

1. **`context.current_request` removed.** Request text is now read via
   `context.get_user_input()`, the SDK's built-in helper.

2. **`message_id` required.** `Message(...)` objects emitted to the event
   queue now include `message_id=str(uuid.uuid4())`.

3. **`load_dotenv()` added.** Both services run as separate processes and
   previously never loaded `.env`. Without it, `LLM_MODEL` was unset so
   `build_llm()` fell back to `ollama/qwen2.5:7b` and failed with
   "Connection refused" when Ollama was not running. Adding `load_dotenv()`
   at startup makes both services pick up the same provider config as
   `main.py`.

---

## 6. Coaching message missing from Streamlit UI

**Files:** `src/graph/state.py`, `src/agents/progress_coach.py`,
`streamlit_app.py`

### Problem

The Progress Coach's coaching message never appeared in the Streamlit UI
even though it was visible in the terminal.

### Root cause

`advance_after_quiz()` calls `ui_graph.invoke()` once, which runs **both**
`progress_coach` and `explainer` before pausing. The messages list then
contains:

```
... previous messages ...
AIMessage(coaching summary)      ← progress_coach
SystemMessage / HumanMessage     ← explainer setup
ToolMessages × N                 ← explainer tool calls
AIMessage(full explanation)      ← explainer — most recent
```

`extract_coaching()` scanned in reverse and always found the Explainer's
`AIMessage` first, returning the explanation text instead of the coaching
summary. Both `coaching_message` and `explanation` ended up containing the
same text.

### Fix

Added `coaching_summary: str` to `AgentState`. `progress_coach_node` writes
to it directly. Streamlit reads `result.get("coaching_summary")` — no
message scanning needed.

```python
# progress_coach_node now returns:
{
    "messages":         [AIMessage(content=coaching["summary"])],
    "coaching_summary": coaching["summary"],   # ← new dedicated field
    ...
}

# streamlit_app.py now reads:
st.session_state.coaching_message = result.get("coaching_summary", "")
```

---

## 7. Streamlit and terminal now follow the same quiz code path

**File:** `streamlit_app.py`

### Problem

The Streamlit quiz screen called `grade_answer()` per question immediately
after each submission. This bypassed `try_a2a_quiz_delegation()` entirely,
so the A2A quiz service was never used from the web UI.

### Fix

`screen_quizzing()` now follows the same three-phase flow as `run_quiz()`:

| Phase | Terminal (`run_quiz`) | Streamlit (`screen_quizzing`) |
|---|---|---|
| 1 | `input()` loop for all answers | One question per render, no grading yet |
| 2 | `try_a2a_quiz_delegation()` | `_grade_answers()` — same logic |
| 3 | Print all results | Show all results, then Continue |

A shared `_grade_answers()` helper in `streamlit_app.py` calls
`try_a2a_quiz_delegation()` first and falls back to local `grade_answer()`
per question, identical to `run_quiz()`.

`st.session_state.collected_answers` replaces the old per-question
`current_question_idx` counter. The number of collected answers implicitly
tracks the current question position, keeping state self-consistent.

---

## Summary of all changed files

| File | Change |
|---|---|
| `src/llm/factory.py` | Multi-provider LLM factory (`build_llm`, `build_crewai_llm`) replacing hardcoded `ChatOllama` |
| `src/llm/schemas.py` | Pydantic schemas for structured LLM output (`RoadmapSchema`, `QuestionsSchema`, `GradeSchema`, `CoachingSchema`) |
| `src/agents/explainer.py` | Streaming via `_stream_llm_call()`; switched to `build_llm()` |
| `src/agents/quiz_generator.py` | `try_a2a_quiz_delegation()` moved here, `run_quiz()` restructured to collect-then-grade; switched to `build_llm()` |
| `src/agents/progress_coach.py` | Removed dead `try_a2a_quiz_delegation()` and unused `QUIZ_SERVICE_URL`; added `coaching_summary` to return value; switched to `build_llm()` |
| `src/agents/curriculum_planner.py` | Switched to `build_llm()` with `RoadmapSchema` structured output |
| `src/graph/state.py` | Added `coaching_summary: str` field to `AgentState` and `initial_state()` |
| `src/a2a_services/a2a_client.py` | Updated to current A2A SDK API (`message/send`, root URL, `kind` discriminator, direct Message response parsing); added `questions` param to `delegate_quiz_task()` |
| `src/a2a_services/quiz_service.py` | `load_dotenv()`, `message_id`, `context.get_user_input()`, accept `questions` to skip regeneration |
| `src/crewai_agent/study_buddy.py` | `load_dotenv()`, `message_id`, `context.get_user_input()` |
| `streamlit_app.py` | `_grade_answers()` helper; `screen_quizzing()` restructured to collect-then-grade; `coaching_message` read from dedicated state field |
| `tests/test_a2a.py` | `TestProgressCoachA2ADelegation` renamed and imports updated to `agents.quiz_generator` |
