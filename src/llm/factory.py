"""
src/llm/factory.py

Backend-agnostic LLM factory.

The whole system points at one config knob: `LLM_MODEL`, a LiteLLM-style URI
like `anthropic/claude-sonnet-4-6`, `openai/gpt-4o`, or `ollama/qwen2.5:7b`.
`build_llm()` returns a LangChain chat model wired up for that provider;
`build_crewai_llm()` returns the equivalent for the CrewAI Study Buddy.

Env-var reads happen at *call time*, not import time, so tests that mutate
`LLM_MODEL` between agent imports and agent calls take effect.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

if TYPE_CHECKING:
    from pydantic import BaseModel


_DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"
_DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


def _resolve_model_uri() -> str:
    """
    Resolve the active LLM URI from the environment.

    Order of precedence:
      1. `LLM_MODEL` (e.g. "anthropic/claude-sonnet-4-6")
      2. `ollama/${OLLAMA_MODEL}` (legacy fallback for existing .env files)
      3. `ollama/qwen2.5:7b` (hard-coded default)
    """
    explicit = os.getenv("LLM_MODEL")
    if explicit:
        return explicit
    legacy = os.getenv("OLLAMA_MODEL")
    if legacy:
        return f"ollama/{legacy}"
    return f"ollama/{_DEFAULT_OLLAMA_MODEL}"


def parse_model_uri(uri: str) -> tuple[str, str]:
    """
    Split a LiteLLM-style URI into (provider, model).

    >>> parse_model_uri("anthropic/claude-sonnet-4-6")
    ('anthropic', 'claude-sonnet-4-6')
    >>> parse_model_uri("ollama/qwen2.5:7b")
    ('ollama', 'qwen2.5:7b')
    """
    if "/" not in uri:
        raise ValueError(
            f"LLM_MODEL must be in 'provider/model' form (got {uri!r}). "
            "Examples: 'ollama/qwen2.5:7b', 'anthropic/claude-sonnet-4-6', "
            "'openai/gpt-4o'."
        )
    provider, model = uri.split("/", 1)
    return provider.lower(), model


def _build_chat_model(provider: str, model: str, temperature: float) -> BaseChatModel:
    """Construct the underlying LangChain chat model for the given provider."""
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model,
            base_url=os.getenv("OLLAMA_BASE_URL", _DEFAULT_OLLAMA_BASE_URL),
            temperature=temperature,
        )
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model,
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            temperature=temperature,
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            api_key=os.getenv("OPENAI_API_KEY"),
            temperature=temperature,
        )
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        # thinking_budget=0 disables Gemini's extended thinking feature.
        # Without it, the model attaches a thought_signature to tool calls,
        # which langchain-google-genai drops when serializing message history,
        # causing a 400 on the second LLM call in any multi-turn tool loop.
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=temperature,
            thinking_budget=0,
        )
    raise ValueError(
        f"Unknown LLM provider {provider!r}. "
        "Supported providers: ollama, anthropic, openai, google."
    )


def build_llm(
    temperature: float = 0.1,
    structured_output: type[BaseModel] | None = None,
    tools: list | None = None,
) -> Runnable:
    """
    Build a LangChain chat model configured from the environment.

    Args:
        temperature:       Sampling temperature passed to the provider.
        structured_output: Pydantic model class. When provided, the returned
                           runnable is wrapped with `with_structured_output()`
                           and `.invoke()` returns an instance of this class
                           directly (no JSON parsing on the caller side).
        tools:             List of LangChain tools. When provided, the model
                           is wrapped with `bind_tools()`.

    Cannot pass both `structured_output` and `tools` — those code paths are
    mutually exclusive in this codebase (Explainer uses tools; the other
    three agents use structured output).

    Returns:
        A LangChain `Runnable` whose `.invoke(messages)` either returns a
        Pydantic instance (when `structured_output` is set) or an `AIMessage`.
    """
    if structured_output is not None and tools is not None:
        raise ValueError(
            "build_llm() does not support combining structured_output and tools. "
            "Pick one."
        )

    provider, model = parse_model_uri(_resolve_model_uri())
    llm: Runnable = _build_chat_model(provider, model, temperature)

    if structured_output is not None:
        llm = llm.with_structured_output(structured_output)
    if tools is not None:
        llm = llm.bind_tools(tools)

    return llm


def build_crewai_llm():
    """
    Build the CrewAI `LLM` for the Study Buddy.

    CrewAI uses LiteLLM under the hood and accepts the same `provider/model`
    URI we already use, so we pass `LLM_MODEL` through unchanged. `base_url`
    is only set for the Ollama provider (CrewAI/LiteLLM picks up cloud
    provider URLs from the standard env vars).
    """
    from crewai import LLM

    uri = _resolve_model_uri()
    provider, _ = parse_model_uri(uri)

    if provider == "ollama":
        return LLM(
            model=uri,
            base_url=os.getenv("OLLAMA_BASE_URL", _DEFAULT_OLLAMA_BASE_URL),
        )
    return LLM(model=uri)
