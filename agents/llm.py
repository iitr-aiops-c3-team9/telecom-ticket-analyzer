"""One place to configure the OpenAI chat model the agents use."""
import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

DEFAULT_MODEL = "gpt-4o-mini"


def model_name() -> str:
    load_dotenv()
    return os.getenv("OPENAI_MODEL", DEFAULT_MODEL)


@lru_cache
def make_llm(schema: type):
    """Chat model that returns `schema` instances. Built once per schema, on first use."""
    return ChatOpenAI(model=model_name(), temperature=0, timeout=30, max_retries=2).with_structured_output(schema)


def failure_message(step: str, error: Exception) -> str:
    """Text stored in TicketState.errors when an agent's LLM call fails."""
    return f"{step} failed: {type(error).__name__}: {error}"
