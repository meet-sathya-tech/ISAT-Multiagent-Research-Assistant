import os
import re

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv(override=True)


def get_llm(temperature: float = 0, small: bool = False, max_tokens: int = 3000):
    """Text model. small=True uses the lighter model (its own rate-limit bucket)."""
    if small:
        name = os.getenv("SMALL_MODEL_NAME", "openai/gpt-oss-20b")
    else:
        name = os.getenv("MODEL_NAME", "openai/gpt-oss-120b")

    extra = {}
    if small and name.startswith("openai/gpt-oss"):
        # Reasoning models spend part of max_tokens on hidden "thinking".
        # Low effort leaves room for the actual answer in short structured tasks.
        extra["reasoning_effort"] = "low"

    return ChatGroq(
        model=name,
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=6,  # on a 429, wait and retry instead of crashing
        **extra,
    )


def get_vision_llm(max_tokens: int = 1500):
    """Model that can read images. Set VISION_MODEL_NAME in .env if Groq renames it."""
    return ChatGroq(
        model=os.getenv("VISION_MODEL_NAME", "qwen/qwen3.8-27b"),
        temperature=0,
        max_tokens=max_tokens,
        max_retries=6,
    )


def text_of(response) -> str:
    """Return the reply as clean text (handles block lists and <think> sections)."""
    content = response.content
    if isinstance(content, list):
        content = "".join(
            b.get("text", "") if isinstance(b, dict) else str(b) for b in content
        )
    return re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL).strip()
