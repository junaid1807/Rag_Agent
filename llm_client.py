import os

from langchain_groq import ChatGroq

MODEL_NAME = "openai/gpt-oss-120b"


def create_chat_model(*, api_key: str | None = None) -> ChatGroq:
    """Create the configured Groq chat model using an explicit or environment key."""
    resolved_api_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY")
    if not resolved_api_key or not resolved_api_key.strip():
        raise RuntimeError(
            "GROQ_API_KEY is required. Set it in the environment or your .env file."
        )

    return ChatGroq(
        model=MODEL_NAME,
        api_key=resolved_api_key.strip(),
        temperature=0,
        streaming=False,
    )
