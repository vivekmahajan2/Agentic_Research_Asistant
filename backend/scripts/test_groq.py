"""Standalone script to test Groq API connectivity from the terminal."""

import sys
from pathlib import Path

# Allow running directly as `python scripts/test_groq.py` from `backend/`
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langchain_core.messages import HumanMessage  # noqa: E402
from langchain_groq import ChatGroq  # noqa: E402

from app.config import get_settings  # noqa: E402


def main() -> int:
    """Verify that .env loads properly and Groq responds to a test prompt."""
    settings = get_settings()

    if not settings.is_groq_configured:
        print(
            "ERROR: GROQ_API_KEY is not set.\n"
            "Copy backend\\.env.example to backend\\.env and set your real GROQ_API_KEY."
        )
        return 1

    print(f"Testing Groq connectivity using model: {settings.groq_model}...")
    try:
        llm = ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=settings.groq_temperature,
            max_tokens=128,
            timeout=settings.groq_timeout_seconds,
            max_retries=1,
        )
        response = llm.invoke(
            [
                HumanMessage(
                    content="In one short sentence, confirm you are ready to assist with research."
                )
            ]
        )
        print("SUCCESS: Groq API responded:")
        print(f"  {response.content}")
        return 0
    except Exception as exc:
        print(f"ERROR: Groq API request failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
