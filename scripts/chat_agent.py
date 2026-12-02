"""Chat with the Student Performance Advisor: python scripts/chat_agent.py ["question"] [-v]

Needs an LLM API key in .env for the provider set by LLM_PROVIDER: ANTHROPIC_API_KEY (default) or GOOGLE_API_KEY (gemini).
Neo4j must be running (docker compose up -d) for knowledge-graph questions.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
