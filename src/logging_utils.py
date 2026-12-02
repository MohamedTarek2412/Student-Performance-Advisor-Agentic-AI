"""Shared logging: console logger plus structured JSONL execution log."""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src import config

RUN_LOG_FILE = config.LOG_DIR / "agent_runs.jsonl"


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def make_log_entry(
    run_id: str,
    iteration: int,
    action: str,
    tool: str | None = None,
    tool_input: Any = None,
    tool_output: Any = None,
    status: str = "ok",
    error: str | None = None,
) -> dict[str, Any]:
    """Build one structured per-iteration record (fields required by the assignment)."""
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "iteration": iteration,
        "action": action,
        "tool": tool,
        "tool_input": tool_input,
        "tool_output": tool_output,
        "status": status,
        "error": error,
    }


def write_log_entry(entry: dict[str, Any], path: Path = RUN_LOG_FILE) -> None:
    """Append an entry to the JSONL log. Logging failures never break the agent."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")
    except OSError as exc:
        get_logger(__name__).warning("Could not write log entry: %s", exc)
