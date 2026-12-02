"""Common tool result envelope shared by all three tools."""
from typing import Any, Literal, TypedDict


class ToolResult(TypedDict):
    status: Literal["ok", "error"]
    data: dict[str, Any] | None
    error: str | None


def ok(data: dict[str, Any] | None = None) -> ToolResult:
    return {"status": "ok", "data": data if data is not None else {}, "error": None}


def error(message: str, data: dict[str, Any] | None = None) -> ToolResult:
    """`message` should start with a stable code, e.g. 'missing_fields: [...]'."""
    return {"status": "error", "data": data, "error": message}
