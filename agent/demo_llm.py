"""A small, deterministic, rule-based stand-in for the real Claude API,
used only when ANTHROPIC_API_KEY isn't set. It exists so the dashboard
and API are fully exercisable -- by a recruiter, a reviewer, or this
project's own automated tests -- without spending API credits or
requiring network access, while never pretending to be a real model:
every response this produces is labeled "demo" (see api/app.py's
mode field), and the pattern-matching here is intentionally simple
and visible, not an attempt to simulate real reasoning.

It implements the exact same call signature ClaudeDataAnalystAgent
expects (``create_message(*, model, system, messages, tools) -> Message``-
shaped object), so the agent's real tool-calling loop runs unmodified --
only the "brain" deciding which tool to call is swapped out.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable

REGION_REVENUE_SQL = """
SELECT c.region AS region, ROUND(SUM(o.quantity * p.unit_price), 2) AS revenue
FROM orders o
JOIN customers c ON o.customer_id = c.id
JOIN products p ON o.product_id = p.id
WHERE o.status = 'completed'
GROUP BY c.region
ORDER BY revenue DESC
""".strip()


def _text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def _tool_use_block(tool_id: str, name: str, tool_input: dict) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=tool_id, name=name, input=tool_input)


def _message(content: list, stop_reason: str) -> SimpleNamespace:
    return SimpleNamespace(content=content, stop_reason=stop_reason)


def _pick_scenario(question: str) -> tuple[str, dict, str]:
    """Returns (tool_name, tool_arguments, closing_text) for a canned question pattern."""
    lowered = question.lower()
    if "region" in lowered or "revenue" in lowered:
        return (
            "run_sql",
            {"query": REGION_REVENUE_SQL},
            "[demo mode] Based on completed-order revenue grouped by region, West and East lead the way. "
            "(This is a scripted example query, not a live Claude response -- set ANTHROPIC_API_KEY for the real thing.)",
        )
    if any(w in lowered for w in ("trend", "over time", "month", "monthly", "time series")):
        return (
            "time_series",
            {"table": "orders", "date_column": "order_date", "granularity": "month"},
            "[demo mode] Order volume ramps up through the back half of the date range in this synthetic dataset. "
            "(Scripted example, not a live Claude response.)",
        )
    return (
        "aggregate",
        {"table": "orders", "group_by": "status", "agg": "count"},
        "[demo mode] Most orders complete successfully, with a smaller share refunded or cancelled. "
        "(Scripted example, not a live Claude response.)",
    )


def make_demo_create_message() -> Callable[..., Any]:
    """Returns a fresh, per-conversation create_message callable. Call this
    once per agent.ask() invocation -- it's stateful across the two turns
    a canned scenario takes (tool call, then final answer)."""
    state: dict[str, Any] = {"turn": 0, "closing_text": None}

    def create_message(*, model: str, system: str, messages: list[dict], tools: list[dict], **_: Any) -> Any:
        state["turn"] += 1
        if state["turn"] == 1:
            question = messages[0]["content"] if messages else ""
            tool_name, tool_args, closing_text = _pick_scenario(str(question))
            state["closing_text"] = closing_text
            return _message([_tool_use_block("demo-1", tool_name, tool_args)], stop_reason="tool_use")
        return _message([_text_block(state["closing_text"])], stop_reason="end_turn")

    return create_message
