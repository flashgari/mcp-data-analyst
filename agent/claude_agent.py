"""The tool-calling loop that bridges Claude's tool use with the MCP
server's tools: ask a natural-language question, let Claude decide which
MCP tools to call and with what arguments, execute those calls against a
real ``mcp.Client``, feed the results back, and repeat until Claude
produces a final text answer.

The LLM call itself is injected as a plain callable (``create_message``)
rather than requiring a live ``anthropic.Anthropic`` client, so the loop
logic -- multi-turn tool use, error propagation back to the model,
chart extraction from tool results -- is fully unit-testable against a
scripted fake that returns the exact same shapes the real API does,
without spending API credits or requiring network access in CI.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

DEFAULT_MODEL = "claude-sonnet-5"
MAX_TURNS = 8
MAX_TOKENS = 1536

SYSTEM_PROMPT = (
    "You are a data analyst assistant with access to tools over a synthetic "
    "e-commerce sales dataset (customers, products, orders). Use list_tables "
    "and describe_table to discover the schema before querying. Prefer "
    "aggregate or time_series for group-by and trend questions; use run_sql "
    "for anything that needs a join or doesn't fit those. Always ground your "
    "answer in the actual tool results -- don't guess numbers. After you have "
    "enough information, give a concise final answer in plain text."
)

# Tool names whose structured result can be turned directly into a chart spec.
_CHART_TOOLS = {"aggregate", "time_series"}


class MCPToolClient(Protocol):
    """The subset of mcp.Client this agent actually needs -- named so tests
    can supply a lightweight fake instead of a real Client/server pair when
    they only care about the Claude-side loop logic."""

    async def list_tools(self) -> Any: ...
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any: ...


@dataclass
class ToolCallTrace:
    name: str
    arguments: dict[str, Any]
    is_error: bool
    result_preview: str


@dataclass
class ChartSpec:
    type: str  # "bar" | "line"
    title: str
    labels: list[Any]
    values: list[Any]


@dataclass
class AgentAnswer:
    text: str
    tool_calls: list[ToolCallTrace] = field(default_factory=list)
    chart: ChartSpec | None = None


class AgentError(RuntimeError):
    """Raised when the loop can't produce a final answer (e.g. turn limit)."""


CreateMessageFn = Callable[..., Any]


def _mcp_tools_to_claude_format(mcp_tools: list[Any]) -> list[dict[str, Any]]:
    return [
        {"name": t.name, "description": t.description or "", "input_schema": t.input_schema} for t in mcp_tools
    ]


def _chart_from_tool_result(tool_name: str, structured: dict[str, Any] | None) -> ChartSpec | None:
    if structured is None or tool_name not in _CHART_TOOLS:
        return None
    if tool_name == "aggregate":
        groups = structured.get("groups", [])
        metric_label = structured.get("metric") or "rows"
        title = f"{structured.get('agg', '')} of {metric_label} by {structured.get('group_by', '')}"
        return ChartSpec(
            type="bar", title=title, labels=[g["group"] for g in groups], values=[g["value"] for g in groups]
        )
    if tool_name == "time_series":
        points = structured.get("points", [])
        value_label = structured.get("value_column") or "row count"
        title = f"{value_label} over time ({structured.get('granularity', '')})"
        return ChartSpec(
            type="line", title=title, labels=[p["period"] for p in points], values=[p["value"] for p in points]
        )
    return None


class ClaudeDataAnalystAgent:
    def __init__(
        self,
        mcp_client: MCPToolClient,
        create_message: CreateMessageFn | None = None,
        model: str = DEFAULT_MODEL,
    ):
        self.mcp_client = mcp_client
        self.model = model
        if create_message is not None:
            self._create_message = create_message
        else:
            import anthropic  # imported lazily so tests never need the real SDK client

            self._create_message = anthropic.Anthropic().messages.create

    async def ask(self, question: str) -> AgentAnswer:
        tools_result = await self.mcp_client.list_tools()
        claude_tools = _mcp_tools_to_claude_format(tools_result.tools)

        messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
        trace: list[ToolCallTrace] = []
        last_chart: ChartSpec | None = None

        for _ in range(MAX_TURNS):
            response = self._create_message(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                messages=messages,
                tools=claude_tools,
            )
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason != "tool_use":
                final_text = "".join(block.text for block in response.content if block.type == "text")
                return AgentAnswer(text=final_text, tool_calls=trace, chart=last_chart)

            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                result = await self.mcp_client.call_tool(block.name, block.input)
                structured = getattr(result, "structured_content", None)
                is_error = bool(getattr(result, "is_error", False))
                text_preview = _preview(result)

                trace.append(
                    ToolCallTrace(
                        name=block.name, arguments=block.input, is_error=is_error, result_preview=text_preview
                    )
                )
                if not is_error:
                    chart = _chart_from_tool_result(block.name, structured)
                    if chart is not None:
                        last_chart = chart

                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": text_preview,
                        "is_error": is_error,
                    }
                )
            messages.append({"role": "user", "content": tool_results})

        raise AgentError(f"exceeded {MAX_TURNS} turns without a final answer")


def _preview(result: Any) -> str:
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        return json.dumps(structured)
    content = getattr(result, "content", [])
    return "".join(getattr(block, "text", "") for block in content)
